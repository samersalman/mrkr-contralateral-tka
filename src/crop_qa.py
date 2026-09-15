"""crop_qa.py — the crop QA gate that BLOCKS training (protocol sections 7 / 13 / 23).

Success non-negotiable #1 is that every crop written by src.preprocess_images contains
the CONTRALATERAL knee, ZERO index-knee pixels, and ZERO burned-in laterality markers.
4,075 of 4,269 frontal films are bilateral, so that claim rests on a metadata-driven
half-select which no automated test can fully validate — a human has to look.

WHY A CROP-ONLY CONTACT SHEET CANNOT CLOSE THAT GAP (this is the design constraint):
every image in this cohort is PRE-index, so BOTH knees on the film are still native —
there is no prosthesis to tell them apart. `standardize_to_left` then mirrors every
right knee, destroying the left/right cue, and `mask_border_frac` blanks the margins
where a burned-in L/R marker would sit. A finished crop is therefore ANATOMICALLY
IDENTICAL whether the correct or the wrong half was taken. Asking a reviewer to confirm
"this is the contralateral knee" from a crop alone asks an undecidable question, and a
reviewer would sign it in good faith while `horizontal_flip` semantics or
`bilateral_display_convention` were inverted across all 4,075 bilateral frontals.

So each QA sample is rendered as a TWO-PANEL row:
  panel A  the full decoded film, flip-CORRECTED but NOT mirrored, downsampled, with the
           half the pipeline actually sliced drawn as a rectangle and the discarded half
           labelled INDEX — annotated with index_side / contra_side / horizontal_flip /
           half_selected / laterality
  panel B  the final crop BEFORE standardize_orientation mirrors it
Panel A makes half-select decidable; panel B shows what the model will actually see.
Rendering panel A requires re-reading the DICOM for the sampled rows only (--dicom-root).
Without --dicom-root the sheet degrades to crop-only tiles and says so, loudly, in both
the contact sheet and the checklist: half-select was NOT visually verifiable.

This module produces FOUR artifacts:
  1. the two-panel contact sheet + the reviewer checklist (config signoff_criteria,
     verbatim), sampled from TRAIN + VAL only (the test split stays sealed for the
     contact sheet);
  2. protocol section 23 (i) — the IMAGE-LEVEL audit: a stratified random sample of
     >= image_audit_min_images index images spanning config audit_splits, scored by
     n_reviewers independent reviewers on the six config score_items. Emitted as a blank
     adjudication workbook; `--score <filled workbook>` computes raw agreement and
     Cohen's kappa per item and flags any item over critical_error_threshold;
  3. protocol section 23 (ii) — the OUTCOME-RECORD audit: a SEPARATE sample of
     >= outcome_audit_min_records records with the CPT chronology a reviewer needs to
     adjudicate the endpoint. `--build-outcome-packet <dir>` widens that sample to the
     same two-reviewer `_r1`/`_r2`/`_adjudicated` shape the image audit uses, adds the
     additive test-split extension the reviewer response needs, and emits one BLINDED
     scoresheet per reviewer; `--score-outcome <filled workbook>` computes agreement,
     Cohen kappa, PPV / NPV with sensitivity and specificity backed out, the event-date
     difference, index-side agreement for the test subset, and the cohort-weighted label
     error rate against the same 2% threshold, PER SCOPE (`prespecified`, `test_extension`,
     `combined`) and per cohort anchor. Exactly one scope x anchor pair is the rule signed
     before scoring began, and `--score-outcome` exits 0 only when THAT pair was actually
     computed and cleared: 2 when it is exceeded, 3 when it could not be evaluated at all,
     4 when no reviewer has scored anything yet, which is the state the shipped packet is
     in and is NOT a pass;
  4. protocol section 7 — the laterality audit, over-sampling side_source == "recovered".

DATA HYGIENE: outputs/ is not git-ignored, so nothing written there carries empi_anon.
Contact-sheet tiles are labelled with an opaque per-run index (P0001, ...) whose key
lives in derived-data/. Every audit workbook — which a clinical reviewer needs ids for —
is written under derived-data/ and only AGGREGATE summaries go to outputs/. The one
exception is the outcome-audit packet built by `--build-outcome-packet`, which is a
reviewer deliverable and therefore has to leave derived-data/: it obeys the same rule by
carrying an opaque `record_index` (A0001, ...) instead of empi_anon, with that key written
back to derived-data/outcome_audit_index_key.csv.

Run:  python3 -m src.crop_qa --dicom-root <DICOM root>   (full, decidable gate)
      python3 -m src.crop_qa                             (degraded: crop-only tiles)
      python3 -m src.crop_qa --rebuild-image-audit --sidecar A/labels.csv --sidecar B/labels.csv
      python3 -m src.crop_qa --score <filled image-audit workbook>
      python3 -m src.crop_qa --build-outcome-packet <dir>
      python3 -m src.crop_qa --score-outcome <filled outcome-audit workbook>

Reviewers do not edit the workbook by hand: `python3 -m src.qa_review_app` serves the
panels one at a time and writes one CSV per reviewer, which `--merge` folds back into the
`<item>_r<k>` columns that `--score` reads.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches      # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
from scipy import ndimage as ndi           # noqa: E402
import pandas as pd                        # noqa: E402
from PIL import Image                      # noqa: E402

from src.config import PROJECT_ROOT, load_config          # noqa: E402
from src.preprocess_images import (                        # noqa: E402
    PreprocessParams, build_manifest, crop_stages, read_dicom,
)
# The ONE frozen-artifact guard, imported rather than reimplemented, the same way
# src/sweep_convnext.py and src/eval_models.py take it. Three write paths in this module
# take a caller-supplied path — `--outcome-summary`, `--build-outcome-packet` and
# `--backup-workbook` — and every one of them reached open() unchecked, so pointing any of
# them at derived-data/cohort/train_arms.json replaced the record of the single sealed read
# and exited 0. The damage is not a wrong number, it is that make_manuscript.py,
# manuscript_figures.py and eval_models.py all refuse to render from that moment on.
from src.train_model import assert_not_frozen_artifact     # noqa: E402

MODULE = "crop_qa"

# --- derived-data/ (git-ignored) filenames. CONFIG ADDITION NEEDED if these should be
# --- configurable; they are patient-level files so config only names their AGGREGATES.
INDEX_KEY_CSV = "crop_qa_index_key.csv"
AUDIT_PATIENT_CSV = "laterality_audit_sample.csv"
AUDIT_CROP_DIR = "laterality_audit_crops"
IMAGE_AUDIT_WORKBOOK = "image_audit_workbook.csv"
OUTCOME_AUDIT_WORKBOOK = "outcome_audit_workbook.csv"
OUTCOME_AUDIT_CPT_CSV = "outcome_audit_cpt_rows.csv"
QA_PANEL_DIR = "qa_panels"

LATERALITY_FAIL_REASONS = ("laterality_mismatch", "laterality_unresolved",
                           "contra_side_unresolved")

# A run whose DICOM root or shard directory looks like a scratch/fixture location did not
# read real patient images, so its artifacts must never present themselves as a signable
# gate (batch-1 review finding: a 30-image synthetic smoke run produced a checklist that
# opened "TRAINING IS BLOCKED UNTIL THIS FILE IS SIGNED" over `crude_knee()` fixtures).
SYNTHETIC_PATH_MARKERS = ("scratchpad", "/tmp/", "/private/tmp/", "synthetic", "synth",
                          "fixture", "smoke", "claude-", "pytest")
SYNTHETIC_BANNER = "**SYNTHETIC SMOKE TEST — NOT A GATE**"
DEGRADED_BANNER = ("**DEGRADED MODE — HALF-SELECT WAS NOT VISUALLY VERIFIABLE**")

# Reviewer scoring vocabulary for the protocol section 23 image audit.
SCORE_OK = "OK"
SCORE_ERROR = "ERROR"
# A THIRD, distinct verdict: the reviewer looked and the item is undecidable from the
# evidence in front of them. It is NOT "OK" (nothing was verified), NOT "ERROR" (nothing
# was found wrong), and NOT blank (blank means not yet reviewed, so a blank workbook and
# a finished-but-partly-undecidable one would look identical). It exists because the
# source DICOMs are gone: rows whose reviewer panel is crop-only cannot answer
# `laterality`, and the protocol's 2% critical-error rate must be computed over the rows
# that were actually decidable, with the undecidable count reported alongside it.
SCORE_NA = "NOT_ASSESSABLE"
_OK_ALIASES = {"OK", "PASS", "Y", "YES", "CORRECT", "GOOD", "1", "TRUE", "T"}
_ERROR_ALIASES = {"ERROR", "FAIL", "N", "NO", "WRONG", "BAD", "0", "FALSE", "F"}
# NOTE: bare "NA" is deliberately NOT here — it has always parsed as "not yet reviewed"
# and workbooks in the wild use it that way. The tokens below are unambiguous, and
# src/qa_review_app.py only ever writes the canonical SCORE_NA.
_NA_ALIASES = {"NOT_ASSESSABLE", "NOT ASSESSABLE", "NOT-ASSESSABLE", "UNASSESSABLE",
               "N/A", "CANNOT_ASSESS", "CANNOT ASSESS", "UNDECIDABLE"}

# --- Reviewer vocabulary for the protocol section 23 (ii) OUTCOME-RECORD audit ---
# Four items, adjudicated from the CPT chronology alone. `event_confirmed` is a yes/no
# verdict and reuses _normalize_score, where SCORE_OK == "Y" and SCORE_ERROR == "N";
# the other three are VALUE items (a side, a date) that the reviewer states and the
# scorer compares against the derived label afterwards, never before.
OUTCOME_AUDIT_ITEMS = ("event_confirmed", "event_date", "event_side", "index_side")
OUTCOME_AUDIT_YES_NO_ITEMS = ("event_confirmed",)
OUTCOME_AUDIT_SIDE_ITEMS = ("event_side", "index_side")
OUTCOME_AUDIT_DATE_ITEMS = ("event_date",)
_SIDE_ALIASES = {"L": "L", "LEFT": "L", "LT": "L", "R": "R", "RIGHT": "R", "RT": "R"}

# BLINDING CONTRACT. Every algorithmically derived column in the adjudication workbook
# carries a `derived_` prefix, and a reviewer scoresheet may contain NO column with that
# prefix. The rule is mechanical so it can be asserted rather than eyeballed: a reviewer
# who can see `derived_primary_event` is not adjudicating the record, they are copying
# the answer, and the agreement statistic that comes out of that is worthless.
DERIVED_PREFIX = "derived_"
OUTCOME_AUDIT_DERIVED_COLUMNS = (
    "index_side", "contra_side", "primary_event", "event_date", "days_index_to_event",
    "event_indicator", "time_from_landmark", "landmark_date", "last_observed",
    "censor_reason", "has_contra_27447_day_0_90", "upper_bound_event",
    "composite_uni_event", "augmented_event")
# Context a reviewer needs to read the chronology at all. `index_date` is already the
# `d0` anchor inside every chronology string, so withholding it would hide nothing.
OUTCOME_AUDIT_SCORESHEET_CONTEXT = ("record_index", "index_date",
                                    "n_knee_arthroplasty_cpt_rows", "cpt_chronology")

# The pre-specified sample is 200 records (config outcome_audit_min_records, drawn at
# reproducibility.random_seed). The reviewer-response extension is ADDITIVE: it does not
# re-draw the 200, because running the pre-specified sample as written is what closes
# deviation D22, and re-drawing it after reading the reviews would be a different study.
OUTCOME_AUDIT_TEST_EXTENSION = 60
OUTCOME_AUDIT_EXTENSION_SEED = 20260904        # recorded here so the draw is reproducible
OUTCOME_AUDIT_INDEX_KEY_CSV = "outcome_audit_index_key.csv"
OUTCOME_AUDIT_STRATUM_BASE = "prespecified"
OUTCOME_AUDIT_STRATUM_EXT = "test_extension"

# --- Which (scope, cohort anchor) combination the PRE-DECLARED decision rule binds on ---
# `revision/outcome-audit/DECISION_RULE.md` is signed before any record is scored, so the
# code must execute exactly the rule that was signed, and nothing stricter.
#
# SCOPE. The pre-specified draw is 100 events + 100 non-events taken cohort-wide; the
# 60-record extension is drawn from the test split only. Pooling them gives a mixture that
# is a simple random sample of no population, so a gate evaluated on `combined` would close
# deviation D22 on a sample assembled AFTER the reviews were read. The gate is therefore the
# pre-specified scope. `combined` and `test_extension` are computed and reported beside it.
#
# ANCHOR. `DECISION_RULE.md` section 3 names both count sets (locked cohort 533 / 3,176 and
# test split 106 / 635), but section 1 defines the consequence over the LOCKED COHORT: the
# lock reopens and the labels are rebuilt for all 3,709 patients. Only the locked-cohort
# weighting can license that, so it is the anchor that binds. The test-split anchor
# re-weights the SAME PPV and NPV to a population with a near-identical event fraction
# (106/741 = 14.30% against 533/3,709 = 14.37%), so it is not independent evidence: letting
# it trip the gate on its own would add an undeclared trigger whose entire effect is a
# 0.0007 difference in the weights. It is reported, not binding.
OUTCOME_AUDIT_GATE_SCOPE = OUTCOME_AUDIT_STRATUM_BASE
OUTCOME_AUDIT_GATE_ANCHOR = "locked_cohort"

# --- `--score-outcome` exit codes. FOUR outcomes, and only ONE of them is 0. ---
# 2 keeps the meaning it already has here (`score_image_audit` returns 2 when a gate FAILS,
# and `score_outcome_audit` already returns 2 for a missing workbook). 3 means the gate
# could not be EVALUATED: non-zero, so it still stops a Makefile, a CI step or a shell `&&`
# chain, but distinguishable from 2, whose pre-declared meaning is "reopen the cohort lock
# and rebuild 3,709 labels" — the most expensive action in the study. Collapsing
# "derived-data/ was not mounted" into that code would either trigger the rebuild on an
# infrastructure fault or, far likelier, teach the operator to read 2 as "probably nothing".
#
# 4 is `awaiting_reviewer_input`, and it exists because this state used to return 0 while
# its own gate row read "THE GATE HAS NOT RUN ... and is NOT a pass". The shipped packet has
# every judgement cell blank, so the FIRST thing the operator does is run the scorer on it;
# under the old mapping that printed a warning and exited 0, and the published contract
# (`revision/HALT.md`, `revision/outcome-audit/RESULTS_TEMPLATE.md` row 26a) named only
# three codes, so 0 read as "the gate passed". The CSV said otherwise, but the exit status
# is what a shell, a Makefile and a hurried reader see. It is now its own non-zero code:
# distinct from 3 because nothing is missing and nothing is broken, and distinct from 2
# because no threshold was crossed. Nothing but a measured pass returns 0.
OUTCOME_GATE_PASSED = 0
OUTCOME_GATE_FAILED = 2
OUTCOME_GATE_NOT_EVALUATED = 3
OUTCOME_GATE_AWAITING_INPUT = 4

# The four values `gate/outcome` can take in the summary CSV, and the exit code each one
# carries. Exactly one row carries the status, so a reader never has to infer the verdict
# from the absence of a failure row, and the exit code is a function of that same row.
OUTCOME_GATE_STATUS = ("passed", "failed", "not_evaluated", "awaiting_reviewer_input")
OUTCOME_GATE_EXIT_CODES = {
    "passed": OUTCOME_GATE_PASSED,
    "failed": OUTCOME_GATE_FAILED,
    "not_evaluated": OUTCOME_GATE_NOT_EVALUATED,
    "awaiting_reviewer_input": OUTCOME_GATE_AWAITING_INPUT,
}


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(MODULE)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    if not any(getattr(h, "_mrkr", False) for h in lg.handlers):
        fh = logging.FileHandler(log_path, mode="a")   # run.log is shared + APPEND-ONLY
        fh._mrkr = True  # type: ignore[attr-defined]
        fh.setFormatter(logging.Formatter(
            f"{MODULE} | %(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"))
        lg.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh._mrkr = True  # type: ignore[attr-defined]
        sh.setFormatter(logging.Formatter(f"{MODULE} | %(levelname)s | %(message)s"))
        lg.addHandler(sh)
    return lg


def _rel(p) -> str:
    """Display path for a TRACKED artifact: project-relative, or redacted if outside.

    outputs/ is committed, so a full machine path (a scratchpad, a home directory, a
    Drive mount) must never be written into it verbatim — the shard directory and the
    DICOM root both live outside the project. Anything outside PROJECT_ROOT is reduced
    to `.../<parent>/<name>`, which still identifies which directory was inspected
    without recording where on the reviewer's disk it sat.
    """
    try:
        return str(Path(p).resolve().relative_to(PROJECT_ROOT))
    except (ValueError, OSError):
        parts = Path(str(p)).parts
        return ".../" + "/".join(parts[-2:]) if len(parts) > 2 else str(p)


# =============================================================================
# Locating the preprocess run
# =============================================================================
def resolve_shard_dir(cfg, explicit: str | None) -> tuple[Path | None, Path | None, str]:
    """Locate the shards + sidecar. Returns (shard_dir, sidecar_csv, message)."""
    coh = cfg.path(cfg["paths"]["cohort_dir"])
    sidecar_name = str(cfg["preprocess"]["shards"]["sidecar_csv"])
    if explicit:
        d = Path(explicit).expanduser()
        return d, d / sidecar_name, f"--shard-dir {d}"
    run_json = coh / "preprocess_run.json"
    if run_json.exists():
        rec = json.loads(run_json.read_text())
        d = Path(rec["out_dir"])
        return d, Path(rec.get("sidecar_csv", d / sidecar_name)), f"preprocess_run.json -> {d}"
    return None, None, "no --shard-dir and no derived-data/cohort/preprocess_run.json"


def load_run_record(cfg) -> dict:
    run_json = cfg.path(cfg["paths"]["cohort_dir"]) / "preprocess_run.json"
    if run_json.exists():
        try:
            return json.loads(run_json.read_text())
        except Exception:
            return {}
    return {}


def load_crops(shard_dir: Path, rows: pd.DataFrame, image_format: str = "png") -> dict[str, np.ndarray]:
    """Extract the crops for `rows` from their shards. Opens each tar exactly once."""
    out: dict[str, np.ndarray] = {}
    if rows.empty or "shard" not in rows.columns:
        return out
    for shard, grp in rows.groupby("shard"):
        path = shard_dir / str(shard)
        if not path.exists():
            continue
        wanted = {f"{k}.{image_format}": k for k in grp["key"]}
        with tarfile.open(path, "r") as tf:
            for member in tf:
                key = wanted.get(member.name)
                if key is None:
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                out[key] = np.asarray(Image.open(io.BytesIO(fh.read())).convert("L"))
    return out


# =============================================================================
# BD-1: re-deriving the FULL FILM for the sampled rows
# =============================================================================
def load_path_table(cfg, log: logging.Logger | None = None) -> pd.DataFrame | None:
    """sop_uid -> dicom_path (+ the flags crop_stages needs), from the same manifest
    src.preprocess_images processed. Returns None when the cohort parquet is unavailable."""
    try:
        man = build_manifest(cfg)
    except Exception as exc:                       # parquet missing / regression tripped
        if log is not None:
            log.warning("cannot rebuild the manifest for full-film QA (%s: %s)",
                        type(exc).__name__, exc)
        return None
    keep = ["SOPInstanceUID_anon", "dicom_path", "view", "laterality", "contra_side",
            "index_side", "horizontal_flip", "inverted", "split"]
    out = man[keep].rename(columns={"SOPInstanceUID_anon": "sop_uid"})
    return out.set_index("sop_uid")


def film_stages_for_rows(rows: pd.DataFrame, paths: pd.DataFrame | None, dicom_root: Path | None,
                         params: PreprocessParams,
                         log: logging.Logger | None = None) -> tuple[dict[str, dict], dict]:
    """Re-run the crop pipeline from the DICOM for `rows` and return the stage dicts.

    Cheap by design: this touches only the sampled rows, not the 6,090-image cohort. The
    stages come from src.preprocess_images.crop_stages — the SAME code path that wrote
    the shard — so the rectangle drawn on panel A is the slice that was actually taken,
    not a re-derivation that could disagree with it.

    Returns (stages_by_key, diagnostics).
    """
    stages: dict[str, dict] = {}
    diag = {"attempted": 0, "ok": 0, "no_path_table": paths is None, "missing_file": 0,
            "no_dicom_root": dicom_root is None, "decode_error": 0, "errors": []}
    if dicom_root is None or paths is None or rows.empty:
        return stages, diag

    for r in rows.itertuples(index=False):
        sop = str(getattr(r, "sop_uid", ""))
        key = str(getattr(r, "key", ""))
        if sop not in paths.index:
            diag["missing_file"] += 1
            continue
        meta = paths.loc[sop]
        path = Path(dicom_root) / str(meta["dicom_path"])
        diag["attempted"] += 1
        if not path.exists():
            diag["missing_file"] += 1
            continue
        try:
            arr, _ = read_dicom(path, params)
            st = crop_stages(arr, view=str(meta["view"]), laterality=str(meta["laterality"]),
                             contra_side=str(meta["contra_side"]),
                             horizontal_flip=int(meta["horizontal_flip"]), params=params)
            st["index_side"] = str(meta["index_side"])
            st["laterality"] = str(meta["laterality"])
            st["horizontal_flip"] = int(meta["horizontal_flip"])
            stages[key] = st
            diag["ok"] += 1
        except Exception as exc:            # a bad QA tile must never kill the whole gate
            diag["decode_error"] += 1
            if len(diag["errors"]) < 5:
                diag["errors"].append(f"{type(exc).__name__}: {exc}")
    if log is not None and diag["attempted"]:
        log.info("full-film QA: re-read %d/%d sampled DICOMs (missing %d, errors %d)",
                 diag["ok"], diag["attempted"], diag["missing_file"], diag["decode_error"])
    return stages, diag


def _downsample(img: np.ndarray, max_px: int = 900) -> np.ndarray:
    step = max(1, int(np.ceil(max(img.shape) / float(max_px))))
    return img[::step, ::step]


def draw_film_panel(ax, stage: dict, label: str) -> None:
    """Panel A: the flip-corrected full film with the SELECTED half outlined."""
    film = _downsample(np.asarray(stage["film"], dtype=np.float32))
    h, w = film.shape
    ax.imshow(film, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")

    bounds = stage.get("half_bounds")
    scale = np.asarray(stage["film"]).shape[1] / float(max(1, w))
    if bounds is None:
        c0, c1 = 0, w
        kept_txt, other = "CONTRA (whole film)", None
    else:
        c0, c1 = int(bounds[0] / scale), int(bounds[1] / scale)
        kept_txt = "CONTRA (kept)"
        other = (c1, w) if c0 == 0 else (0, c0)
    ax.add_patch(mpatches.Rectangle((c0 - 0.5, -0.5), max(1, c1 - c0), h,
                                    fill=False, edgecolor="#00ff66", linewidth=1.6))
    ax.text((c0 + c1) / 2.0, h * 0.045, kept_txt, color="#00ff66", fontsize=4.0,
            ha="center", va="top", fontweight="bold")
    if other is not None:
        ax.text((other[0] + other[1]) / 2.0, h * 0.045, "INDEX\n(discarded)", color="#ff5555",
                fontsize=4.0, ha="center", va="top", fontweight="bold")
    ax.set_title(label, fontsize=4.2, pad=1.6)
    ax.set_xticks([]); ax.set_yticks([])


def draw_missing_film_panel(ax, why: str) -> None:
    ax.set_facecolor("0.15")
    ax.text(0.5, 0.5, "NO FULL FILM\n\nhalf-select NOT\nvisually verifiable\n\n" + why,
            ha="center", va="center", fontsize=4.2, color="#ff5555", fontweight="bold",
            transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])


def render_contact_sheet(sampled: pd.DataFrame, crops: dict[str, np.ndarray],
                         stages: dict[str, dict], index_of: dict[str, str],
                         views: list[str], n_per_cell: int, out_png: Path,
                         premirror: bool, degraded: bool, gate_reasons: list[str]) -> tuple[int, int, list[str]]:
    """Two-panel-per-sample contact sheet. Tiles carry an OPAQUE patient index only.

    Returns (n_crop_panels_drawn, n_film_panels_drawn, cells).
    """
    cells = [f"{v}|{cs}" for v in views for cs in ("L", "R")]
    cells = [c for c in cells if (sampled["cell"] == c).any()]
    n_rows = max(1, len(cells))
    n_cols = max(2, 2 * n_per_cell)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.5 * n_cols, 2.6 * n_rows), dpi=150,
                             squeeze=False)

    n_crop, n_film = 0, 0
    for i, cell in enumerate(cells):
        sub = sampled[sampled["cell"] == cell].reset_index(drop=True)
        for j in range(n_per_cell):
            ax_a, ax_b = axes[i, 2 * j], axes[i, 2 * j + 1]
            for ax in (ax_a, ax_b):
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4)
            if j >= len(sub):
                ax_a.set_facecolor("0.92"); ax_b.set_facecolor("0.92")
                continue
            r = sub.iloc[j]
            pidx = index_of.get(r["empi_anon"], "?")
            st = stages.get(r["key"])

            # ---- panel A: the full film with the selected half outlined ----
            if st is not None:
                lbl = (f"{pidx} lat={st['laterality']} idx={st['index_side']} "
                       f"con={r['contra_side']} hf={st['horizontal_flip']}\n"
                       f"half={st['half_selected']}  ({r['view'][:4]})")
                draw_film_panel(ax_a, st, lbl)
                n_film += 1
            else:
                draw_missing_film_panel(ax_a, f"{pidx} {r['view'][:4]} con={r['contra_side']}")

            # ---- panel B: the crop, PRE-mirror when we could recompute it ----
            img = st["premirror"] if (st is not None and premirror) else crops.get(r["key"])
            tag = "PRE-mirror" if (st is not None and premirror) else "final (mirrored)"
            if img is None:
                ax_b.set_facecolor("0.92")
                ax_b.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=5)
                continue
            ax_b.imshow(img, cmap="gray", vmin=0, vmax=255)
            n_crop += 1
            method = "ip" if r["crop_method"] == "intensity_profile" else "FB"
            msk = float(r["masked_pct"]) if "masked_pct" in r.index and pd.notna(r["masked_pct"]) else float("nan")
            ax_b.set_title(f"crop {tag}\n{method} q={float(r['crop_confidence']):.2f} "
                           f"msk={100.0 * msk:.0f}%", fontsize=4.2, pad=1.6)
        axes[i, 0].set_ylabel(cell.replace("|", "\ncontra="), fontsize=6)

    banner = []
    if gate_reasons:
        banner.append(SYNTHETIC_BANNER.replace("**", ""))
    if degraded:
        banner.append(DEGRADED_BANNER.replace("**", ""))
    title = ("Contralateral-knee crop QA — LEFT panel: the full film, flip-corrected, with the "
             "half the pipeline KEPT outlined in green (the discarded INDEX half is marked red). "
             "RIGHT panel: that crop before the left/right mirror.\n"
             "Both knees are native on every pre-index film, so the crop ALONE cannot tell you "
             "which half was taken — judge half-select on the LEFT panel.")
    if banner:
        title = "  ///  ".join(banner) + "\n" + title
    fig.suptitle(title, fontsize=7, y=0.997,
                 color=("#b00000" if banner else "black"),
                 fontweight=("bold" if banner else "normal"))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return n_crop, n_film, cells


def save_qa_panel(stage: dict, crop: np.ndarray | None, out_path: Path, label: str) -> None:
    """One reviewer-facing panel (film + crop) for an audit workbook row."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 4.2), dpi=130, squeeze=False)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    if stage is not None:
        draw_film_panel(ax_a, stage, label)
        img = stage["premirror"]
        tag = "crop (PRE-mirror)"
    else:
        draw_missing_film_panel(ax_a, label)
        img, tag = crop, "crop (final, mirrored)"
    ax_b.set_xticks([]); ax_b.set_yticks([])
    if img is not None:
        ax_b.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax_b.set_title(tag, fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Sampling
# =============================================================================
def sample_cells(side: pd.DataFrame, views: list[str], n_per_cell: int, seed: int) -> pd.DataFrame:
    """n_per_cell rows per (view x contra_side) cell, deterministic given the seed."""
    picks = []
    for view in views:
        for cs in ("L", "R"):
            cell = side[(side["view"] == view) & (side["contra_side"] == cs)]
            if cell.empty:
                continue
            take = cell.sample(n=min(n_per_cell, len(cell)), random_state=seed)
            picks.append(take.assign(cell=f"{view}|{cs}"))
    return pd.concat(picks).reset_index(drop=True) if picks else side.head(0).assign(cell=[])


def stratified_sample(df: pd.DataFrame, strata_cols: list[str], n_target: int,
                      seed: int, prefer: pd.Series | None = None) -> pd.DataFrame:
    """Proportional stratified sample of size ~n_target (largest-remainder allocation).

    Every non-empty stratum contributes at least one row so no cell of the design is
    invisible to the reviewers; the remainder is allocated proportionally and any
    shortfall is topped up at random from the unsampled pool.

    `prefer` is an optional boolean Series aligned to `df.index` naming rows to fill a
    stratum's slots FIRST. It changes neither the strata nor their quotas — only WHICH
    member of a stratum takes a slot — and it exists for one reason: a re-sample must
    not silently throw away rows whose reviewer panel can still be rendered. The
    full-film panel (the only thing that makes the `laterality` item answerable) is
    re-read from the source DICOM, and once that DICOM is gone a row that leaves the
    sample can never come back with a decidable panel. Preferring already-panelled rows
    introduces no bias, because those rows were themselves drawn at random from the same
    strata: "was in the previous random sample" carries no information about the image.
    """
    if df.empty:
        return df.copy()
    n_target = int(min(n_target, len(df)))
    groups = list(df.groupby(strata_cols, dropna=False, sort=True))
    sizes = np.array([len(g) for _, g in groups], dtype=float)
    quota = np.ones(len(groups), dtype=int)                      # at least 1 per stratum
    remaining = max(0, n_target - int(quota.sum()))
    if remaining > 0 and sizes.sum() > 0:
        share = sizes / sizes.sum() * remaining
        base = np.floor(share).astype(int)
        rem = remaining - int(base.sum())
        order = np.argsort(-(share - base))
        for k in order[:max(0, rem)]:
            base[k] += 1
        quota = quota + base
    quota = np.minimum(quota, sizes.astype(int))

    picks = []
    for (_, g), q in zip(groups, quota):
        q = int(q)
        if q <= 0:
            continue
        if prefer is None:
            picks.append(g.sample(n=q, random_state=seed))
            continue
        mask = prefer.reindex(g.index).fillna(False).astype(bool)
        head, tail = g[mask], g[~mask]
        take = head if len(head) <= q else head.sample(n=q, random_state=seed)
        short = q - len(take)
        if short > 0 and len(tail):
            take = pd.concat([take, tail.sample(n=min(short, len(tail)), random_state=seed)])
        picks.append(take)
    out = pd.concat(picks) if picks else df.head(0)
    if len(out) < n_target:
        rest = df.loc[~df.index.isin(out.index)]
        extra = min(len(rest), n_target - len(out))
        if extra:
            if prefer is None:
                out = pd.concat([out, rest.sample(n=extra, random_state=seed)])
            else:
                # Shuffle first, then float the preferred rows to the front, so the
                # top-up is still random within "panelled" and "not panelled".
                shuffled = rest.sample(frac=1.0, random_state=seed)
                pref_first = prefer.reindex(shuffled.index).fillna(False).astype(bool)
                out = pd.concat([out, shuffled[pref_first].head(extra),
                                 shuffled[~pref_first].head(max(0, extra - int(pref_first.sum())))])
    return out.sort_index()


# =============================================================================
# Protocol section 23 (i) — IMAGE-LEVEL audit
# =============================================================================
def build_image_audit(cfg, side_all: pd.DataFrame, audit_splits: list[str], min_images: int,
                      items: list[str], n_reviewers: int, seed: int,
                      index_of: dict[str, str],
                      full_film_keys: set[str] | None = None,
                      prefer_keys: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Blank adjudication workbook: one row per sampled image, one column per (item x reviewer).

    NOT OUTCOME-UNBLINDING. This is LABEL/CROP quality assurance and it precedes model
    registration: the reviewer sees pixels and acquisition metadata, and the workbook
    deliberately carries NO outcome column (no event_indicator, no time_from_landmark,
    no event date). Nothing here reveals a test-set label or informs model selection, so
    the sample spans config `audit_splits` — including test — exactly as protocol
    section 23 requires ("a stratified random sample of at least 400 index images").

    Stratified on split x view x contra_side x bilateral-vs-unilateral, because those are
    the strata whose failure modes differ: only bilateral frontals undergo the half-select.

    `full_film_keys` names the rows for which a FULL-FILM reviewer panel already exists on
    disk; they are flagged `panel_has_full_film`. This matters because the source DICOMs are
    no longer available: a row drawn today that has no panel yet can only ever get a
    CROP-ONLY panel, on which the `laterality` item is undecidable by construction (both
    knees are native pre-index, the mirror removes the left/right cue, the border mask
    removes the marker). A reviewer must score that item NOT_ASSESSABLE rather than guess,
    and the workbook has to say which rows those are.

    `prefer_keys` (default: `full_film_keys`) names rows to fill a stratum's slots first.
    Pass the PREVIOUS sample's keys to re-draw over an enlarged frame without discarding
    the rows whose panel is already decidable — see `stratified_sample` for why that is
    not a biased draw.
    """
    pool = side_all[side_all["split"].isin(audit_splits)].copy()
    info = {"splits_requested": list(audit_splits),
            "splits_available": sorted(pool["split"].unique().tolist()),
            "splits_missing": sorted(set(audit_splits) - set(pool["split"].unique().tolist())),
            "pool_size": int(len(pool)), "min_images": int(min_images)}
    if pool.empty:
        return pool, info
    pool["laterality_kind"] = np.where(pool["laterality"].astype(str) == "B",
                                       "bilateral_B", "unilateral")
    anchor = prefer_keys if prefer_keys is not None else full_film_keys
    prefer = pool["key"].astype(str).isin(set(anchor)) if anchor else None
    take = stratified_sample(pool, ["split", "view", "contra_side", "laterality_kind"],
                             min_images, seed, prefer=prefer).reset_index(drop=True)

    take["qa_index"] = take["empi_anon"].map(index_of).fillna("")
    take["crop_png"] = take["key"].astype(str) + ".png"
    take["qa_panel_png"] = take["key"].astype(str) + ".png"
    take["panel_has_full_film"] = take["key"].astype(str).isin(set(full_film_keys or ()))
    for k in range(1, int(n_reviewers) + 1):
        for item in items:
            take[f"{item}_r{k}"] = ""            # reviewer k scores OK / ERROR
        take[f"notes_r{k}"] = ""
    for item in items:
        take[f"{item}_adjudicated"] = ""         # consensus / third reviewer
    take["adjudicator_notes"] = ""

    cols = ["qa_index", "empi_anon", "split", "view", "laterality", "laterality_kind",
            "contra_side", "index_side", "horizontal_flip", "inverted", "half_selected",
            "orientation", "mirrored", "crop_method", "crop_confidence", "masked_pct",
            "out_size", "shard", "key", "crop_png", "qa_panel_png", "panel_has_full_film"]
    cols = [c for c in cols if c in take.columns]
    review_cols = [c for c in take.columns if c.endswith(tuple(
        [f"_r{k}" for k in range(1, int(n_reviewers) + 1)])) or c.endswith("_adjudicated")]
    take = take[cols + review_cols + ["adjudicator_notes"]]
    info["n_sampled"] = int(len(take))
    info["by_split"] = take["split"].value_counts().to_dict()
    info["by_view"] = take["view"].value_counts().to_dict()
    info["by_laterality_kind"] = take["laterality_kind"].value_counts().to_dict()
    info["n_with_full_film_panel"] = int(take["panel_has_full_film"].sum())
    info["n_crop_only_panel"] = int((~take["panel_has_full_film"]).sum())
    info["n_strata"] = int(take.groupby(
        ["split", "view", "contra_side", "laterality_kind"], dropna=False).ngroups)
    return take, info


def stable_index_map(existing_csv: Path, patients) -> dict[str, str]:
    """empi_anon -> opaque qa_index, PRESERVING any assignment already on disk.

    The index is burned into every reviewer panel PNG as its title (`P0026 fron ...`), so
    renumbering would silently re-label 584 images a reviewer is about to adjudicate.
    Patients already in the key keep their index; new ones continue from the current max.
    """
    prev: dict[str, str] = {}
    if existing_csv.exists():
        old = pd.read_csv(existing_csv, dtype=str)
        if {"empi_anon", "qa_index"}.issubset(old.columns):
            prev = dict(zip(old["empi_anon"].astype(str), old["qa_index"].astype(str)))
    nxt = 0
    for v in prev.values():
        try:
            nxt = max(nxt, int(str(v).lstrip("P")))
        except ValueError:
            continue
    out = dict(prev)
    for p in sorted(str(x) for x in patients):
        if p not in out:
            nxt += 1
            out[p] = f"P{nxt:04d}"
    return out


def load_sidecars(paths: list[Path], log: logging.Logger | None = None) -> pd.DataFrame:
    """Concatenate several preprocess sidecars into ONE frame, tagged with their shard dir.

    src.preprocess_images writes one sidecar per run and `preprocess_run.json` records only
    the LAST one, so the train+val run (2026-07-26) and the test run (2026-07-29) live in
    two separate files. The protocol section 23 audit spans config `audit_splits`, which
    includes test, so the audit frame is the UNION of the runs, not whichever ran last.
    """
    frames = []
    for p in paths:
        p = Path(p).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"sidecar not found: {p}")
        df = pd.read_csv(p, dtype={"empi_anon": str, "sop_uid": str})
        df["_shard_dir"] = str(p.parent)
        frames.append(df)
        if log is not None:
            log.info("sidecar %s: %d rows, splits %s", _rel(p), len(df),
                     df["split"].value_counts().to_dict())
    if not frames:
        raise ValueError("no sidecars given")
    out = pd.concat(frames, ignore_index=True)
    n_dup = int(out["key"].duplicated().sum())
    if n_dup and log is not None:
        log.warning("%d duplicate crop keys across sidecars — keeping the first", n_dup)
    return out.drop_duplicates("key").reset_index(drop=True)


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. NaN when it is undefined.

    kappa = (po - pe) / (1 - pe). It is UNDEFINED when pe == 1, which happens whenever
    both reviewers used exactly one category — i.e. perfect agreement with no variation,
    the most likely result of a clean audit. Returning NaN and saying so is correct;
    reporting kappa = 0 there would read as chance-level agreement and be badly wrong.
    """
    po, pe, n = _kappa_po_pe(a, b)
    if n == 0 or abs(1.0 - pe) < 1e-12:
        return float("nan")
    return (po - pe) / (1.0 - pe)


def _kappa_po_pe(a, b) -> tuple[float, float, int]:
    """Observed and chance agreement for two raters over the same items."""
    a = list(a); b = list(b)
    n = len(a)
    if n == 0 or n != len(b):
        return (float("nan"), float("nan"), 0)
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)), dtype=float)
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1.0
    po = float(np.trace(m)) / n
    pe = float((m.sum(axis=0) * m.sum(axis=1)).sum()) / float(n * n)
    return (po, pe, n)


def cohens_kappa_se(a: list[str], b: list[str]) -> float:
    """SE(kappa) ~= sqrt[ p_o(1 - p_o) / (n (1 - p_e)^2) ]. NaN wherever kappa is.

    The large-sample approximation the protocol's analysis plan names. It is the one a
    reader can check by hand from the published p_o, p_e and n, which matters more here
    than a bootstrap would: the whole point of the audit is that somebody else can
    recompute it. It is anticonservative when kappa is near 1 with a small n, so the
    interval is reported as kappa +/- z*SE and labelled as the normal approximation.
    """
    po, pe, n = _kappa_po_pe(a, b)
    if n == 0 or not np.isfinite(po) or abs(1.0 - pe) < 1e-12:
        return float("nan")
    return float(np.sqrt(po * (1.0 - po) / (n * (1.0 - pe) ** 2)))


# The audit reports proportions that are routinely 1.0 (a clean audit is x == n), where
# the Wald interval collapses to zero width and would claim 100% to 100%. Wilson does
# not degenerate, and the difference is the entire reason the test sample was extended:
# 41 of 41 bottoms out at 91.4%, 101 of 101 at 96.3%.
WILSON_Z = 1.96


def wilson_interval(x: int, n: int, z: float = WILSON_Z) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion. Returns (p_hat, lo, hi).

    centre     = (p + z^2/2n) / (1 + z^2/n)
    half-width = z * sqrt( p(1-p)/n + z^2/4n^2 ) / (1 + z^2/n)

    n == 0 returns NaNs rather than raising: an item nobody could assess has no
    proportion, and the caller reports the empty denominator instead of a number.
    """
    n = int(n)
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = float(x) / n
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = float(z) * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (float(p), float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def backout_sens_spec(ppv: float, npv: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """Sensitivity and specificity implied by PPV, NPV and the two cohort strata sizes.

    Under the audit's 100-event / 100-non-event stratified draw the DIRECTLY estimable
    quantities are PPV inside the algorithm-positive stratum and NPV inside the negative
    one; sensitivity and specificity are not, because the sampling fractions differ by a
    factor of about six. Rescaling by the cohort counts N+ and N- recovers them:

        Sens = PPV*N+ / (PPV*N+ + (1 - NPV)*N-)
        Spec = NPV*N- / (NPV*N- + (1 - PPV)*N+)

    Reading the naive in-sample rate as a cohort rate is the mistake this exists to
    prevent, and it is not a small one.
    """
    if not (np.isfinite(ppv) and np.isfinite(npv)) or n_pos < 0 or n_neg < 0:
        return (float("nan"), float("nan"))
    tp = ppv * n_pos
    fn = (1.0 - npv) * n_neg
    tn = npv * n_neg
    fp = (1.0 - ppv) * n_pos
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return (float(sens), float(spec))


def _normalize_score(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().upper()
    if s == "" or s in {"NAN", "NA", "NONE"}:
        return None
    if s in _OK_ALIASES:
        return SCORE_OK
    if s in _ERROR_ALIASES:
        return SCORE_ERROR
    if s in _NA_ALIASES:
        return SCORE_NA
    return "UNPARSED"


def _normalize_side(v) -> str | None:
    """"L" / "R" / SCORE_NA / "UNPARSED" / None, on the same contract as _normalize_score.

    None still means "not reviewed yet", so a blank cell and a cell the reviewer marked
    NOT_ASSESSABLE stay distinguishable in a half-finished workbook.
    """
    if v is None:
        return None
    s = str(v).strip().upper()
    if s == "" or s in {"NAN", "NA", "NONE"}:
        return None
    if s in _NA_ALIASES:
        return SCORE_NA
    return _SIDE_ALIASES.get(s, "UNPARSED")


def _normalize_date(v) -> str | None:
    """An ISO date string / SCORE_NA / "UNPARSED" / None, same contract again.

    A reviewer who answers "no event" leaves the date blank, which parses to None and
    drops the row out of the date denominator without any special case: the date items
    are defined only over the records where both reviewers found an event.
    """
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.upper() in {"NAN", "NA", "NONE"}:
        return None
    if s.upper() in _NA_ALIASES:
        return SCORE_NA
    try:
        return pd.Timestamp(s).date().isoformat()
    except Exception:
        return "UNPARSED"


def _outcome_normalizer(item: str):
    """The parser that belongs to one outcome-audit item."""
    if item in OUTCOME_AUDIT_SIDE_ITEMS:
        return _normalize_side
    if item in OUTCOME_AUDIT_DATE_ITEMS:
        return _normalize_date
    return _normalize_score


def score_image_audit(cfg, workbook: Path, log: logging.Logger) -> int:
    """Read a FILLED image-audit workbook; report agreement, kappa and critical errors.

    Writes the aggregate (no ids) to config crop_qa.image_audit_csv. A workbook that has
    not been filled in yet is reported as "awaiting reviewer input", not an error.
    """
    qa = cfg["crop_qa"]
    items = list(qa["score_items"])
    n_rev = int(qa["n_reviewers"])
    thresh = float(qa["critical_error_threshold"])
    out_csv = cfg.path(qa["image_audit_csv"])

    if not workbook.exists():
        log.error("image-audit workbook not found: %s", workbook)
        return 2
    wb = pd.read_csv(workbook, dtype=str)
    log.info("scoring %d workbook rows from %s (%d reviewers, %d items, threshold %.1f%%)",
             len(wb), workbook, n_rev, len(items), 100.0 * thresh)

    rows: list[dict] = []
    expanded: list[str] = []
    total_scored = 0
    for item in items:
        cols = [f"{item}_r{k}" for k in range(1, n_rev + 1)]
        missing = [c for c in cols if c not in wb.columns]
        if missing:
            rows.append({"item": item, "status": f"missing columns {missing}",
                         "n_scored": 0, "raw_agreement": "", "cohens_kappa": "",
                         "critical_error_rate": "", "n_critical": "", "exceeds_threshold": "",
                         "n_unparsed": 0, "n_not_assessable": 0})
            continue
        scored = wb[cols].map(_normalize_score)
        n_unparsed = int((scored == "UNPARSED").sum().sum())
        # A row is NOT_ASSESSABLE as soon as either reviewer says so: agreement, kappa and
        # the critical-error rate are all defined over the rows that were DECIDABLE, and a
        # row one reviewer could not decide is not one of them.
        not_assessable = (scored == SCORE_NA).any(axis=1)
        n_na = int(not_assessable.sum())
        complete = (scored.notna().all(axis=1) & (scored != "UNPARSED").all(axis=1)
                    & ~not_assessable)
        sub = scored[complete]
        total_scored += int(len(sub))
        if sub.empty:
            rows.append({"item": item, "status": "awaiting reviewer input", "n_scored": 0,
                         "raw_agreement": "", "cohens_kappa": "", "critical_error_rate": "",
                         "n_critical": "", "exceeds_threshold": "", "n_unparsed": n_unparsed,
                         "n_not_assessable": n_na})
            continue

        # Raw agreement / kappa are defined pairwise; with n_reviewers == 2 this is the
        # single pair protocol section 23 asks for.
        a = sub[cols[0]].tolist()
        b = sub[cols[1]].tolist() if n_rev >= 2 else a
        agree = float(np.mean([x == y for x, y in zip(a, b)]))
        kappa = cohens_kappa(a, b) if n_rev >= 2 else float("nan")
        # A critical error is an image ANY reviewer flagged: conservative, because the
        # protocol expands the review when a critical error exceeds 2%.
        n_crit = int(sum(1 for x, y in zip(a, b) if SCORE_ERROR in (x, y)))
        rate = n_crit / float(len(sub))
        over = rate > thresh
        if over:
            expanded.append(f"{item} ({100.0 * rate:.2f}% > {100.0 * thresh:.2f}%)")
        rows.append({
            "item": item,
            "status": "scored" if n_rev >= 2 else "single reviewer (kappa undefined)",
            "n_scored": int(len(sub)),
            "raw_agreement": round(agree, 4),
            "cohens_kappa": ("undefined (no variation)" if np.isnan(kappa) else round(kappa, 4)),
            "critical_error_rate": round(rate, 4),
            "n_critical": n_crit,
            "exceeds_threshold": bool(over),
            "n_unparsed": n_unparsed,
            "n_not_assessable": n_na,
        })

    summary = pd.DataFrame(rows)
    summary["n_workbook_rows"] = int(len(wb))
    summary["critical_error_threshold"] = thresh
    summary["n_reviewers"] = n_rev
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    log.info("image-audit aggregate -> %s", out_csv)
    for r in rows:
        log.info("  %-16s %-28s n=%s agree=%s kappa=%s crit=%s n/a=%s", r["item"], r["status"],
                 r.get("n_scored"), r.get("raw_agreement"), r.get("cohens_kappa"),
                 r.get("critical_error_rate"), r.get("n_not_assessable"))
    if total_scored == 0:
        log.warning("AWAITING REVIEWER INPUT: no item has two completed reviewer columns yet. "
                    "Fill %s (each cell OK, ERROR or %s) and re-run --score.", workbook, SCORE_NA)
        return 0
    if expanded:
        log.error("*** EXPAND THE REVIEW *** critical-error rate exceeds "
                  "critical_error_threshold=%.2f%% for: %s. Protocol section 23 requires the "
                  "review to be EXPANDED (draw a further stratified sample of the affected "
                  "stratum, re-adjudicate, and do not proceed to training on the current "
                  "sample).", 100.0 * thresh, "; ".join(expanded))
        # The 2% rule is a GATE, so a failing gate must not exit 0. Anything scripting this
        # module (a Makefile, CI, `&&` in a shell) reads the status code, not the log.
        return 2
    log.info("no item exceeds critical_error_threshold=%.2f%%", 100.0 * thresh)
    return 0


def rebuild_image_audit(cfg, sidecar_paths: list[Path], log: logging.Logger,
                        write_panels: bool = True, backup_name: str | None = None) -> int:
    """Rebuild ONLY the protocol section 23 (i) workbook + its reviewer panels.

    A targeted mode, not a re-run of the gate. The full `main()` re-renders the contact
    sheet, the checklist and both other audits; re-running it today would rewrite a
    signed-off-pending checklist from a DICOM tree that no longer exists and would sample
    the contact sheet from whichever run wrote `preprocess_run.json` last. This entry
    point touches four things and nothing else: the index key, the image-audit workbook,
    its backup, and the missing panel PNGs.

    Why it exists: the workbook on disk is train-344 / val-56 / test-0, because it was
    built on 2026-07-26 and the 1,216 test crops were not written until 2026-07-29.
    `crop_qa.audit_splits` has always asked for all three.
    """
    coh = cfg.path(cfg["paths"]["cohort_dir"])
    # `backup_name` is a caller-supplied FILENAME joined onto the cohort directory, which
    # is exactly where the two sealed artifacts live, so `--backup-workbook train_arms.json`
    # would have copied the image-audit workbook over the record of the single sealed read
    # and returned 0. Checked HERE rather than at the copy, so the refusal costs nothing
    # and lands before the re-draw.
    backup_path = (assert_not_frozen_artifact(coh / backup_name, what="--backup-workbook")
                   if backup_name else None)
    qa = cfg["crop_qa"]
    seed = int(cfg["reproducibility"]["random_seed"])
    image_format = str(cfg["preprocess"]["shards"]["image_format"])
    panel_dir = coh / QA_PANEL_DIR

    side_all = load_sidecars(sidecar_paths, log)
    log.info("audit frame: %d crops / %d patients, splits %s", len(side_all),
             side_all["empi_anon"].nunique(), side_all["split"].value_counts().to_dict())

    # Panels already on disk were rendered WITH the full film (run.log, 584/584). The
    # DICOMs are gone, so this set can never grow — it is the decidability frontier.
    full_film_keys = {p.stem for p in panel_dir.glob(f"*.{image_format}")} if panel_dir.exists() else set()
    log.info("%d existing reviewer panels carry a full film (source DICOMs are gone, so no "
             "new full-film panel can be rendered)", len(full_film_keys))

    index_of = stable_index_map(coh / INDEX_KEY_CSV, side_all["empi_anon"].unique())
    pd.DataFrame({"empi_anon": list(index_of), "qa_index": list(index_of.values())}
                 ).sort_values("qa_index").to_csv(coh / INDEX_KEY_CSV, index=False)

    # Anchor the re-draw on the PREVIOUS sample, not on every panel on disk. Both keep the
    # same number of decidable rows, but anchoring on the previous sample makes the train
    # and val portion a verifiable SUBSET of it, whereas anchoring on all panels would also
    # recruit the protocol section 7 panels — and that sample deliberately over-samples
    # side_source == "recovered", which would leak an enrichment into this one.
    wb_path = coh / IMAGE_AUDIT_WORKBOOK
    prefer_keys = full_film_keys
    if wb_path.exists():
        prev = pd.read_csv(wb_path, dtype=str)
        if "key" in prev.columns:
            prefer_keys = set(prev["key"].astype(str)) & full_film_keys
            log.info("anchoring the re-draw on %d rows of the previous sample", len(prefer_keys))

    take, info = build_image_audit(
        cfg, side_all, list(qa["audit_splits"]), int(qa["image_audit_min_images"]),
        list(qa["score_items"]), int(qa["n_reviewers"]), seed, index_of,
        full_film_keys=full_film_keys, prefer_keys=prefer_keys)
    info["n_carried_over"] = int(take["key"].astype(str).isin(prefer_keys).sum())
    if backup_path is not None and wb_path.exists():
        backup = backup_path
        if backup.exists():
            log.info("backup already present, not overwriting: %s", backup)
        else:
            backup.write_bytes(wb_path.read_bytes())
            log.info("previous workbook preserved -> %s", backup)
    take.to_csv(wb_path, index=False)
    log.info("image audit workbook -> %s (%d rows; by split %s; by view %s; %d strata; "
             "%d carried over from the previous sample)", wb_path, len(take), info["by_split"],
             info["by_view"], info["n_strata"], info["n_carried_over"])
    log.info("panels: %d rows keep a FULL-FILM panel, %d rows are CROP-ONLY (the `laterality` "
             "item is undecidable on those and must be scored %s)",
             info["n_with_full_film_panel"], info["n_crop_only_panel"], SCORE_NA)
    if info.get("splits_missing"):
        log.warning("audit_splits %s are still absent from the frame", info["splits_missing"])

    n_new = 0
    if write_panels:
        need = take[~take["panel_has_full_film"]].merge(
            side_all[["key", "_shard_dir"]], on="key", how="left")
        panel_dir.mkdir(parents=True, exist_ok=True)
        for shard_dir, grp in need.groupby("_shard_dir"):
            crops = load_crops(Path(str(shard_dir)), grp, image_format)
            for r in grp.itertuples(index=False):
                key = str(r.key)
                img = crops.get(key)
                if img is None:
                    log.warning("no crop in %s for %s — panel not written", _rel(shard_dir), key)
                    continue
                label = (f"{r.qa_index} {str(r.view)[:4]} lat={r.laterality} "
                         f"idx={r.index_side} con={r.contra_side} hf={r.horizontal_flip}\n"
                         f"source DICOM unavailable — half-select NOT verifiable")
                save_qa_panel(None, img, panel_dir / f"{key}.{image_format}", label)
                n_new += 1
        log.info("wrote %d NEW crop-only reviewer panels -> %s", n_new, panel_dir)

    log.info("score it with: python3 -m src.qa_review_app --mode image --reviewer <name>")
    return 0


# =============================================================================
# Protocol section 23 (ii) — OUTCOME-RECORD audit
# =============================================================================
def outcome_audit_pool(cfg) -> pd.DataFrame:
    """The LOCKED cohort, with the outcome fields and the split, as one sampling frame.

    outcomes.parquet is a superset (6,381 rows); the audit universe is the locked cohort,
    so the merge is an inner join onto final_cohort and never the other way round.
    """
    coh = cfg.path(cfg["paths"]["cohort_dir"])
    fc = pd.read_parquet(coh / "final_cohort.parquet")[
        ["empi_anon", "index_date", "index_side", "contra_side", "side_source",
         "n_concordant_signals", "primary_event", "event_date", "days_index_to_event",
         "event_indicator", "time_from_landmark", "landmark_date", "last_observed",
         "censor_reason"]]
    out = pd.read_parquet(coh / "outcomes.parquet")[
        ["empi_anon", "primary_event", "event_date", "days_index_to_event",
         "has_contra_27447_day_0_90", "upper_bound_event", "composite_uni_event",
         "augmented_event", "side_source"]]
    sp = pd.read_parquet(coh / "patient_splits.parquet")[["empi_anon", "split"]]
    pool = fc.merge(out, on="empi_anon", how="inner", suffixes=("", "_outcomes"))
    return pool.merge(sp, on="empi_anon", how="left")


def attach_cpt_chronology(cfg, take: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the decodable `cpt_chronology` string, and return the long CPT rows with it.

    One chronology entry per knee-arthroplasty CPT line, as
    `<date> d<days from index> <CPT> [<laterality modifier>]`, joined by " ; ". That
    string is the ONLY evidence the reviewer gets: it is what makes the audit blind to
    the derived label, and it is why the audit can run at all now that the source DICOMs
    are gone.
    """
    codes = [str(c) for c in cfg["prior_knee_arthroplasty_cpt"].keys()]
    cpt = pd.read_parquet(cfg.parquet_path("cpt"),
                          columns=["empi_anon", "cpt_code", "cpt_group_modifier", "date_anon"])
    cpt["cpt_code"] = cpt["cpt_code"].astype(str).str.strip().str.zfill(5)
    cpt = cpt[cpt["empi_anon"].isin(set(take["empi_anon"])) & cpt["cpt_code"].isin(codes)]
    cpt = cpt.sort_values(["empi_anon", "date_anon", "cpt_code"]).reset_index(drop=True)
    cpt = cpt.merge(take[["empi_anon", "index_date", "index_side", "contra_side"]],
                    on="empi_anon", how="left")
    cpt["days_from_index"] = (pd.to_datetime(cpt["date_anon"]) -
                              pd.to_datetime(cpt["index_date"])).dt.days
    cpt["modifier"] = cpt["cpt_group_modifier"].fillna("(none)")
    cpt_long = cpt[["empi_anon", "date_anon", "days_from_index", "cpt_code", "modifier",
                    "index_date", "index_side", "contra_side"]]

    chrono = (cpt_long.assign(_s=cpt_long["date_anon"].astype(str) + " d"
                              + cpt_long["days_from_index"].astype("Int64").astype(str)
                              + " " + cpt_long["cpt_code"] + " [" + cpt_long["modifier"] + "]")
              .groupby("empi_anon")["_s"].agg(" ; ".join).rename("cpt_chronology").reset_index())
    n_rows = cpt_long.groupby("empi_anon").size().rename("n_knee_arthroplasty_cpt_rows").reset_index()
    take = take.merge(chrono, on="empi_anon", how="left").merge(n_rows, on="empi_anon", how="left")
    take["cpt_chronology"] = take["cpt_chronology"].fillna("(no knee-arthroplasty CPT rows)")
    take["n_knee_arthroplasty_cpt_rows"] = take["n_knee_arthroplasty_cpt_rows"].fillna(0).astype(int)
    return take, cpt_long


def build_outcome_audit(cfg, min_records: int, seed: int,
                        log: logging.Logger | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """>= min_records outcome records with the CPT chronology needed to adjudicate them.

    A SEPARATE sample from the image audit (protocol section 23: "A second sample of at
    least 200 outcome records will be reviewed using CPT chronology and available
    post-event images"). Events are deliberately over-sampled: the endpoint being
    validated is the EVENT, and a sample drawn at the natural 14% prevalence would give
    a reviewer ~28 events to check.

    Returns (workbook, cpt_rows_long, info).
    """
    pool = outcome_audit_pool(cfg)
    n_events = int(pool["primary_event"].astype(bool).sum())

    n_target = int(min(min_records, len(pool)))
    n_ev_take = int(min(n_events, max(1, n_target // 2)))
    ev = pool[pool["primary_event"].astype(bool)]
    nonev = pool[~pool["primary_event"].astype(bool)]
    take_ev = stratified_sample(ev, ["side_source"], n_ev_take, seed) if n_ev_take else ev.head(0)
    take_ne = stratified_sample(nonev, ["side_source"], n_target - len(take_ev), seed)
    take = pd.concat([take_ev, take_ne])
    if len(take) < n_target:
        rest = pool.loc[~pool.index.isin(take.index)]
        extra = min(len(rest), n_target - len(take))
        if extra:
            take = pd.concat([take, rest.sample(n=extra, random_state=seed)])
    take = take.reset_index(drop=True)

    # ---- the CPT chronology the reviewer adjudicates against ----
    take, cpt_long = attach_cpt_chronology(cfg, take)

    # blank reviewer columns
    take["reviewer_event_confirmed_Y_N"] = ""
    take["reviewer_event_date"] = ""
    take["reviewer_event_side"] = ""
    take["reviewer_agrees_with_primary_event_Y_N"] = ""
    take["reviewer_notes"] = ""

    cols = ["empi_anon", "split", "side_source", "n_concordant_signals", "index_date",
            "index_side", "contra_side", "primary_event", "event_date",
            "days_index_to_event", "event_indicator", "time_from_landmark",
            "landmark_date", "last_observed", "censor_reason",
            "has_contra_27447_day_0_90", "upper_bound_event", "composite_uni_event",
            "augmented_event", "n_knee_arthroplasty_cpt_rows", "cpt_chronology",
            "reviewer_event_confirmed_Y_N", "reviewer_event_date", "reviewer_event_side",
            "reviewer_agrees_with_primary_event_Y_N", "reviewer_notes"]
    cols = [c for c in cols if c in take.columns]
    take = take[cols].sort_values(["primary_event", "side_source", "empi_anon"],
                                  ascending=[False, True, True]).reset_index(drop=True)

    info = {
        "n_sampled": int(len(take)),
        "min_required": int(min_records),
        "cohort_pool": int(len(pool)),
        "cohort_events": n_events,
        "n_events_sampled": int(take["primary_event"].astype(bool).sum()),
        "n_nonevents_sampled": int((~take["primary_event"].astype(bool)).sum()),
        "by_side_source": take["side_source"].value_counts().to_dict(),
        "by_split": take["split"].value_counts().to_dict(),
        "n_with_cpt_rows": int((take["n_knee_arthroplasty_cpt_rows"] > 0).sum()),
        "n_cpt_rows_total": int(len(cpt_long)),
    }
    if log is not None:
        log.info("outcome-record audit: %d records (%d events / %d non-events) from a %d-patient "
                 "cohort pool; %d knee-arthroplasty CPT rows attached",
                 info["n_sampled"], info["n_events_sampled"], info["n_nonevents_sampled"],
                 info["cohort_pool"], info["n_cpt_rows_total"])
    return take, cpt_long, info


# -----------------------------------------------------------------------------
# The reviewer-response extension (R3.1): 60 EXTRA test-split records
# -----------------------------------------------------------------------------
def draw_outcome_audit_extension(pool: pd.DataFrame, already: set[str], n_extra: int,
                                 seed: int, split: str = "test") -> pd.DataFrame:
    """`n_extra` further records from `split`, DISJOINT from the records already drawn.

    Reviewer 3 asks whether the index side holds on the test patients, and the
    pre-specified sample carries only 41 of them: 41 of 41 correct bottoms out at a
    Wilson lower bound of 91.4%, which is not an answer. 101 of 101 reaches 96.3%.

    The extension is ADDITIVE and it is drawn separately for a reason. Re-drawing all 200
    from the test split would give a tighter interval and would also abandon the
    pre-specified sample, which is the thing that closes deviation D22; a reviewer would
    read it, correctly, as changing the sample after reading the reviews. So the 200
    stand exactly as drawn, the extension carries its own seed and its own stratum label,
    and every statistic is reported for both strata separately as well as pooled.

    Kept as a pure function over a frame so the design is testable without the cohort
    parquets. Event/non-event balance and the side_source stratification mirror
    `build_outcome_audit`, so the extension is the same design restricted to one split.
    """
    rest = pool[(pool["split"] == split) & (~pool["empi_anon"].isin(set(already)))]
    n_extra = int(min(max(0, n_extra), len(rest)))
    if n_extra == 0:
        return rest.head(0).reset_index(drop=True)
    ev = rest[rest["primary_event"].astype(bool)]
    ne = rest[~rest["primary_event"].astype(bool)]
    n_ev = int(min(len(ev), max(1, n_extra // 2))) if len(ev) else 0
    take_ev = stratified_sample(ev, ["side_source"], n_ev, seed) if n_ev else ev.head(0)
    take_ne = stratified_sample(ne, ["side_source"], n_extra - len(take_ev), seed)
    take = pd.concat([take_ev, take_ne])
    if len(take) < n_extra:
        spare = rest.loc[~rest.index.isin(take.index)]
        top_up = min(len(spare), n_extra - len(take))
        if top_up:
            take = pd.concat([take, spare.sample(n=top_up, random_state=seed)])
    return take.sort_index().reset_index(drop=True)


def widen_outcome_audit_workbook(base: pd.DataFrame, n_reviewers: int = 2,
                                 items: tuple[str, ...] = OUTCOME_AUDIT_ITEMS,
                                 shuffle_seed: int | None = None) -> pd.DataFrame:
    """Turn the single-reviewer outcome workbook into the two-reviewer adjudication sheet.

    Mirrors the `<item>_r1` / `<item>_r2` / `<item>_adjudicated` triplet layout that
    `image_audit_workbook.csv` already uses, with `notes_r<k>` and `adjudicator_notes`,
    so both protocol section 23 audits merge and score through the same shape.

    Two things change beyond widening:

    * every algorithmically derived column is renamed with the `derived_` prefix, which
      turns the blinding rule into something a test can assert rather than a habit;
    * `empi_anon` is replaced by an opaque `record_index`. The workbook is a reviewer
      deliverable and therefore leaves `derived-data/`, which is the only git-ignored
      tree in the project; the id -> index key stays behind under `derived-data/`, the
      same split `crop_qa_index_key.csv` already makes for the contact sheet.

    `shuffle_seed` reorders the rows before the index is assigned, and it is not
    cosmetic: the pre-specified sample is sorted with all 100 events first, so a
    reviewer working down an unshuffled sheet would learn the derived label from the row
    number alone and the blinding would be worth nothing.
    """
    df = base.copy()
    if shuffle_seed is not None:
        df = df.sample(frac=1.0, random_state=int(shuffle_seed)).reset_index(drop=True)
    df = df.reset_index(drop=True)
    df["record_index"] = [f"A{i + 1:04d}" for i in range(len(df))]
    if "sample_stratum" not in df.columns:
        df["sample_stratum"] = OUTCOME_AUDIT_STRATUM_BASE

    ren = {c: f"{DERIVED_PREFIX}{c}" for c in OUTCOME_AUDIT_DERIVED_COLUMNS if c in df.columns}
    df = df.rename(columns=ren)

    for k in range(1, n_reviewers + 1):
        for it in items:
            df[f"{it}_r{k}"] = ""
        df[f"notes_r{k}"] = ""
    for it in items:
        df[f"{it}_adjudicated"] = ""
    df["adjudicator_notes"] = ""

    context = ["record_index", "sample_stratum", "split", "side_source",
               "n_concordant_signals", "index_date", "n_knee_arthroplasty_cpt_rows",
               "cpt_chronology"]
    derived = [f"{DERIVED_PREFIX}{c}" for c in OUTCOME_AUDIT_DERIVED_COLUMNS]
    reviewer: list[str] = []
    for k in range(1, n_reviewers + 1):
        reviewer += [f"{it}_r{k}" for it in items] + [f"notes_r{k}"]
    reviewer += [f"{it}_adjudicated" for it in items] + ["adjudicator_notes"]
    cols = [c for c in context + derived + reviewer if c in df.columns]
    return df[cols]


def outcome_audit_scoresheet(widened: pd.DataFrame,
                             items: tuple[str, ...] = OUTCOME_AUDIT_ITEMS) -> pd.DataFrame:
    """One reviewer's blank sheet: the chronology, the four questions, and nothing else.

    Same shape as `review-packet/scoresheet_reviewer<k>.csv` — an opaque row id, the
    evidence, one column per item, then `notes`. Every `derived_` column is dropped, and
    so are `split` and `side_source`: `side_source == "recovered"` says the index side
    was inferred by rule rather than coded, which is precisely the thing the `index_side`
    item is asking the reviewer to check independently.
    """
    out = pd.DataFrame({c: widened[c] for c in OUTCOME_AUDIT_SCORESHEET_CONTEXT
                        if c in widened.columns})
    for it in items:
        out[it] = ""
    out["notes"] = ""
    leaked = [c for c in out.columns if c.startswith(DERIVED_PREFIX)] + \
             [c for c in ("empi_anon", "split", "side_source") if c in out.columns]
    if leaked:                                   # belt and braces; the construction cannot
        raise AssertionError(f"scoresheet would leak {leaked}")   # produce one today
    return out


def build_outcome_audit_packet(cfg, out_dir: Path, log: logging.Logger | None = None,
                               min_records: int | None = None, seed: int | None = None,
                               n_test_extension: int = OUTCOME_AUDIT_TEST_EXTENSION,
                               extension_seed: int = OUTCOME_AUDIT_EXTENSION_SEED,
                               n_reviewers: int | None = None,
                               write_cpt_rows: bool = True) -> dict:
    """Emit the two-reviewer outcome-audit packet: workbook, both blank scoresheets, key.

    The pre-specified 200 come through `build_outcome_audit` untouched, at the config
    seed, so a reviewer can rerun that call and get the sample deviation D22 records. The
    test extension is drawn on top with its own seed. Nothing here re-draws the 200.

    Writes into `out_dir`:
      adjudication_workbook.csv   the widened `_r1`/`_r2`/`_adjudicated` merge target
      scoresheet_reviewer1.csv    blank, blinded
      scoresheet_reviewer2.csv    blank, blinded
    and into the git-ignored cohort dir:
      outcome_audit_index_key.csv  record_index -> empi_anon
      outcome_audit_cpt_rows.csv   the long CPT rows behind every chronology string
    """
    qa = cfg["crop_qa"]
    min_records = int(qa["outcome_audit_min_records"]) if min_records is None else int(min_records)
    seed = int(cfg["reproducibility"]["random_seed"]) if seed is None else int(seed)
    n_reviewers = int(qa["n_reviewers"]) if n_reviewers is None else int(n_reviewers)

    # `out_dir` comes straight off the command line and every basename under it is fixed,
    # so the packet is checked BEFORE the sample is drawn rather than at the write: a run
    # aimed at derived-data/cohort, or at a directory where one of these names is a link
    # to a sealed artifact, must cost nothing and must not half-write the packet.
    out_dir = Path(out_dir)
    packet_paths = [assert_not_frozen_artifact(out_dir / "adjudication_workbook.csv",
                                               what="--build-outcome-packet")]
    packet_paths += [assert_not_frozen_artifact(out_dir / f"scoresheet_reviewer{k}.csv",
                                                what="--build-outcome-packet")
                     for k in range(1, n_reviewers + 1)]

    base, _, base_info = build_outcome_audit(cfg, min_records, seed, log)
    base = base.assign(sample_stratum=OUTCOME_AUDIT_STRATUM_BASE)

    ext_ids: list[str] = []
    if n_test_extension > 0:
        pool = outcome_audit_pool(cfg)
        ext = draw_outcome_audit_extension(pool, set(base["empi_anon"]), n_test_extension,
                                           extension_seed, split="test")
        if len(ext):
            ext["reviewer_event_confirmed_Y_N"] = ""
            ext["reviewer_event_date"] = ""
            ext["reviewer_event_side"] = ""
            ext["reviewer_agrees_with_primary_event_Y_N"] = ""
            ext["reviewer_notes"] = ""
            ext = ext.assign(sample_stratum=OUTCOME_AUDIT_STRATUM_EXT)
            ext_ids = ext["empi_anon"].tolist()
    else:
        ext = base.head(0)

    combined = pd.concat([base, ext[[c for c in base.columns if c in ext.columns]]],
                         ignore_index=True) if len(ext) else base
    # The chronology is re-attached over the WHOLE sample in one pass, so the extension's
    # strings are built by exactly the same code path as the pre-specified sample's.
    combined = combined.drop(columns=[c for c in ("cpt_chronology",
                                                  "n_knee_arthroplasty_cpt_rows")
                                      if c in combined.columns])
    combined, cpt_long = attach_cpt_chronology(cfg, combined)

    # Shuffled ONCE, here, so the record_index the reviewers see and the id key written
    # to derived-data/ cannot drift apart: `widen` is handed the already-shuffled frame.
    shuffled = combined.sample(frac=1.0, random_state=int(extension_seed)).reset_index(drop=True)
    widened = widen_outcome_audit_workbook(shuffled, n_reviewers=n_reviewers, shuffle_seed=None)
    key = pd.DataFrame({"record_index": widened["record_index"].tolist(),
                        "empi_anon": shuffled["empi_anon"].astype(str).tolist(),
                        "sample_stratum": shuffled["sample_stratum"].tolist(),
                        "split": shuffled["split"].tolist()})

    out_dir.mkdir(parents=True, exist_ok=True)
    wb_path, *sheet_paths = packet_paths        # every one checked above, before the draw
    widened.to_csv(wb_path, index=False)
    sheet = outcome_audit_scoresheet(widened)
    for pth in sheet_paths:
        sheet.to_csv(pth, index=False)

    coh = cfg.path(cfg["paths"]["cohort_dir"])
    coh.mkdir(parents=True, exist_ok=True)
    key.to_csv(assert_not_frozen_artifact(coh / OUTCOME_AUDIT_INDEX_KEY_CSV,
                                          what="--build-outcome-packet"), index=False)
    if write_cpt_rows:
        cpt_long.to_csv(assert_not_frozen_artifact(coh / OUTCOME_AUDIT_CPT_CSV,
                                                   what="--build-outcome-packet"), index=False)

    info = {
        "n_prespecified": int(len(base)),
        "n_test_extension": int(len(ext)),
        "n_total": int(len(widened)),
        "prespecified_seed": seed,
        "extension_seed": int(extension_seed),
        "n_reviewers": n_reviewers,
        "by_split": widened["split"].value_counts().to_dict(),
        "by_stratum": widened["sample_stratum"].value_counts().to_dict(),
        "n_events_derived": int(widened[f"{DERIVED_PREFIX}primary_event"].astype(bool).sum()),
        "n_cpt_rows_total": int(len(cpt_long)),
        "n_workbook_columns": int(widened.shape[1]),
        "n_scoresheet_columns": int(sheet.shape[1]),
        "workbook": str(wb_path),
        "scoresheets": [str(p) for p in sheet_paths],
        "index_key": str(coh / OUTCOME_AUDIT_INDEX_KEY_CSV),
        "cpt_rows": str(coh / OUTCOME_AUDIT_CPT_CSV) if write_cpt_rows else "",
        "prespecified_by_split": base_info.get("by_split", {}),
        "extension_ids_are_disjoint": bool(not (set(ext_ids) & set(base["empi_anon"]))),
    }
    if log is not None:
        log.info("outcome-audit packet: %d records (%d pre-specified + %d test extension), "
                 "%d test-split patients, %d workbook columns, %d blinded scoresheet columns",
                 info["n_total"], info["n_prespecified"], info["n_test_extension"],
                 info["by_split"].get("test", 0), info["n_workbook_columns"],
                 info["n_scoresheet_columns"])
        log.info("packet -> %s ; index key (git-ignored) -> %s", _rel(wb_path),
                 _rel(coh / OUTCOME_AUDIT_INDEX_KEY_CSV))
    return info


# -----------------------------------------------------------------------------
# Scoring the completed outcome audit (R3.0 + R3.1)
# -----------------------------------------------------------------------------
def _outcome_reference(wb: pd.DataFrame, item: str, n_reviewers: int = 2) -> pd.Series:
    """The adjudicated reference standard for one item, per row.

    The adjudicator's answer where one is recorded; otherwise the reviewers' answer where
    they agree; otherwise missing. That is the workflow the instructions describe:
    adjudication is a separate recorded step that touches only the disagreements, so
    demanding a filled `_adjudicated` cell on every row would throw away every record the
    two reviewers already settled between them. NOT_ASSESSABLE stays NOT_ASSESSABLE and
    leaves the denominator further down; it is never silently read as agreement.
    """
    norm = _outcome_normalizer(item)
    n = len(wb)
    adj = (wb[f"{item}_adjudicated"].map(norm) if f"{item}_adjudicated" in wb.columns
           else pd.Series([None] * n, index=wb.index, dtype=object))
    cols = [f"{item}_r{k}" for k in range(1, n_reviewers + 1) if f"{item}_r{k}" in wb.columns]
    revs = [wb[c].map(norm) for c in cols]
    out = []
    for i in range(n):
        a = adj.iloc[i]
        if a is not None and a != "UNPARSED":
            out.append(a)
            continue
        vals = [r.iloc[i] for r in revs]
        if vals and all(v is not None and v != "UNPARSED" for v in vals) and len(set(vals)) == 1:
            out.append(vals[0])
        else:
            out.append(None)
    return pd.Series(out, index=wb.index, dtype=object)


def _derived(wb: pd.DataFrame, name: str) -> pd.Series:
    """A derived-label column, under its prefixed name or its legacy bare one."""
    for c in (f"{DERIVED_PREFIX}{name}", name):
        if c in wb.columns:
            return wb[c]
    return pd.Series([None] * len(wb), index=wb.index, dtype=object)


def outcome_audit_cohort_counts(cfg) -> dict[str, tuple[int, int]]:
    """Algorithm-positive / algorithm-negative counts, for the PPV -> sensitivity rescale.

    Two anchors, both named in `DECISION_RULE.md` section 3: `locked_cohort` (533 / 3,176)
    and `test_split` (106 / 635). They are NOT symmetric in status. The consequence the
    rule declares in its section 1 is defined over the locked cohort — the lock reopens and
    the labels are rebuilt for all 3,709 patients — so `locked_cohort` is the anchor the
    gate binds on (`OUTCOME_AUDIT_GATE_ANCHOR`) and `test_split` is reported beside it
    because R3.1 asks about the test split specifically.

    This function used to be read as if both anchors gated, which would have tripped the
    rule if EITHER weighted rate exceeded 2%. That is stricter than the signed rule and was
    nowhere labelled as an addition to it. Reading `patient_splits.parquet` is not a sealed
    read, so there was never a protocol problem here, only an undeclared decision rule.
    """
    pool = outcome_audit_pool(cfg)[["empi_anon", "primary_event", "split"]]
    ev = pool["primary_event"].astype(bool)
    counts = {"locked_cohort": (int(ev.sum()), int((~ev).sum()))}
    is_test = pool["split"].astype(str) == "test"
    if bool(is_test.any()):
        counts["test_split"] = (int((ev & is_test).sum()), int(((~ev) & is_test).sum()))
    return counts


def outcome_label_window(cfg) -> tuple[int, int]:
    """The day-offset window a primary event must fall in: (landmark, horizon].

    (90, 1826] from config `timeline`, and it is NOT the day-1825 evaluation clamp.
    Those two numbers are easy to confuse and mean different things: 1826 is the last day
    on which a contralateral 27447 still counts as a five-year event (`src/outcomes.py`),
    while 1825 is where the horizon-specific metrics are evaluated because inverse
    probability of censoring weights are undefined at 1826 (deviation D8). The audit is
    checking the LABEL, so it uses the label's window.
    """
    tl = cfg.get("timeline", {}) if hasattr(cfg, "get") else {}
    landmark = int(tl.get("landmark_days", 90))
    horizon = int(round(float(tl.get("horizon_years", 5)) * float(tl.get("days_per_year", 365.25))))
    return (landmark, horizon)


def score_outcome_audit(cfg, workbook: Path, log: logging.Logger,
                        out_csv: Path | None = None,
                        cohort_counts: dict[str, tuple[int, int]] | None = None,
                        horizon_days: int | None = None,
                        landmark_days: int | None = None) -> int:
    """Read a FILLED outcome-audit workbook; report every statistic R3.0 and R3.1 need.

    Answers, in order:

      1. inter-reviewer raw agreement per item BEFORE adjudication, with a Wilson 95% CI;
      2. Cohen kappa per item with SE(kappa) and a normal-approximation interval;
      3. the derived label against the adjudicated reference: PPV in the algorithm-positive
         stratum and NPV in the negative one (the only directly estimable quantities under
         a 100/100 stratified draw), each with a Wilson CI, then sensitivity and
         specificity backed out with the cohort counts N+ and N-;
      4. among confirmed events, the median absolute event-date difference in days and the
         proportion whose five-year classification flips;
      5. index-side agreement with a Wilson CI, reported SEPARATELY for the test subset.
         That separate test-subset number is the whole of the answer to R3.1;
      6. the observed label error rate against the pre-specified 2% threshold, weighted
         back to the cohort PER SCOPE, with the consequence stated rather than left to be
         inferred, and with the one scope the pre-declared rule binds on named as such.

    THE GATE HAS FOUR OUTCOMES, and only ONE of them exits 0. It always writes exactly one
    `gate/outcome` row into the summary CSV, so the verdict is never inferred from the
    absence of a failure row, and the exit status is a function of that same row:

      passed                   the pre-specified-scope, locked-cohort-anchored weighted
                               error rate was computed and does not exceed the threshold
                               -> 0. THE ONLY 0.
      failed                   it was computed and exceeds it -> 2, and the pre-declared
                               rule reopens the cohort lock
      not_evaluated            it could NOT be computed — the cohort counts, the
                               pre-specified rows or the decided records were missing.
                               -> 3. This is the case that used to return 0 while logging
                               that the rate did not exceed the threshold, which is a
                               claim the run had made no measurement to support.
      awaiting_reviewer_input  nothing has been scored yet, so there is no audit to gate.
                               -> 4. This one used to return 0 as well, on the same
                               reasoning as `score_image_audit`, while its own gate row
                               read "THE GATE HAS NOT RUN ... and is NOT a pass". The
                               shipped packet is blank by construction, so that 0 was the
                               first status the operator would ever see from this scorer,
                               and against a published contract naming only 0, 2 and 3 it
                               reads as a pass. 4 is its own code: nothing is missing (3)
                               and no threshold was crossed (2), the audit simply has not
                               happened yet.

    A scope or anchor OTHER than the binding pair going over the threshold is logged
    loudly and recorded in the CSV, but does not change the exit status: the rule that
    decides the exit status is the one that was signed before the records were scored.
    """
    qa = cfg["crop_qa"]
    n_rev = int(qa["n_reviewers"])
    thresh = float(qa["critical_error_threshold"])
    items = list(OUTCOME_AUDIT_ITEMS)
    out_csv = (cfg.path(qa["outcome_audit_csv"]) if out_csv is None
               else assert_not_frozen_artifact(out_csv, what="--outcome-summary"))
    _lm, _hz = outcome_label_window(cfg)
    horizon_days = _hz if horizon_days is None else int(horizon_days)
    landmark_days = _lm if landmark_days is None else int(landmark_days)

    workbook = Path(workbook)
    if not workbook.exists():
        log.error("outcome-audit workbook not found: %s", workbook)
        return 2
    wb = pd.read_csv(workbook, dtype=str, keep_default_na=False)
    log.info("scoring %d outcome-audit rows from %s (%d reviewers, %d items, threshold %.1f%%, "
             "label window (day %d, day %d])", len(wb), workbook, n_rev, len(items),
             100.0 * thresh, landmark_days, horizon_days)

    rows: list[dict] = []

    def add(section, metric, item, scope, status, n=None, k=None, est=None,
            lo=None, hi=None, se=None, detail=""):
        def f(v):
            return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 6)
        rows.append({"section": section, "metric": metric, "item": item, "scope": scope,
                     "status": status, "n": "" if n is None else int(n),
                     "k": "" if k is None else int(k), "estimate": f(est),
                     "ci_low": f(lo), "ci_high": f(hi), "se": f(se), "detail": detail})

    # ---- 1 + 2. inter-reviewer agreement and kappa, BEFORE adjudication ----------
    total_scored = 0
    for item in items:
        cols = [f"{item}_r{k}" for k in range(1, n_rev + 1)]
        missing = [c for c in cols if c not in wb.columns]
        if missing:
            add("inter_reviewer", "raw_agreement", item, "all", f"missing columns {missing}")
            continue
        norm = _outcome_normalizer(item)
        scored = wb[cols].map(norm)
        n_unparsed = int((scored == "UNPARSED").sum().sum())
        not_assessable = (scored == SCORE_NA).any(axis=1)
        n_na = int(not_assessable.sum())
        complete = (scored.notna().all(axis=1) & (scored != "UNPARSED").all(axis=1)
                    & ~not_assessable)
        sub = scored[complete]
        total_scored += int(len(sub))
        if sub.empty:
            add("inter_reviewer", "raw_agreement", item, "all", "awaiting reviewer input",
                n=0, detail=f"n_not_assessable={n_na}; n_unparsed={n_unparsed}")
            continue
        a = sub[cols[0]].tolist()
        b = sub[cols[1]].tolist() if n_rev >= 2 else a
        n_agree = int(sum(1 for x, y in zip(a, b) if x == y))
        p, lo, hi = wilson_interval(n_agree, len(sub))
        add("inter_reviewer", "raw_agreement", item, "all", "scored", n=len(sub), k=n_agree,
            est=p, lo=lo, hi=hi,
            detail=f"n_not_assessable={n_na}; n_unparsed={n_unparsed}; Wilson 95% CI")
        if n_rev >= 2:
            kap = cohens_kappa(a, b)
            se = cohens_kappa_se(a, b)
            if np.isnan(kap):
                add("inter_reviewer", "cohens_kappa", item, "all",
                    "undefined (no variation)", n=len(sub),
                    detail="both reviewers used one category, so chance agreement is 1")
            else:
                # SE(kappa) carries a p_o(1 - p_o) factor, so perfect observed agreement
                # drives it to exactly zero and the interval collapses onto the point
                # estimate. That is a degeneracy of the formula, not evidence of
                # precision, and it must be said rather than printed as "1.000 to 1.000".
                degenerate = n_agree == len(sub)
                add("inter_reviewer", "cohens_kappa", item, "all",
                    "scored (SE degenerate at perfect agreement)" if degenerate else "scored",
                    n=len(sub), est=kap, lo=kap - WILSON_Z * se, hi=kap + WILSON_Z * se,
                    se=se, detail=("observed agreement is exactly 1, so SE(kappa) is 0 by "
                                   "construction; quote the raw-agreement Wilson interval "
                                   "for precision, not this one" if degenerate else
                                   "kappa +/- 1.96 SE, normal approximation"))

    # ---- the adjudicated reference standard --------------------------------------
    ref = {it: _outcome_reference(wb, it, n_rev) for it in items}
    stratum = (wb["sample_stratum"] if "sample_stratum" in wb.columns
               else pd.Series([OUTCOME_AUDIT_STRATUM_BASE] * len(wb), index=wb.index))
    split = (wb["split"].astype(str) if "split" in wb.columns
             else pd.Series([""] * len(wb), index=wb.index))
    derived_event = _derived(wb, "primary_event").map(
        lambda v: str(v).strip().upper() in {"TRUE", "1", "YES", "Y"})

    scopes = {"combined": pd.Series([True] * len(wb), index=wb.index)}
    for name in (OUTCOME_AUDIT_STRATUM_BASE, OUTCOME_AUDIT_STRATUM_EXT):
        sel = stratum.astype(str) == name
        if bool(sel.any()):
            scopes[name] = sel

    # ---- 3. PPV, NPV, and the sensitivity / specificity back-out ------------------
    conf = ref["event_confirmed"]
    decided = conf.map(lambda v: v in (SCORE_OK, SCORE_ERROR))
    est_pn: dict[str, tuple[float, float]] = {}
    for scope, sel in scopes.items():
        for metric, want_pos, hit in (("ppv", True, SCORE_OK), ("npv", False, SCORE_ERROR)):
            m = sel & decided & (derived_event if want_pos else ~derived_event)
            n = int(m.sum())
            if n == 0:
                add("label_accuracy", metric, "event_confirmed", scope,
                    "awaiting adjudicated reference", n=0)
                continue
            k = int((conf[m] == hit).sum())
            p, lo, hi = wilson_interval(k, n)
            add("label_accuracy", metric, "event_confirmed", scope, "scored", n=n, k=k,
                est=p, lo=lo, hi=hi, detail="Wilson 95% CI, directly estimable stratum")
            est_pn[f"{scope}|{metric}"] = (p, n, k)

    # Why the counts are missing has to survive to the gate: "the gate did not run" is only
    # actionable if it also says what was not there.
    counts_error: str | None = None
    if cohort_counts is None:
        try:
            cohort_counts = outcome_audit_cohort_counts(cfg)
        except Exception as exc:                     # the cohort parquets may not be present
            counts_error = f"{type(exc).__name__}: {exc}"
            log.error("cohort counts unavailable (%s). Sensitivity and specificity cannot be "
                      "backed out AND THE PRE-SPECIFIED 2%% GATE CANNOT BE EVALUATED: the "
                      "design-weighted rate is undefined without N+ and N-.", counts_error)
            cohort_counts = {}
    elif not cohort_counts:
        counts_error = "the caller passed an empty cohort_counts mapping"
    cohort_counts = cohort_counts or {}
    for scope in scopes:
        pv = est_pn.get(f"{scope}|ppv")
        nv = est_pn.get(f"{scope}|npv")
        if pv is None or nv is None:
            continue
        for anchor, (n_pos, n_neg) in cohort_counts.items():
            sens, spec = backout_sens_spec(pv[0], nv[0], n_pos, n_neg)
            det = f"back-out from PPV/NPV at N+={n_pos}, N-={n_neg}"
            add("label_accuracy", "sensitivity", "event_confirmed", f"{scope}|{anchor}",
                "derived", est=sens, detail=det)
            add("label_accuracy", "specificity", "event_confirmed", f"{scope}|{anchor}",
                "derived", est=spec, detail=det)

    # ---- 4. event-date difference and the five-year classification flip -----------
    idx_date = pd.to_datetime(wb["index_date"], errors="coerce") if "index_date" in wb.columns \
        else pd.Series([pd.NaT] * len(wb), index=wb.index)
    der_date = pd.to_datetime(_derived(wb, "event_date"), errors="coerce")
    ref_date = pd.to_datetime(ref["event_date"].where(
        ref["event_date"].map(lambda v: v not in (None, SCORE_NA, "UNPARSED"))), errors="coerce")
    confirmed = decided & (conf == SCORE_OK)
    both = confirmed & der_date.notna() & ref_date.notna()
    n_both = int(both.sum())
    n_no_derived_date = int((confirmed & der_date.isna()).sum())
    if n_both == 0:
        add("event_date", "median_abs_diff_days", "event_date", "confirmed_events",
            "awaiting adjudicated reference", n=0,
            detail=f"{n_no_derived_date} confirmed events have no derived date to compare")
    else:
        diff = (ref_date[both] - der_date[both]).dt.days.abs()
        add("event_date", "median_abs_diff_days", "event_date", "confirmed_events",
            "scored", n=n_both, est=float(diff.median()),
            detail=f"IQR {float(diff.quantile(0.25)):.1f} to {float(diff.quantile(0.75)):.1f}; "
                   f"max {int(diff.max())}; {n_no_derived_date} confirmed events had no "
                   f"derived date and are excluded")
        def _in_window(dates):
            d = (dates - idx_date[both]).dt.days
            return (d > landmark_days) & (d <= horizon_days)
        n_flip = int((_in_window(der_date[both]) != _in_window(ref_date[both])).sum())
        p, lo, hi = wilson_interval(n_flip, n_both)
        add("event_date", "five_year_window_flip", "event_date", "confirmed_events",
            "scored", n=n_both, k=n_flip, est=p, lo=lo, hi=hi,
            detail=f"five-year classification is day-offset in (day {landmark_days}, "
                   f"day {horizon_days}], so day {horizon_days + 1} is the first day "
                   f"outside it; this is the label window, not the day-1825 evaluation "
                   f"clamp (deviation D8)")

    # ---- 5. index side, reported separately for the test subset (R3.1) ------------
    der_side = _derived(wb, "index_side").map(_normalize_side)
    ref_side = ref["index_side"]
    side_ok = ref_side.map(lambda v: v in ("L", "R")) & der_side.map(lambda v: v in ("L", "R"))
    for scope, sel in (("all", pd.Series([True] * len(wb), index=wb.index)),
                       ("test", split == "test")):
        m = sel & side_ok
        n = int(m.sum())
        n_na_side = int((sel & ref_side.map(lambda v: v == SCORE_NA)).sum())
        if n == 0:
            add("index_side", "agreement", "index_side", scope,
                "awaiting adjudicated reference", n=0,
                detail=f"n_not_assessable={n_na_side}")
            continue
        k = int((ref_side[m] == der_side[m]).sum())
        p, lo, hi = wilson_interval(k, n)
        add("index_side", "agreement", "index_side", scope, "scored", n=n, k=k, est=p,
            lo=lo, hi=hi,
            detail=f"Wilson 95% CI; n_not_assessable={n_na_side}"
                   + ("; this is the R3.1 number" if scope == "test" else ""))

    # ---- 6. the pre-specified 2% rule --------------------------------------------
    # The naive in-sample discordance rate is NOT the cohort label error rate: events are
    # over-sampled about six-fold, so the sample rate overstates the cohort rate by
    # roughly that factor. The rule is evaluated on the design-weighted rate,
    #   [ (1-PPV)*N+ + (1-NPV)*N- ] / (N+ + N-),
    # and the naive rate is printed beside it so nobody quotes the wrong one.
    n_dec = int(decided.sum())
    n_disc = int((decided & (conf.map(lambda v: v == SCORE_OK) != derived_event)).sum())
    if n_dec:
        p, lo, hi = wilson_interval(n_disc, n_dec)
        add("label_error", "sample_rate", "event_confirmed", "combined", "scored",
            n=n_dec, k=n_disc, est=p, lo=lo, hi=hi,
            detail="NAIVE in-sample rate over a 100/100 stratified draw; NOT the cohort "
                   "rate and not the quantity the threshold is compared against")
    else:
        add("label_error", "sample_rate", "event_confirmed", "combined",
            "awaiting adjudicated reference", n=0)
    # Per scope as well, because a discordance concentrated entirely in the 60-record
    # extension is invisible in the pooled figure.
    for scope, sel in scopes.items():
        if scope == "combined":
            continue
        m = sel & decided
        s_dec = int(m.sum())
        if not s_dec:
            add("label_error", "sample_rate", "event_confirmed", scope,
                "awaiting adjudicated reference", n=0)
            continue
        s_disc = int((m & (conf.map(lambda v: v == SCORE_OK) != derived_event)).sum())
        p, lo, hi = wilson_interval(s_disc, s_dec)
        add("label_error", "sample_rate", "event_confirmed", scope, "scored",
            n=s_dec, k=s_disc, est=p, lo=lo, hi=hi,
            detail="NAIVE in-sample rate within this scope; NOT the cohort rate and not "
                   "the quantity the threshold is compared against")

    # ---- the design-weighted rate and the verdict, PER SCOPE ----------------------
    # Every scope x anchor combination is emitted, and exactly one of them is the rule
    # that was signed before scoring began (OUTCOME_AUDIT_GATE_SCOPE at
    # OUTCOME_AUDIT_GATE_ANCHOR). Emitting only `combined` would close deviation D22 on a
    # pool of a cohort-wide draw and a test-restricted extension, which is a simple random
    # sample of no population; emitting all of them without saying which one binds would
    # leave the decision to whoever reads the CSV, after the fact.
    exceeded: list[str] = []          # the BINDING pair, the only one that sets the status
    also_over: list[str] = []         # reported pairs over threshold, which do NOT
    for scope in scopes:
        pv, nv = est_pn.get(f"{scope}|ppv"), est_pn.get(f"{scope}|npv")
        if pv is None or nv is None:
            add("label_error", "cohort_weighted_rate", "event_confirmed", scope,
                "not estimable in this scope", n=0,
                detail="the design-weighted rate needs BOTH a PPV and an NPV, and this "
                       "scope has no decided records in one of the two algorithm strata")
            continue
        for anchor, (n_pos, n_neg) in cohort_counts.items():
            binding = (scope == OUTCOME_AUDIT_GATE_SCOPE
                       and anchor == OUTCOME_AUDIT_GATE_ANCHOR)
            tot = n_pos + n_neg
            rate = (((1.0 - pv[0]) * n_pos + (1.0 - nv[0]) * n_neg) / tot if tot
                    else float("nan"))
            _, ppv_lo, ppv_hi = wilson_interval(pv[2], pv[1])
            _, npv_lo, npv_hi = wilson_interval(nv[2], nv[1])
            env_hi = (((1.0 - ppv_lo) * n_pos + (1.0 - npv_lo) * n_neg) / tot if tot
                      else float("nan"))
            env_lo = (((1.0 - ppv_hi) * n_pos + (1.0 - npv_hi) * n_neg) / tot if tot
                      else float("nan"))
            # The rule says EXCEEDS, so a rate that lands exactly on the threshold does not
            # trip it. `rate` is a weighted combination rather than a plain x/n, so it misses
            # the threshold by an ulp when it should equal it: (1 - 0.96)*100/200 evaluates to
            # 0.020000000000000018. Comparing bare would reopen the cohort lock on a rounding
            # error, which is the single most expensive false alarm this module can raise.
            over = bool(np.isfinite(rate) and (rate - thresh) > 1e-12)
            role = ("PRE-SPECIFIED GATE: this is the scope and cohort anchor the "
                    "pre-declared decision rule binds on" if binding else
                    f"REPORTED, NOT THE GATE; the gate is scope "
                    f"{OUTCOME_AUDIT_GATE_SCOPE} at anchor {OUTCOME_AUDIT_GATE_ANCHOR}")
            add("label_error", "cohort_weighted_rate", "event_confirmed", f"{scope}|{anchor}",
                "scored", n=tot, est=rate, lo=env_lo, hi=env_hi,
                detail=f"[(1-PPV)*N+ + (1-NPV)*N-]/(N+ + N-) at N+={n_pos}, N-={n_neg}; the "
                       f"interval is the envelope of the PPV and NPV Wilson limits, not a "
                       f"nominal 95% CI. {role}")
            add("label_error", "exceeds_threshold", "event_confirmed", f"{scope}|{anchor}",
                "scored", est=1.0 if over else 0.0,
                detail=(("EXCEEDS the pre-specified threshold: protocol section 23 (i) and "
                         "the pre-declared decision rule reopen the cohort lock and rebuild "
                         "labels for every patient" if binding else
                         "EXCEEDS the pre-specified threshold, but this scope/anchor is not "
                         "the pre-declared gate: report it, do not act on it by rewriting "
                         "the rule after the fact") if over else
                        ("at or below the pre-specified threshold: the cohort lock is "
                         "retained" if binding else
                         "at or below the pre-specified threshold")) + f". {role}")
            if over:
                (exceeded if binding else also_over).append(
                    f"{scope}|{anchor} ({100.0 * rate:.2f}% > {100.0 * thresh:.2f}%)")

    # ---- the gate outcome, written as ONE row so it is never inferred from absence ----
    gate_pair = f"{OUTCOME_AUDIT_GATE_SCOPE}|{OUTCOME_AUDIT_GATE_ANCHOR}"
    missing: list[str] = []
    if OUTCOME_AUDIT_GATE_SCOPE not in scopes:
        seen = sorted({str(v) for v in stratum}) or ["<none>"]
        missing.append(f"the workbook carries no `{OUTCOME_AUDIT_GATE_SCOPE}` rows "
                       f"(sample_stratum values present: {', '.join(seen)})")
    elif (est_pn.get(f"{OUTCOME_AUDIT_GATE_SCOPE}|ppv") is None
          or est_pn.get(f"{OUTCOME_AUDIT_GATE_SCOPE}|npv") is None):
        missing.append(f"the `{OUTCOME_AUDIT_GATE_SCOPE}` scope has no decided records in "
                       f"one of the two algorithm strata, so PPV or NPV is not estimable "
                       f"and the design-weighted rate is undefined")
    if OUTCOME_AUDIT_GATE_ANCHOR not in cohort_counts:
        have = ", ".join(sorted(cohort_counts)) or "<none>"
        why = f" ({counts_error})" if counts_error else ""
        missing.append(f"no cohort counts N+/N- for anchor `{OUTCOME_AUDIT_GATE_ANCHOR}`"
                       f"{why}; anchors available: {have}")

    bind_rate = next((r["estimate"] for r in rows
                      if r["section"] == "label_error"
                      and r["metric"] == "cohort_weighted_rate"
                      and r["scope"] == gate_pair), None)
    if total_scored == 0:
        gate, rc = "awaiting_reviewer_input", OUTCOME_GATE_AWAITING_INPUT
        gate_detail = ("THE GATE HAS NOT RUN: no item has two completed reviewer columns, "
                       "so there is no adjudication to gate. This is the expected state of "
                       "a freshly built packet and is NOT a pass")
    elif missing:
        gate, rc = "not_evaluated", OUTCOME_GATE_NOT_EVALUATED
        gate_detail = ("THE GATE COULD NOT BE EVALUATED and this run makes NO claim about "
                       "the label error rate: " + "; ".join(missing))
    elif exceeded:
        gate, rc = "failed", OUTCOME_GATE_FAILED
        gate_detail = ("the pre-declared rule is TRIPPED at " + "; ".join(exceeded)
                       + ": reopen the cohort lock and rebuild the labels for every patient")
    else:
        gate, rc = "passed", OUTCOME_GATE_PASSED
        gate_detail = (f"the design-weighted label error rate at {gate_pair} does not "
                       f"exceed critical_error_threshold={100.0 * thresh:.2f}%: the cohort "
                       f"lock is retained")
    if also_over:
        gate_detail += (". NOTE, and report this: " + "; ".join(also_over)
                        + " exceeded the threshold but is not the pre-declared gate")
    add("gate", "outcome", "event_confirmed", gate_pair, gate,
        est=bind_rate if isinstance(bind_rate, float) else None, detail=gate_detail)

    summary = pd.DataFrame(rows)
    summary["gate_outcome"] = gate
    summary["n_workbook_rows"] = int(len(wb))
    summary["critical_error_threshold"] = thresh
    summary["n_reviewers"] = n_rev
    summary["label_landmark_days"] = int(landmark_days)
    summary["label_horizon_days"] = int(horizon_days)
    for anchor, (n_pos, n_neg) in cohort_counts.items():
        summary[f"cohort_n_pos_{anchor}"] = n_pos
        summary[f"cohort_n_neg_{anchor}"] = n_neg
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    log.info("outcome-audit aggregate -> %s", out_csv)
    for r in rows:
        log.info("  %-14s %-24s %-22s %-14s n=%s k=%s est=%s ci=%s..%s", r["section"],
                 r["metric"], r["scope"], r["status"], r["n"], r["k"], r["estimate"],
                 r["ci_low"], r["ci_high"])

    # A scope or anchor over the threshold that is NOT the pre-declared pair is shouted
    # about but does not move the exit status: the rule that decides the status is the one
    # that was signed before the records were scored.
    if also_over:
        log.warning("*** OVER THRESHOLD OUTSIDE THE PRE-DECLARED GATE *** %s. The gate is "
                    "scope %s at anchor %s; report this discrepancy in the manuscript "
                    "rather than resolving it by changing the rule after the fact.",
                    "; ".join(also_over), OUTCOME_AUDIT_GATE_SCOPE, OUTCOME_AUDIT_GATE_ANCHOR)

    if gate == "awaiting_reviewer_input":
        log.warning("AWAITING REVIEWER INPUT: no item has two completed reviewer columns yet, "
                    "so THE GATE HAS NOT RUN and this is not a pass. Fill the `_r1` and `_r2` "
                    "columns of %s (event_confirmed is Y, N or %s; event_side and index_side "
                    "are L, R or %s; event_date is a date) and re-run --score-outcome. "
                    "Exit status %d, which is NOT %d: %d is reserved for a gate that RAN "
                    "and measured a rate at or under the threshold.",
                    workbook, SCORE_NA, SCORE_NA, OUTCOME_GATE_AWAITING_INPUT,
                    OUTCOME_GATE_PASSED, OUTCOME_GATE_PASSED)
    elif gate == "not_evaluated":
        log.error("*** THE PRE-SPECIFIED %.2f%% GATE WAS NOT EVALUATED *** %s. This run "
                  "makes NO claim about the label error rate and MUST NOT be recorded as "
                  "clearing the threshold; deviation D22 stays open until the gate runs. "
                  "Exit status %d (not %d, which means the threshold was exceeded).",
                  100.0 * thresh, "; ".join(missing), OUTCOME_GATE_NOT_EVALUATED,
                  OUTCOME_GATE_FAILED)
    elif gate == "failed":
        log.error("*** LABEL ERROR RATE OVER THRESHOLD *** the design-weighted label error "
                  "rate exceeds critical_error_threshold=%.2f%% at the pre-declared gate: "
                  "%s. The pre-declared decision rule reopens the cohort lock and rebuilds "
                  "labels for every patient; no model may be selected, tuned or thresholded "
                  "on this adjudication.", 100.0 * thresh, "; ".join(exceeded))
    else:
        n_pos, n_neg = cohort_counts[OUTCOME_AUDIT_GATE_ANCHOR]
        log.info("GATE PASSED: the design-weighted label error rate at scope %s, anchor %s "
                 "(N+=%d, N-=%d) is %s and does not exceed critical_error_threshold=%.2f%%; "
                 "the cohort lock is retained.", OUTCOME_AUDIT_GATE_SCOPE,
                 OUTCOME_AUDIT_GATE_ANCHOR, n_pos, n_neg,
                 f"{100.0 * bind_rate:.4f}%" if isinstance(bind_rate, float) else "unknown",
                 100.0 * thresh)
    return rc


# =============================================================================
# Protocol section 7 — laterality audit
# =============================================================================
def build_laterality_audit(cfg, side: pd.DataFrame, splits: list[str], min_patients: int,
                           seed: int) -> pd.DataFrame:
    """>=min_patients patient sample for the protocol section 7 laterality audit,
    deliberately over-sampling side_source == "recovered" (inferred, not coded).

    The reviewer is given the CONTRALATERAL CROP, from which `index_side` is by
    construction unjudgeable — so the row also carries `qa_panel_png`, the full-film
    panel from the contact-sheet machinery, which is what actually makes the laterality
    question answerable.
    """
    coh = cfg.path(cfg["paths"]["cohort_dir"])
    fc = pd.read_parquet(coh / "final_cohort.parquet")[
        ["empi_anon", "index_side", "contra_side", "side_source", "n_concordant_signals",
         "view_set", "tier_name", "n_images"]]
    pats = side[side["split"].isin(splits)][["empi_anon", "split"]].drop_duplicates()
    pool = pats.merge(fc, on="empi_anon", how="left")

    rec = pool[pool["side_source"] == "recovered"]
    cod = pool[pool["side_source"] != "recovered"]
    # 2:1 recovered:coded — recovered laterality is the inferred half and is what the
    # audit exists to validate.
    n_rec = min(len(rec), max(1, int(round(min_patients * 2 / 3))))
    n_cod = min(len(cod), max(0, min_patients - n_rec))
    take = pd.concat([rec.sample(n=n_rec, random_state=seed) if n_rec else rec.head(0),
                      cod.sample(n=n_cod, random_state=seed) if n_cod else cod.head(0)])
    if len(take) < min_patients:                      # top up from whatever is left
        rest = pool[~pool["empi_anon"].isin(take["empi_anon"])]
        extra = min(len(rest), min_patients - len(take))
        if extra:
            take = pd.concat([take, rest.sample(n=extra, random_state=seed)])

    # Reference the frontal crop where one exists (the view a reviewer adjudicates on).
    pref = {"frontal": 0, "lateral": 1, "sunrise": 2}
    s = side.copy()
    s["_rank"] = s["view"].map(pref).fillna(9)
    first = s.sort_values(["empi_anon", "_rank", "key"]).groupby("empi_anon").first().reset_index()
    take = take.merge(first[["empi_anon", "view", "shard", "key", "crop_method",
                             "crop_confidence", "orientation"]], on="empi_anon", how="left")
    views_by_pat = (side.groupby("empi_anon")["view"].agg(lambda v: "+".join(sorted(set(v))))
                    .rename("views_in_shards").reset_index())
    take = take.merge(views_by_pat, on="empi_anon", how="left")

    take = take.rename(columns={"view": "crop_view", "key": "crop_key", "shard": "crop_shard"})
    take["crop_png"] = take["crop_key"].astype(str) + ".png"
    take["qa_panel_png"] = take["crop_key"].astype(str) + ".png"
    # Blank columns the clinical reviewer fills in.
    take["reviewer_index_side"] = ""
    take["reviewer_agrees_Y_N"] = ""
    take["reviewer_notes"] = ""
    cols = ["empi_anon", "split", "side_source", "n_concordant_signals", "index_side",
            "contra_side", "tier_name", "view_set", "views_in_shards", "n_images",
            "crop_view", "orientation", "crop_method", "crop_confidence",
            "crop_shard", "crop_key", "crop_png", "qa_panel_png",
            "reviewer_index_side", "reviewer_agrees_Y_N", "reviewer_notes"]
    return take[cols].sort_values(["side_source", "empi_anon"]).reset_index(drop=True)


# =============================================================================
# BD-6 — is this artifact actually a gate, or a smoke test?
# =============================================================================
def assess_gate_validity(cfg, side: pd.DataFrame, run_record: dict, sampled: pd.DataFrame,
                         n_crop_panels: int) -> list[str]:
    """Reasons this run must NOT be presented as a signable gate (empty list == it is one).

    A reviewer must not be able to sign a checklist built from synthetic fixtures or from
    a 30-image smoke run. Any reason here replaces the signature block with the
    SYNTHETIC banner.
    """
    qa = cfg["crop_qa"]
    reasons: list[str] = []
    n_images, n_pats = len(side), int(side["empi_anon"].nunique())
    min_images = int(qa["image_audit_min_images"])
    min_pats = int(qa["laterality_audit_min_patients"])
    if n_images < min_images:
        reasons.append(f"only {n_images} crops in the reviewed splits, below the configured "
                       f"image_audit_min_images = {min_images}")
    if n_pats < min_pats:
        reasons.append(f"only {n_pats} patients present, below the configured "
                       f"laterality_audit_min_patients = {min_pats}")
    for label in ("dicom_root", "out_dir"):
        p = str(run_record.get(label, "") or "")
        hit = next((m for m in SYNTHETIC_PATH_MARKERS if m in p.lower()), None)
        if hit:
            reasons.append(f"the preprocess run record's {label} points at a scratch/synthetic "
                           f"location (matched {hit!r}): {_rel(p)}")
    sched = int(run_record.get("n_images_scheduled", 0) or 0)
    nfail = int(run_record.get("n_failures", 0) or 0)
    if sched and nfail / sched > 0.5:
        reasons.append(f"the source run failed on {nfail}/{sched} scheduled images "
                       f"({100.0 * nfail / sched:.1f}%) — this is not a completed preprocessing run")
    if len(sampled) and n_crop_panels < len(sampled):
        reasons.append(f"{len(sampled) - n_crop_panels} of {len(sampled)} sampled crops could "
                       f"NOT be read from the shards")
    return reasons


# =============================================================================
# Checklist
# =============================================================================
def residual_marker_scan(images: list[np.ndarray], views: list[str], params) -> dict:
    """Measure burned-in markers that SURVIVED into the finished crops.

    This deliberately measures the artifact rather than trusting a producer-side counter:
    `src.preprocess_images.mask_burned_in_markers` reports what it removed, but the number
    the gate needs is what is still THERE. Non-negotiable #1 is "zero laterality markers",
    and protocol section 22 treats surviving text as a shortcut the model can exploit.

    A residual is a saturated, small, background-isolated blob — the same signature the
    masker uses, so anything it reports is something the masker declined to remove. Note
    that saturated BONE edges also match, so this is an upper bound: the reviewer, not the
    number, decides whether a given crop carries real text.
    """
    if not images:
        return {"n": 0, "pct": 0.0, "by_view": {}, "mean_blobs": 0.0}
    sat = int(getattr(params, "marker_sat_level", 250))
    lo = int(getattr(params, "marker_min_px", 20))
    hi = float(getattr(params, "marker_max_area_frac", 0.01))
    per_view: dict[str, list[int]] = {}
    counts: list[int] = []
    for img, vw in zip(images, views):
        hot = img >= sat
        n_blob = 0
        if hot.any():
            lab, n = ndi.label(hot)
            if n:
                sizes = ndi.sum(hot, lab, range(1, n + 1))
                biggest = int(np.argmax(sizes)) + 1
                area = float(img.size)
                for k in range(1, n + 1):
                    if k == biggest:
                        continue
                    if lo <= float(sizes[k - 1]) <= hi * area:
                        n_blob += 1
        counts.append(n_blob)
        per_view.setdefault(str(vw), []).append(n_blob)
    n_with = sum(1 for c in counts if c > 0)
    return {
        "n": n_with,
        "total": len(counts),
        "pct": 100.0 * n_with / len(counts),
        "mean_blobs": float(np.mean(counts)),
        "by_view": {k: 100.0 * sum(1 for c in v if c > 0) / len(v) for k, v in sorted(per_view.items())},
    }


def write_checklist(path: Path, *, criteria: list[str], sampled: pd.DataFrame, cells: list[str],
                    n_crop_panels: int, n_film_panels: int, side: pd.DataFrame,
                    splits: list[str], n_per_cell: int, fallback: dict, masked: dict,
                    lat_violations: dict, audit: pd.DataFrame, audit_min: int,
                    contact_sheet: Path, audit_patient_path: Path, audit_summary_path: Path,
                    shard_dir: Path, gate_reasons: list[str], degraded: bool, film_diag: dict,
                    image_audit_info: dict, image_audit_path: Path, image_audit_summary: Path,
                    outcome_info: dict, outcome_path: Path, outcome_cpt_path: Path,
                    outcome_summary: Path, panel_dir: Path | None, qa: dict,
                    residual: dict | None = None) -> None:
    L: list[str] = []
    A = L.append
    A("# Crop QA sign-off — contralateral-knee crops")
    A("")
    if gate_reasons:
        A(f"> {SYNTHETIC_BANNER}")
        A(">")
        A("> This file was generated from a run that is NOT a valid quality gate, so the "
          "sign-off block has been REMOVED. Do not treat anything below as reviewed evidence.")
        A(">")
        for r in gate_reasons:
            A(f"> - {r}")
        A("")
    if degraded:
        A(f"> {DEGRADED_BANNER}")
        A(">")
        A("> The contact sheet was rendered WITHOUT `--dicom-root`, so it shows finished crops "
          "only. Every pre-index film in this cohort shows TWO NATIVE knees; `standardize_to_left` "
          "then mirrors right knees and the border mask removes any burned-in L/R marker. A "
          "finished crop is therefore anatomically identical whether the CORRECT or the WRONG "
          "half was taken, and criterion 1 below (\"the outlined half ... is the CONTRALATERAL "
          "knee\") CANNOT BE ANSWERED from this sheet.")
        A(">")
        A("> Re-run as `python3 -m src.crop_qa --dicom-root <DICOM root>` to render the full "
          "film with the selected half outlined. Until then the half-select is UNVERIFIED.")
        if film_diag.get("errors"):
            A(f">\n> Diagnostics: attempted {film_diag.get('attempted', 0)}, "
              f"missing {film_diag.get('missing_file', 0)}, errors {film_diag.get('decode_error', 0)} "
              f"({'; '.join(film_diag['errors'])})")
        A("")

    A("**TRAINING IS BLOCKED UNTIL THIS FILE IS SIGNED.** Success non-negotiable #1 of the "
      "approved plan is contralateral crop fidelity. 4,075 of the 4,269 frontal films in this "
      "cohort are bilateral (BOTH knees on one image), so the correct knee is selected from "
      "metadata (`laterality == 'B'`, `contra_side`, `horizontal_flip`, and the radiological "
      "display convention). An inverted sign there would train the model on the knee that has "
      "ALREADY been replaced, and every downstream metric would be meaningless. No automated "
      "test can close that gap; a human must look at the images below.")
    A("")
    A("`horizontal_flip` is a MODEL-INFERRED MRKR annotation with an unquantified error rate "
      "and no DICOM tag to check it against. It drives the half-select on 287 images. That is "
      "the specific thing panel A of the contact sheet exists to let you verify.")
    A("")
    A("## 1. Reviewer criteria — tick every box")
    A("")
    A("How to read a contact-sheet row: the **left panel** is the full film, flip-corrected and "
      "NOT mirrored, with the half the pipeline KEPT outlined in green and the discarded half "
      "marked INDEX in red. The **right panel** is that crop before the left/right mirror. "
      "Judge criterion 1 on the LEFT panel; criteria 2 and 3 on the RIGHT panel.")
    A("")
    for c in criteria:
        A(f"- [ ] {c}")
    A("- [ ] the sample above is representative (all view x side cells populated)")
    A("")
    A("## 2. Evidence")
    A("")
    A(f"- Contact sheet: `{_rel(contact_sheet)}`")
    A(f"- Shards inspected: `{_rel(shard_dir)}`")
    A(f"- Splits sampled for the contact sheet: **{', '.join(splits)}** — the LOCKED test split "
      f"is NOT sampled here and stays sealed.")
    A(f"- Target per cell: **{n_per_cell}**; crop panels rendered: **{n_crop_panels}**, "
      f"full-film panels rendered: **{n_film_panels}**, across **{len(cells)}** "
      f"(view x contra_side) cells.")
    if not degraded:
        A(f"- Full films were re-read from the DICOMs for {film_diag.get('ok', 0)} of "
          f"{film_diag.get('attempted', 0)} sampled rows, so half-select is visually decidable.")
    A("")
    A("### Sample composition")
    A("")
    A("| view | contra_side | tiles | fallback crops | mean crop_confidence | mean masked_pct |")
    A("|---|---|---|---|---|---|")
    for cell in cells:
        sub = sampled[sampled["cell"] == cell]
        v, cs = cell.split("|")
        nfb = int((sub["crop_method"] == "fallback_center").sum())
        mp = (f"{100.0 * sub['masked_pct'].astype(float).mean():.1f}%"
              if "masked_pct" in sub.columns else "n/a")
        A(f"| {v} | {cs} | {len(sub)} | {nfb} | "
          f"{sub['crop_confidence'].astype(float).mean():.3f} | {mp} |")
    A("")
    A("### Whole-run crop statistics (all sampled splits, not just the tiles)")
    A("")
    A(f"- Crops written: **{len(side)}** across **{side['empi_anon'].nunique()}** patients.")
    A(f"- **Crop centre: `localizer_mode` = `{qa.get('_localizer_mode', 'center_default')}`.** "
      f"Fallback-localization rate among WRITTEN crops: {fallback['pct']:.2f}% "
      f"({fallback['n']}/{fallback['total']}); mean crop_confidence {fallback['mean_conf']:.3f}. "
      f"Under `center_default` the deterministic CENTRED box is the primary estimate and the "
      f"intensity-profile localizer may only move it when it clears "
      f"`localizer_refine_min_confidence`. On 800 real TRAIN films that localizer fell back on "
      f"26.0% of images (41.4% of single-knee views) and its *successes* were frequently worse "
      f"than the centre — it locks onto a bright shaft or collimator edge — so a centred crop is "
      f"a deliberate choice here, NOT a failure, and nothing is excluded for using one.")
    A("- Fallback rate by view: " + ", ".join(f"{k} {v:.1f}%" for k, v in fallback["by_view"].items()))
    A(f"- **Masked pixels (protocol section 13): mean {100.0 * masked['mean']:.2f}%, "
      f"p90 {100.0 * masked['p90']:.2f}%, max {100.0 * masked['max']:.2f}%** "
      f"(fixed border band {100.0 * masked['band']:.2f}% + out-of-bounds padding; cap "
      f"`max_masked_pct` = {100.0 * masked['cap']:.0f}%). "
      f"{masked['n_above_band']} crops carry padding beyond the border band.")
    if residual:
        A(f"- **Burned-in markers surviving into the finished crops: {residual['pct']:.1f}% of "
          f"the {residual['total']} sampled crops** (mean {residual['mean_blobs']:.2f} blob(s) each; "
          + "by view: " + ", ".join(f"{k} {v:.1f}%" for k, v in residual["by_view"].items()) + "). "
          "Measured on the FINISHED crops, so it is what SURVIVED, not what the masker believes "
          "it removed. This is an UPPER BOUND — saturated bone edges share the signature — so read "
          "it as a list of crops to LOOK AT. Criterion 3 above is the finding of record.")
    A(f"- **Protocol section 13 exclusions (never written to a shard): "
      f"excessive_masking {masked['n_excluded_masking']}, "
      f"localization_failed {masked['n_excluded_localization']}.**")
    A(f"- **Laterality-assertion violations: {lat_violations['n']}** "
      f"(images whose manifest `laterality` did not equal `contra_side` on a single-knee view, "
      f"or whose side could not be resolved). These were routed to the failure report and NOT "
      f"processed.")
    A(f"- All preprocessing failure reasons (counts): {lat_violations['detail']}")
    A(f"- Half-select applied to **{int((side['half_selected'] != 'none').sum())}** bilateral "
      f"frontals; **{int((side['half_selected'] == 'none').sum())}** single-knee films needed none.")
    A(f"- Orientation after standardization: {side['orientation'].value_counts().to_dict()} "
      "(every crop should read as a LEFT knee).")
    A("")
    A("## 3. Protocol section 23 (i) — image-level manual QA")
    A("")
    A(f"- Required: **{image_audit_info.get('min_images')}** index images, "
      f"**{qa['n_reviewers']}** independent reviewers with orthopedic or MSK imaging experience, "
      f"scored on **{', '.join(qa['score_items'])}**.")
    A(f"- Sampled: **{image_audit_info.get('n_sampled', 0)}** images "
      f"(stratified on split x view x contra_side x bilateral/unilateral) from a pool of "
      f"**{image_audit_info.get('pool_size', 0)}**.")
    A(f"- Splits: requested {image_audit_info.get('splits_requested')}, present "
      f"{image_audit_info.get('splits_available')}"
      + (f", MISSING {image_audit_info.get('splits_missing')} (those crops have not been "
         f"generated yet)" if image_audit_info.get("splits_missing") else "") + ".")
    A("- This audit spans **all** splits on purpose. It is LABEL/CROP quality assurance that "
      "precedes model registration: the workbook carries pixels and acquisition metadata and "
      "**no outcome column at all**, so it is NOT outcome-unblinding and does not touch the "
      "sealed-test guarantee.")
    A(f"- By view: {image_audit_info.get('by_view', {})}; by split: "
      f"{image_audit_info.get('by_split', {})}; by laterality kind: "
      f"{image_audit_info.get('by_laterality_kind', {})}.")
    A(f"- Blank adjudication workbook (contains empi_anon — git-ignored): "
      f"`{_rel(image_audit_path)}`")
    if panel_dir is not None:
        A(f"- Reviewer panels (full film + pre-mirror crop, one PNG per row): "
          f"`{_rel(panel_dir)}/`")
    else:
        A("- **No reviewer panels were exported** (no `--dicom-root`). The workbook's "
          "`laterality` item is NOT answerable from a crop alone — re-run with `--dicom-root`.")
    A("")
    A(f"**Scoring convention.** Every `<item>_r<k>` cell takes exactly one of `{SCORE_OK}` or "
      f"`{SCORE_ERROR}` (aliases PASS/FAIL, Y/N, 1/0 are accepted). Leave a cell blank if not "
      f"yet reviewed. Reviewers must not see each other's columns while scoring. Resolve "
      f"disagreements by consensus or a third reviewer and record the result in "
      f"`<item>_adjudicated`.")
    A("")
    A(f"Then run `python3 -m src.crop_qa --score {_rel(image_audit_path)}`. It reports raw "
      f"agreement and Cohen's kappa per item and writes the aggregate to "
      f"`{_rel(image_audit_summary)}`. If any item's critical-error rate exceeds "
      f"**{100.0 * float(qa['critical_error_threshold']):.0f}%** the review MUST be expanded "
      f"before training.")
    A("")
    A("## 4. Protocol section 23 (ii) — outcome-record audit")
    A("")
    A(f"- Required: **{outcome_info.get('min_required')}** outcome records reviewed via CPT "
      f"chronology and available post-event images. Sampled: "
      f"**{outcome_info.get('n_sampled', 0)}**.")
    A(f"- Composition: **{outcome_info.get('n_events_sampled', 0)} events** and "
      f"**{outcome_info.get('n_nonevents_sampled', 0)} non-events** drawn from "
      f"{outcome_info.get('cohort_pool', 0)} cohort patients carrying "
      f"{outcome_info.get('cohort_events', 0)} events. Events are deliberately over-sampled — "
      f"the endpoint being validated is the event, and a sample at the natural prevalence "
      f"would give the reviewer too few to check.")
    A(f"- side_source: {outcome_info.get('by_side_source', {})}; split: "
      f"{outcome_info.get('by_split', {})}.")
    A(f"- {outcome_info.get('n_with_cpt_rows', 0)} of the sampled records carry at least one "
      f"knee-arthroplasty CPT row ({outcome_info.get('n_cpt_rows_total', 0)} rows in total).")
    A(f"- Workbook (contains empi_anon — git-ignored): `{_rel(outcome_path)}`")
    A(f"- Full CPT chronology, long format: `{_rel(outcome_cpt_path)}`")
    A(f"- Aggregate-only summary in outputs: `{_rel(outcome_summary)}`")
    A("- Reviewer fills `reviewer_event_confirmed_Y_N`, `reviewer_event_date`, "
      "`reviewer_event_side`, `reviewer_agrees_with_primary_event_Y_N` and `reviewer_notes`.")
    A("- The sample spans all splits because it validates the LABEL-EXTRACTION algorithm, not "
      "the model. Adjudication results must not be used to select, tune or threshold any "
      "model; a discrepancy re-opens the cohort lock and the labels are rebuilt for every "
      "patient, which is the only legitimate response.")
    A("")
    A("## 5. Laterality QA audit (protocol section 7)")
    A("")
    A(f"- Patient sample: **{len(audit)}** (minimum required {audit_min}).")
    if len(audit) < audit_min:
        A(f"- **AUDIT NOT SATISFIED: only {len(audit)} patients are present in the processed "
          f"shards, below the required {audit_min}.** Re-run src.preprocess_images over the full "
          "train+val manifest and re-run this gate before the audit can be adjudicated.")
    A(f"- side_source composition: {audit['side_source'].value_counts().to_dict()}.")
    A("- The sample **deliberately over-samples `side_source == \"recovered\"`** patients "
      "(1,828 of 3,709 in the cohort). Those patients' index laterality was INFERRED from "
      "concordant signals rather than coded on the CPT modifier, so they carry all of the "
      "residual side-assignment risk; the coded patients are included only as a control.")
    A("- `index_side` **cannot be judged from a contralateral crop** — the crop is by "
      "construction the other knee. Each row therefore also carries `qa_panel_png`, the "
      "full-film panel, which is what makes the question answerable.")
    A(f"- Patient-level adjudication file (contains empi_anon — git-ignored): "
      f"`{_rel(audit_patient_path)}` (crops alongside it in `{_rel(audit_patient_path.parent)}/"
      f"{AUDIT_CROP_DIR}/`)")
    A(f"- Aggregate-only summary in outputs: `{_rel(audit_summary_path)}`")
    A("- Reviewer fills `reviewer_index_side`, `reviewer_agrees_Y_N` and `reviewer_notes` per row. "
      "The audit PASSES only if the reviewed index side matches the coded/recovered `index_side` "
      "for every row; any disagreement re-opens the cohort lock.")
    A("")
    A("## 6. Sign-off")
    A("")
    if gate_reasons:
        A(f"{SYNTHETIC_BANNER} — **the sign-off block is intentionally absent.** This run does "
          "not qualify as a gate for the reasons listed at the top of this file, so there is "
          "nothing here to sign. Re-run `src.preprocess_images` over the real DICOM tree and "
          "then `src.crop_qa --dicom-root <DICOM root>` to produce a signable checklist.")
        A("")
        A("`notebooks/train_colab.ipynb` must not be run.")
    elif degraded:
        A(f"{DEGRADED_BANNER} — **the sign-off block is intentionally absent.** Criterion 1 "
          "cannot be answered from a crop-only contact sheet, so a signature here would "
          "certify something no one could see. Re-run with `--dicom-root <DICOM root>`.")
        A("")
        A("`notebooks/train_colab.ipynb` must not be run.")
    else:
        A("Signing means: I inspected the contact sheet, the outlined half of each full film is "
          "the contralateral knee, no index-knee pixels or laterality markers survive in the "
          "crops, and the protocol section 23 audits above are adjudicated and passed.")
        A("")
        A("| field | value |")
        A("|---|---|")
        A("| Reviewer name | |")
        A("| Role | |")
        A("| Date (YYYY-MM-DD) | |")
        A("| Signature | |")
        A("| Result (PASS / FAIL) | |")
        A("| If FAIL, defect and required fix | |")
        A("")
        A("Until `Result` reads PASS, `notebooks/train_colab.ipynb` must not be run.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# =============================================================================
# Driver
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Crop QA gate: two-panel contact sheet + reviewer "
                                             "checklist + protocol section 23 audits.")
    ap.add_argument("--config", default="config/feasibility.yaml")
    ap.add_argument("--shard-dir", default=None,
                    help="directory holding the .tar shards (default: last src.preprocess_images run)")
    ap.add_argument("--dicom-root", default=None,
                    help="root of the DICOM tree. REQUIRED for a valid gate: without it the "
                         "contact sheet cannot show the full film, and half-select is not "
                         "visually verifiable.")
    ap.add_argument("--no-audit-crops", action="store_true",
                    help="skip exporting the audit-sample PNGs to derived-data/")
    ap.add_argument("--no-audit-panels", action="store_true",
                    help="skip exporting the per-row film+crop reviewer panels")
    ap.add_argument("--score", default=None,
                    help="score a COMPLETED protocol section 23 image-audit workbook and exit")
    ap.add_argument("--score-outcome", default=None, metavar="WORKBOOK",
                    help="score a COMPLETED protocol section 23 (ii) OUTCOME-record audit "
                         "workbook and exit. Reports inter-reviewer agreement and Cohen kappa "
                         "per item, PPV / NPV against the adjudicated reference with the "
                         "sensitivity and specificity backed out, the event-date difference, "
                         "index-side agreement separately for the test subset, and the "
                         "cohort-weighted label error rate against the 2%% threshold, per "
                         "scope and per cohort anchor. Exits 0 if the pre-declared gate "
                         "(scope %s at anchor %s) was computed and cleared, 2 if it was "
                         "exceeded, 3 if it could not be evaluated."
                         % (OUTCOME_AUDIT_GATE_SCOPE, OUTCOME_AUDIT_GATE_ANCHOR))
    ap.add_argument("--outcome-summary", default=None, metavar="CSV",
                    help="with --score-outcome, write the aggregate here instead of to "
                         "config crop_qa.outcome_audit_csv")
    ap.add_argument("--build-outcome-packet", default=None, metavar="DIR",
                    help="build the two-reviewer protocol section 23 (ii) packet into DIR "
                         "(adjudication workbook + one blinded scoresheet per reviewer) and "
                         "exit. Draws the pre-specified sample unchanged, then the additive "
                         "test extension. Does not touch the image audit or the contact sheet.")
    ap.add_argument("--outcome-test-extension", type=int, default=OUTCOME_AUDIT_TEST_EXTENSION,
                    metavar="N", help="records added to the pre-specified sample from the test "
                                      "split by --build-outcome-packet (0 disables the "
                                      f"extension; default {OUTCOME_AUDIT_TEST_EXTENSION})")
    ap.add_argument("--outcome-extension-seed", type=int, default=OUTCOME_AUDIT_EXTENSION_SEED,
                    metavar="SEED", help="seed for the additive test extension and for the row "
                                         "shuffle that blinds the scoresheets (default "
                                         f"{OUTCOME_AUDIT_EXTENSION_SEED})")
    ap.add_argument("--rebuild-image-audit", action="store_true",
                    help="rebuild ONLY the protocol section 23 (i) workbook and its missing "
                         "reviewer panels, then exit. Does not touch the contact sheet, the "
                         "checklist, or the other two audits.")
    ap.add_argument("--sidecar", action="append", default=None, metavar="LABELS_CSV",
                    help="preprocess sidecar to fold into the audit frame; repeatable. Its "
                         "parent directory is used as the shard dir. Defaults to the sidecar "
                         "named by preprocess_run.json (and preprocess_run_test.json if "
                         "present), because one run record cannot describe two runs.")
    ap.add_argument("--backup-workbook", default=None, metavar="FILENAME",
                    help="with --rebuild-image-audit, copy the existing workbook to this name "
                         "under the cohort dir before overwriting it")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    log = setup_logging(cfg.path(cfg["paths"]["run_log"]))
    qa = cfg["crop_qa"]

    # ---- scorer mode: reads a filled workbook, writes the aggregate, exits ----
    if args.score:
        return score_image_audit(cfg, Path(args.score).expanduser(), log)

    # ---- the same two modes for the section 23 (ii) outcome-record audit ----
    if args.score_outcome:
        out_csv = Path(args.outcome_summary).expanduser() if args.outcome_summary else None
        return score_outcome_audit(cfg, Path(args.score_outcome).expanduser(), log,
                                   out_csv=out_csv)
    if args.build_outcome_packet:
        build_outcome_audit_packet(cfg, Path(args.build_outcome_packet).expanduser(), log,
                                   n_test_extension=int(args.outcome_test_extension),
                                   extension_seed=int(args.outcome_extension_seed))
        return 0

    # ---- targeted rebuild of the protocol section 23 (i) sample ----
    if args.rebuild_image_audit:
        sidecars = [Path(s).expanduser() for s in (args.sidecar or [])]
        if not sidecars:
            coh = cfg.path(cfg["paths"]["cohort_dir"])
            for name in ("preprocess_run.json", "preprocess_run_test.json"):
                rec = coh / name
                if rec.exists():
                    try:
                        sidecars.append(Path(json.loads(rec.read_text())["sidecar_csv"]))
                    except Exception as exc:
                        log.warning("could not read %s (%s)", name, exc)
            sidecars = list(dict.fromkeys(sidecars))
        if not sidecars:
            log.error("no --sidecar given and no preprocess run record names one")
            return 2
        return rebuild_image_audit(cfg, sidecars, log,
                                   write_panels=not args.no_audit_panels,
                                   backup_name=args.backup_workbook)

    coh = cfg.path(cfg["paths"]["cohort_dir"])
    seed = int(cfg["reproducibility"]["random_seed"])
    views = list(cfg["preprocess"]["views_kept"])
    image_format = str(cfg["preprocess"]["shards"]["image_format"])
    splits = list(qa["splits_sampled"])
    assert "test" not in splits, "the crop-QA contact sheet must never sample the LOCKED test split"
    params = PreprocessParams.from_config(cfg)

    shard_dir, sidecar, how = resolve_shard_dir(cfg, args.shard_dir)
    if shard_dir is None or sidecar is None or not Path(sidecar).exists():
        log.error("No crops to review (%s).", how)
        log.error("Run src.preprocess_images first, e.g.: python3 -m src.preprocess_images "
                  "--dicom-root <DICOM root> --out-dir <shard dir>")
        return 2
    side_all = pd.read_csv(sidecar, dtype={"empi_anon": str, "sop_uid": str})
    if "masked_pct" not in side_all.columns:
        log.warning("sidecar %s predates the protocol-section-13 masked_pct column; re-run "
                    "src.preprocess_images to regenerate it", sidecar)
        side_all["masked_pct"] = np.nan
    side = side_all[side_all["split"].isin(splits)].reset_index(drop=True)
    if side.empty:
        log.error("sidecar %s has no rows for splits=%s — nothing to review", sidecar, splits)
        return 2
    log.info("loaded %d crops / %d patients from %s (%s)", len(side), side["empi_anon"].nunique(),
             sidecar, how)
    run_record = load_run_record(cfg)

    dicom_root = Path(args.dicom_root).expanduser() if args.dicom_root else None
    if dicom_root is not None and not dicom_root.is_dir():
        log.warning("--dicom-root %s does not exist; falling back to crop-only tiles", dicom_root)
        dicom_root = None
    if dicom_root is None:
        log.warning("*** NO --dicom-root: the contact sheet will show finished crops only. Both "
                    "knees are native on every pre-index film and standardize_to_left removes the "
                    "left/right cue, so HALF-SELECT IS NOT VISUALLY VERIFIABLE from this sheet. ***")

    # Opaque per-run patient index; the id->index key stays in git-ignored derived-data/.
    pats = sorted(side_all["empi_anon"].unique())
    index_of = {p: f"P{i + 1:04d}" for i, p in enumerate(pats)}
    pd.DataFrame({"empi_anon": pats, "qa_index": [index_of[p] for p in pats]}).to_csv(
        coh / INDEX_KEY_CSV, index=False)

    paths = load_path_table(cfg, log) if dicom_root is not None else None

    # ---- contact sheet -------------------------------------------------------------
    sampled = sample_cells(side, views, int(qa["n_per_cell"]), seed)
    crops = load_crops(Path(shard_dir), sampled, image_format)
    stages, film_diag = film_stages_for_rows(sampled, paths, dicom_root, params, log)
    degraded = len(stages) < len(sampled)
    contact_sheet = cfg.path(qa["contact_sheet"])

    # Assessed BEFORE rendering so the banner is burned into the image a reviewer opens,
    # in a single pass. Shard-readability is judged on the crops the tars actually yield,
    # since the shards are what training will read.
    n_loadable = int(sum(1 for k in sampled["key"] if k in crops))
    gate_reasons = assess_gate_validity(cfg, side, run_record, sampled, n_loadable)
    for r in gate_reasons:
        log.warning("NOT A GATE: %s", r)
    n_crop_panels, n_film_panels, cells = render_contact_sheet(
        sampled, crops, stages, index_of, views, int(qa["n_per_cell"]), contact_sheet,
        premirror=bool(qa["contact_sheet_premirror"]), degraded=degraded,
        gate_reasons=gate_reasons)
    log.info("contact sheet -> %s (%d crop panels, %d full-film panels, %d cells: %s)",
             contact_sheet, n_crop_panels, n_film_panels, len(cells), cells)

    # ---- whole-run statistics ------------------------------------------------------
    n_fb = int((side["crop_method"] == "fallback_center").sum())
    fallback = {
        "n": n_fb, "total": len(side), "pct": 100.0 * n_fb / max(1, len(side)),
        "mean_conf": float(side["crop_confidence"].astype(float).mean()),
        "by_view": {v: 100.0 * float((side[side["view"] == v]["crop_method"] == "fallback_center").mean())
                    for v in views if (side["view"] == v).any()},
    }
    mp = side["masked_pct"].astype(float)
    masked = {
        "mean": float(np.nanmean(mp)) if len(mp) else float("nan"),
        "p90": float(np.nanpercentile(mp, 90)) if len(mp) else float("nan"),
        "max": float(np.nanmax(mp)) if len(mp) else float("nan"),
        "band": float(run_record.get("border_band_fraction", float("nan"))),
        "cap": float(params.max_masked_pct),
        "n_above_band": int((mp > float(run_record.get("border_band_fraction", 0.0)) + 1e-9).sum()),
        "n_excluded_masking": int(run_record.get("n_excluded_excessive_masking", 0) or 0),
        "n_excluded_localization": int(run_record.get("n_excluded_localization_failed", 0) or 0),
    }

    # src.preprocess_images writes fail_report_csv as COUNTS BY REASON (aggregate-safe).
    fail_path = cfg.path(cfg["preprocess"]["fail_report_csv"])
    lat = {"n": 0, "detail": "no failure report found"}
    if fail_path.exists():
        fdf = pd.read_csv(fail_path)
        if len(fdf):
            hits = fdf[fdf["reason"].isin(LATERALITY_FAIL_REASONS)]
            n_lat = int(hits["n_images"].sum()) if "n_images" in hits.columns else int(len(hits))
            lat = {"n": n_lat,
                   "detail": str(fdf.groupby("reason")["n_images"].sum().to_dict())
                             if "n_images" in fdf.columns else str(fdf["reason"].value_counts().to_dict())}
        else:
            lat = {"n": 0, "detail": "failure report is empty (0 failures of any kind)"}

    # ---- protocol section 23 (i): image-level audit ---------------------------------
    _panelled = {p.stem for p in (coh / QA_PANEL_DIR).glob(f"*.{image_format}")} \
        if (coh / QA_PANEL_DIR).exists() else set()
    image_audit, image_audit_info = build_image_audit(
        cfg, side_all, list(qa["audit_splits"]), int(qa["image_audit_min_images"]),
        list(qa["score_items"]), int(qa["n_reviewers"]), seed, index_of,
        full_film_keys=_panelled)
    image_audit_path = coh / IMAGE_AUDIT_WORKBOOK
    image_audit.to_csv(image_audit_path, index=False)
    if len(image_audit) < int(qa["image_audit_min_images"]):
        log.warning("image audit sample is %d images, BELOW the required %d (pool has %d rows "
                    "for splits %s)", len(image_audit), int(qa["image_audit_min_images"]),
                    image_audit_info.get("pool_size", 0), image_audit_info.get("splits_available"))
    if image_audit_info.get("splits_missing"):
        log.warning("image audit could not cover audit_splits %s: those crops do not exist yet "
                    "(run src.preprocess_images for them; the test split additionally needs "
                    "--include-test)", image_audit_info["splits_missing"])
    log.info("image audit workbook -> %s (%d rows, %d reviewers x %d items)", image_audit_path,
             len(image_audit), int(qa["n_reviewers"]), len(list(qa["score_items"])))

    # ---- protocol section 23 (ii): outcome-record audit -----------------------------
    outcome_audit, outcome_cpt, outcome_info = build_outcome_audit(
        cfg, int(qa["outcome_audit_min_records"]), seed, log)
    outcome_path = coh / OUTCOME_AUDIT_WORKBOOK
    outcome_cpt_path = coh / OUTCOME_AUDIT_CPT_CSV
    outcome_audit.to_csv(outcome_path, index=False)
    outcome_cpt.to_csv(outcome_cpt_path, index=False)
    outcome_summary_path = cfg.path(qa["outcome_audit_csv"])
    outcome_summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": k, "value": str(v)} for k, v in outcome_info.items()]
                 + [{"metric": "note",
                     "value": f"patient-level workbook is git-ignored at {_rel(outcome_path)}"}]
                 ).to_csv(outcome_summary_path, index=False)
    if len(outcome_audit) < int(qa["outcome_audit_min_records"]):
        log.warning("outcome-record audit sample is %d, BELOW the required %d",
                    len(outcome_audit), int(qa["outcome_audit_min_records"]))

    # ---- protocol section 7: laterality audit ---------------------------------------
    audit = build_laterality_audit(cfg, side, splits, int(qa["laterality_audit_min_patients"]), seed)
    audit_patient_path = coh / AUDIT_PATIENT_CSV
    audit.to_csv(audit_patient_path, index=False)
    if len(audit) < int(qa["laterality_audit_min_patients"]):
        log.warning("laterality audit sample is %d patients, BELOW the required minimum %d "
                    "(only %d patients are present in the processed shards)",
                    len(audit), int(qa["laterality_audit_min_patients"]), side["empi_anon"].nunique())

    # outputs/ is NOT git-ignored: only aggregates go there, never a patient row.
    audit_summary_path = cfg.path(qa["laterality_audit_csv"])
    src_counts = audit["side_source"].value_counts().to_dict()
    summary = pd.DataFrame([
        {"metric": "n_patients_sampled", "value": len(audit)},
        {"metric": "min_patients_required", "value": int(qa["laterality_audit_min_patients"])},
        {"metric": "n_side_source_recovered", "value": int(src_counts.get("recovered", 0))},
        {"metric": "n_side_source_coded", "value": int(src_counts.get("coded", 0))},
        {"metric": "pct_recovered", "value": round(100.0 * src_counts.get("recovered", 0) / max(1, len(audit)), 2)},
        {"metric": "splits_sampled", "value": "+".join(splits)},
        {"metric": "n_with_frontal_crop", "value": int((audit["crop_view"] == "frontal").sum())},
        {"metric": "mean_n_concordant_signals", "value": round(float(audit["n_concordant_signals"].mean()), 3)},
        {"metric": "contra_side_L", "value": int((audit["contra_side"] == "L").sum())},
        {"metric": "contra_side_R", "value": int((audit["contra_side"] == "R").sum())},
        {"metric": "note", "value": f"patient-level adjudication file is git-ignored at {_rel(audit_patient_path)}"},
    ])
    audit_summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(audit_summary_path, index=False)

    # ---- reviewer assets under derived-data/ ----------------------------------------
    if not args.no_audit_crops:
        crop_dir = coh / AUDIT_CROP_DIR
        crop_dir.mkdir(parents=True, exist_ok=True)
        imgs = load_crops(Path(shard_dir), audit.rename(columns={"crop_shard": "shard",
                                                                "crop_key": "key"}), image_format)
        for k, im in imgs.items():
            Image.fromarray(im, mode="L").save(crop_dir / f"{k}.{image_format}")
        log.info("audit crops -> %s (%d images, git-ignored)", crop_dir, len(imgs))

    panel_dir: Path | None = None
    if not args.no_audit_panels and dicom_root is not None and paths is not None:
        # One film+crop panel per audit row: the laterality item is unanswerable without it.
        keys = pd.concat([
            image_audit[["key", "shard"]],
            audit.rename(columns={"crop_key": "key", "crop_shard": "shard"})[["key", "shard"]],
        ]).dropna(subset=["key"]).drop_duplicates("key")
        want = keys.merge(side_all[["key", "sop_uid"]], on="key", how="left")
        panel_stages, panel_diag = film_stages_for_rows(want, paths, dicom_root, params, log)
        panel_crops = load_crops(Path(shard_dir), want, image_format)
        panel_dir = coh / QA_PANEL_DIR
        panel_dir.mkdir(parents=True, exist_ok=True)
        meta = side_all.set_index("key")
        for k in want["key"]:
            m = meta.loc[k] if k in meta.index else None
            label = (f"{index_of.get(str(m['empi_anon']), '?')} {str(m['view'])[:4]} "
                     f"lat={m['laterality']} idx={m['index_side']} con={m['contra_side']} "
                     f"hf={m['horizontal_flip']}" if m is not None else str(k))
            save_qa_panel(panel_stages.get(k), panel_crops.get(k), panel_dir / f"{k}.png", label)
        log.info("reviewer panels -> %s (%d panels, %d with a full film; git-ignored)",
                 panel_dir, len(want), panel_diag["ok"])
        # The workbook is written before the panels exist, so tell it which rows ended up
        # with a decidable (full-film) panel — the `laterality` item depends on it.
        image_audit["panel_has_full_film"] = (image_audit["panel_has_full_film"].astype(bool)
                                              | image_audit["key"].isin(set(panel_stages)))
        image_audit.to_csv(image_audit_path, index=False)

    # ---- residual burned-in markers (protocol section 13 / non-negotiable #1) --------
    # Measured on the FINISHED crops, not from a producer-side counter: the gate needs to
    # know what SURVIVED, not what the masker believes it removed.
    _scan_imgs = [crops[k] for k in sampled["key"] if k in crops]
    _scan_views = [str(v) for k, v in zip(sampled["key"], sampled["view"]) if k in crops]
    residual = residual_marker_scan(_scan_imgs, _scan_views, params)
    qa = {**qa, "_localizer_mode": getattr(params, "localizer_mode", "center_default")}

    # ---- checklist ------------------------------------------------------------------
    checklist = cfg.path(qa["checklist_md"])
    write_checklist(
        checklist, criteria=list(qa["signoff_criteria"]), sampled=sampled, cells=cells,
        n_crop_panels=n_crop_panels, n_film_panels=n_film_panels, side=side, splits=splits,
        n_per_cell=int(qa["n_per_cell"]), fallback=fallback, masked=masked, lat_violations=lat,
        audit=audit, audit_min=int(qa["laterality_audit_min_patients"]),
        contact_sheet=contact_sheet, audit_patient_path=audit_patient_path,
        audit_summary_path=audit_summary_path, shard_dir=Path(shard_dir),
        gate_reasons=gate_reasons, degraded=degraded, film_diag=film_diag,
        image_audit_info=image_audit_info, image_audit_path=image_audit_path,
        image_audit_summary=cfg.path(qa["image_audit_csv"]), outcome_info=outcome_info,
        outcome_path=outcome_path, outcome_cpt_path=outcome_cpt_path,
        outcome_summary=outcome_summary_path, panel_dir=panel_dir, qa=qa,
        residual=residual)

    log.info("fallback-localization rate %.2f%% (%d/%d); mean crop_confidence %.3f",
             fallback["pct"], fallback["n"], fallback["total"], fallback["mean_conf"])
    log.info("masked_pct: mean %.4f p90 %.4f max %.4f (band %.4f, cap %.2f); excluded: "
             "excessive_masking=%d localization_failed=%d", masked["mean"], masked["p90"],
             masked["max"], masked["band"], masked["cap"], masked["n_excluded_masking"],
             masked["n_excluded_localization"])
    log.info("laterality-assertion violations: %d (%s)", lat["n"], lat["detail"])
    log.info("laterality audit sample: %d patients (%s) -> %s ; aggregate -> %s",
             len(audit), src_counts, audit_patient_path, audit_summary_path)
    log.info("outcome-record audit: %d records -> %s ; aggregate -> %s",
             len(outcome_audit), outcome_path, outcome_summary_path)
    log.info("checklist -> %s", checklist)
    if gate_reasons:
        log.error("%s — the checklist carries NO signature block. Reasons: %s",
                  SYNTHETIC_BANNER.replace("**", ""), "; ".join(gate_reasons))
        return 0
    if degraded:
        log.error("%s — the checklist carries NO signature block: half-select could not be shown. "
                  "Re-run with --dicom-root <DICOM root>.", DEGRADED_BANNER.replace("**", ""))
        return 0
    log.info("TRAINING IS BLOCKED until %s is signed with Result = PASS.", checklist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
