"""test_crop_qa.py — the QA gate's own logic, tested without shards or DICOMs.

The gate exists to stop a reviewer signing off on something they could not actually see.
Eight things must therefore never regress:
  1. `assess_gate_validity` refuses to present a synthetic / undersized run as a gate;
  2. `cohens_kappa` and the score parser implement protocol section 23 correctly,
     including the case where kappa is UNDEFINED (both reviewers used one category);
  3. `_rel` keeps machine paths out of the tracked checklist;
  4. NOT_ASSESSABLE is a verdict, not a blank: it leaves the agreement denominator and is
     counted separately, because the test-split rows have no full film to judge
     `laterality` on and pretending otherwise would fabricate a reviewed result;
  5. a critical-error rate over the 2% threshold makes `--score` EXIT NON-ZERO — a gate
     that logs failure and exits 0 is not a gate;
  6. re-drawing the sample over an enlarged frame keeps the rows whose reviewer panel is
     still decidable (`stratified_sample(prefer=...)`), and the opaque patient index is
     stable, so a re-draw cannot renumber a patient between two versions of a sample;
  7. `score_outcome_audit` NEVER reports a pass it did not measure. The outcome-record gate
     has three states and one of them is "could not be evaluated": when the cohort counts,
     the pre-specified rows or the decided records are missing it exits 3, names what was
     missing, and does not log the sentence that says the rate is under the threshold. It
     used to catch the missing-parquet exception, iterate its gate loop zero times and exit
     0 while logging exactly that sentence, so a 60% label error rate passed clean;
  8. the gate is evaluated on the PRE-SPECIFIED scope, not the `combined` pool. The 260
     records are a cohort-wide stratified 200 plus a test-restricted 60, so `combined` is a
     simple random sample of no population. Every scope gets a rate and a verdict, and
     exactly one scope/anchor pair is labelled as the rule that was signed. Diluting 5
     pre-specified errors with 30 clean extension records takes 2.5% down to 1.92%, which
     is the direction that matters: a `combined` gate passes an audit the pre-specified
     gate fails.

The protocol section-23(i) review these facilities were built for was DECLINED on
2026-08-12 (deviation D40), and the scoring application, the workbooks and the reviewer
panels were removed with it; the five tests that covered `src/qa_review_app.py` came out
here in the same change. Everything above is still tested because `src/crop_qa.py` stays
in the project: `src/interpretability.py` imports `residual_marker_scan` from it, and that
function produced the residual-marker rate the paper reports as its leakage evidence. Do
not rebuild the scoring app in order to "complete" a declined review; reversing that
decision is a new register entry, not a restoration.

Run:  python3 -m pytest tests/test_crop_qa.py -q
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import PROJECT_ROOT, load_config
from src.crop_qa import (
    OUTCOME_AUDIT_GATE_ANCHOR, OUTCOME_AUDIT_GATE_SCOPE, OUTCOME_AUDIT_ITEMS,
    OUTCOME_AUDIT_STRATUM_BASE, OUTCOME_AUDIT_STRATUM_EXT, OUTCOME_GATE_AWAITING_INPUT,
    OUTCOME_GATE_EXIT_CODES, OUTCOME_GATE_FAILED,
    OUTCOME_GATE_NOT_EVALUATED, OUTCOME_GATE_PASSED, OUTCOME_GATE_STATUS, SCORE_ERROR,
    SCORE_NA, SCORE_OK,
    _normalize_date, _normalize_score, _normalize_side, _rel, assess_gate_validity,
    backout_sens_spec, build_image_audit, cohens_kappa, cohens_kappa_se,
    draw_outcome_audit_extension, load_sidecars, outcome_audit_scoresheet, sample_cells,
    score_image_audit, score_outcome_audit, stable_index_map, stratified_sample,
    widen_outcome_audit_workbook, wilson_interval,
)

GATE_PAIR = f"{OUTCOME_AUDIT_GATE_SCOPE}|{OUTCOME_AUDIT_GATE_ANCHOR}"


def fake_sidecar(n_patients: int = 300, per_patient: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n_patients):
        for j in range(per_patient):
            rows.append({
                "empi_anon": f"9{i:07d}",
                "key": f"9{i:07d}_v{j}_abc{i:04d}{j}",
                "shard": "train-00000.tar",
                "split": "train" if i % 5 else "val",
                "view": ["frontal", "lateral", "sunrise"][j % 3],
                "contra_side": "L" if i % 2 else "R",
                "laterality": "B" if j == 0 else ("L" if i % 2 else "R"),
                "crop_method": "intensity_profile",
                "crop_confidence": 0.5,
                "masked_pct": 0.2275,
                "orientation": "left",
                "half_selected": "left" if j == 0 else "none",
            })
    return pd.DataFrame(rows)


# =============================================================================
# 1. The synthetic / not-a-gate guard (BD-6)
# =============================================================================
def test_a_real_looking_run_is_accepted_as_a_gate():
    cfg = load_config()
    side = fake_sidecar()
    run = {"dicom_root": "/Volumes/mrkr/DICOMs", "out_dir": "/Volumes/mrkr/shards",
           "n_images_scheduled": 600, "n_failures": 3}
    sampled = side.head(12).assign(cell="frontal|L")
    assert assess_gate_validity(cfg, side, run, sampled, n_crop_panels=12) == []


@pytest.mark.parametrize("field", ["dicom_root", "out_dir"])
def test_a_scratchpad_path_disqualifies_the_run(field):
    cfg = load_config()
    side = fake_sidecar()
    run = {"dicom_root": "/Volumes/mrkr/DICOMs", "out_dir": "/Volumes/mrkr/shards",
           "n_images_scheduled": 600, "n_failures": 3}
    run[field] = "/private/tmp/claude-501/xyz/scratchpad/dicom_root"
    reasons = assess_gate_validity(cfg, side, run, side.head(12).assign(cell="frontal|L"), 12)
    assert any(field in r and "scratch/synthetic" in r for r in reasons)


def test_an_undersized_or_mostly_failed_run_disqualifies_the_gate():
    cfg = load_config()
    small = fake_sidecar(n_patients=15)                     # 30 crops / 15 patients
    run = {"dicom_root": "/Volumes/mrkr/DICOMs", "out_dir": "/Volumes/mrkr/shards",
           "n_images_scheduled": 4872, "n_failures": 4843}
    reasons = assess_gate_validity(cfg, small, run, small.head(12).assign(cell="frontal|L"), 12)
    joined = " | ".join(reasons)
    assert "image_audit_min_images" in joined
    assert "laterality_audit_min_patients" in joined
    assert "not a completed preprocessing run" in joined


def test_unreadable_tiles_disqualify_the_gate():
    cfg = load_config()
    side = fake_sidecar()
    run = {"dicom_root": "/Volumes/mrkr/DICOMs", "out_dir": "/Volumes/mrkr/shards",
           "n_images_scheduled": 600, "n_failures": 0}
    sampled = side.head(12).assign(cell="frontal|L")
    reasons = assess_gate_validity(cfg, side, run, sampled, n_crop_panels=7)
    assert any("could NOT be read" in r for r in reasons)


# =============================================================================
# 2. Protocol section 23 scoring
# =============================================================================
def test_cohens_kappa_matches_the_hand_computed_value():
    """4 both-ERROR, 2 r1-only, 4 r2-only, 90 both-OK  ->  po .94, pe .8696, kappa .5399."""
    r1 = ["ERROR"] * 4 + ["ERROR"] * 2 + ["OK"] * 4 + ["OK"] * 90
    r2 = ["ERROR"] * 4 + ["OK"] * 2 + ["ERROR"] * 4 + ["OK"] * 90
    assert len(r1) == len(r2) == 100
    assert cohens_kappa(r1, r2) == pytest.approx((0.94 - 0.8696) / (1 - 0.8696), abs=1e-9)
    assert cohens_kappa(r1, r2) == pytest.approx(0.5398773006, abs=1e-9)


def test_cohens_kappa_is_undefined_when_neither_reviewer_varies():
    """The MOST LIKELY clean-audit result. Reporting 0.0 here would read as chance-level."""
    assert np.isnan(cohens_kappa(["OK"] * 50, ["OK"] * 50))
    assert cohens_kappa(["OK"] * 49 + ["ERROR"], ["OK"] * 49 + ["ERROR"]) == pytest.approx(1.0)
    assert np.isnan(cohens_kappa([], []))
    assert np.isnan(cohens_kappa(["OK"], ["OK", "OK"]))


def test_cohens_kappa_is_zero_for_chance_agreement():
    r1 = ["OK", "OK", "ERROR", "ERROR"]
    r2 = ["OK", "ERROR", "OK", "ERROR"]
    assert cohens_kappa(r1, r2) == pytest.approx(0.0)


def test_score_parser_accepts_the_documented_aliases_and_flags_the_rest():
    for v in ("OK", "ok", " Pass ", "Y", "yes", "1", "TRUE", "correct"):
        assert _normalize_score(v) == SCORE_OK
    for v in ("ERROR", "fail", "N", "no", "0", "False", "WRONG"):
        assert _normalize_score(v) == SCORE_ERROR
    for v in ("", "  ", None, float("nan"), "NA"):
        assert _normalize_score(v) is None
    assert _normalize_score("probably fine") == "UNPARSED"


def test_score_items_and_thresholds_come_from_config():
    qa = load_config()["crop_qa"]
    assert qa["score_items"] == ["laterality", "view", "native_knee", "crop_adequacy",
                                 "burned_in_text", "non_knee_content"]
    assert int(qa["n_reviewers"]) == 2
    assert float(qa["critical_error_threshold"]) == 0.02
    assert int(qa["image_audit_min_images"]) >= 400
    assert int(qa["outcome_audit_min_records"]) >= 200
    assert set(qa["audit_splits"]) == {"train", "val", "test"}
    # the contact sheet itself must never sample the sealed test split
    assert "test" not in qa["splits_sampled"]
    assert qa["show_full_film_in_contact_sheet"] is True
    assert qa["contact_sheet_premirror"] is True


# =============================================================================
# 3. Sampling
# =============================================================================
def test_stratified_sample_covers_every_stratum_and_hits_the_target():
    df = fake_sidecar(n_patients=400)
    take = stratified_sample(df, ["view", "contra_side"], 400, seed=7)
    assert len(take) == 400
    assert set(map(tuple, take[["view", "contra_side"]].drop_duplicates().to_numpy())) == \
        set(map(tuple, df[["view", "contra_side"]].drop_duplicates().to_numpy()))
    # deterministic given the seed
    assert take.index.tolist() == stratified_sample(df, ["view", "contra_side"], 400, 7).index.tolist()


def test_stratified_sample_cannot_exceed_the_pool():
    df = fake_sidecar(n_patients=5)
    assert len(stratified_sample(df, ["view"], 400, seed=7)) == len(df)
    assert stratified_sample(df.head(0), ["view"], 10, seed=7).empty


def test_sample_cells_is_capped_per_cell_and_deterministic():
    df = fake_sidecar(n_patients=300)
    out = sample_cells(df, ["frontal", "lateral", "sunrise"], 12, seed=7)
    assert (out.groupby("cell").size() <= 12).all()
    assert out["cell"].nunique() == 6
    assert out["key"].tolist() == sample_cells(df, ["frontal", "lateral", "sunrise"], 12, 7)["key"].tolist()


# =============================================================================
# 4. Data hygiene in the tracked checklist
# =============================================================================
def test_rel_is_project_relative_inside_and_redacted_outside():
    assert _rel(PROJECT_ROOT / "outputs" / "figures" / "x.png") == "outputs/figures/x.png"
    out = _rel("/private/tmp/claude-501/some-session/scratchpad/shards")
    assert out == ".../scratchpad/shards"
    assert "/private/tmp" not in out and "claude-501" not in out
    assert _rel("/Users/someone/Library/CloudStorage/GoogleDrive-x/My Drive/DICOMs") == \
        ".../My Drive/DICOMs"


# =============================================================================
# 5. NOT_ASSESSABLE — the verdict that is neither OK, ERROR, nor blank
# =============================================================================
def test_not_assessable_parses_and_bare_NA_still_means_not_reviewed():
    for v in ("NOT_ASSESSABLE", "not assessable", " N/A ", "unassessable", "CANNOT_ASSESS",
              "undecidable"):
        assert _normalize_score(v) == SCORE_NA
    # "NA" without a slash has always meant "no answer yet" and must keep meaning that,
    # or every historic workbook silently changes meaning.
    assert _normalize_score("NA") is None
    assert SCORE_NA not in (SCORE_OK, SCORE_ERROR)


def _scoring_config(tmp_path, workbook: pd.DataFrame):
    """A config whose cohort/summary paths point into tmp_path, plus the workbook on disk."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_dict = yaml.safe_load((PROJECT_ROOT / "config" / "feasibility.yaml").read_text())
    cfg_dict["paths"]["run_log"] = str(tmp_path / "run.log")
    cfg_dict["crop_qa"]["image_audit_csv"] = str(tmp_path / "image_audit_summary.csv")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False))
    wb = tmp_path / "workbook.csv"
    workbook.to_csv(wb, index=False)
    return load_config(path), wb


def _filled_workbook(n=100, **overrides) -> pd.DataFrame:
    items = ["laterality", "view", "native_knee", "crop_adequacy", "burned_in_text",
             "non_knee_content"]
    wb = pd.DataFrame({"key": [f"k{i}" for i in range(n)]})
    for it in items:
        wb[f"{it}_r1"] = SCORE_OK
        wb[f"{it}_r2"] = SCORE_OK
    for col, vals in overrides.items():
        wb[col] = vals
    return wb


def test_not_assessable_rows_leave_the_denominator_and_are_counted(tmp_path, caplog):
    """20 of 100 rows undecidable -> n_scored 80, n_not_assessable 20, rate over 80."""
    wb = _filled_workbook(100)
    wb.loc[wb.index[:20], "laterality_r1"] = SCORE_NA
    wb.loc[wb.index[:20], "laterality_r2"] = SCORE_NA
    wb.loc[wb.index[20:21], "laterality_r1"] = SCORE_ERROR      # 1 defect among the 80
    wb.loc[wb.index[20:21], "laterality_r2"] = SCORE_ERROR
    cfg, path = _scoring_config(tmp_path, wb)
    assert score_image_audit(cfg, path, __import__("logging").getLogger("t")) == 0
    out = pd.read_csv(cfg.path(cfg["crop_qa"]["image_audit_csv"]))
    row = out[out["item"] == "laterality"].iloc[0]
    assert int(row["n_scored"]) == 80
    assert int(row["n_not_assessable"]) == 20
    assert float(row["critical_error_rate"]) == pytest.approx(1 / 80)
    assert bool(row["exceeds_threshold"]) is False
    assert int(out[out["item"] == "view"].iloc[0]["n_not_assessable"]) == 0


def test_a_failing_two_percent_gate_exits_non_zero(tmp_path):
    """A gate that logs 'EXPAND THE REVIEW' and exits 0 is not a gate."""
    log = __import__("logging").getLogger("t")
    clean = _filled_workbook(100)
    clean.loc[clean.index[:2], "native_knee_r1"] = SCORE_ERROR
    clean.loc[clean.index[:2], "native_knee_r2"] = SCORE_ERROR   # exactly 2% — not OVER
    cfg, path = _scoring_config(tmp_path, clean)
    assert score_image_audit(cfg, path, log) == 0

    bad = _filled_workbook(100)
    bad.loc[bad.index[:3], "native_knee_r1"] = SCORE_ERROR       # 3% > 2%
    bad.loc[bad.index[:3], "native_knee_r2"] = SCORE_ERROR
    cfg2, path2 = _scoring_config(tmp_path / "bad", bad)
    assert score_image_audit(cfg2, path2, log) == 2


def test_an_unfilled_workbook_is_awaiting_input_not_a_failure(tmp_path):
    wb = _filled_workbook(50)
    for c in [c for c in wb.columns if c.endswith(("_r1", "_r2"))]:
        wb[c] = ""
    cfg, path = _scoring_config(tmp_path, wb)
    assert score_image_audit(cfg, path, __import__("logging").getLogger("t")) == 0
    out = pd.read_csv(cfg.path(cfg["crop_qa"]["image_audit_csv"]))
    # `.all()` is True over an EMPTY frame, so the row count is pinned first: one row per
    # config score_item. Without it this assertion would survive the summary going blank.
    assert len(out) == len(cfg["crop_qa"]["score_items"]) == 6
    assert (out["status"] == "awaiting reviewer input").all()


# =============================================================================
# 6. Re-drawing the sample over an enlarged frame
# =============================================================================
def test_prefer_fills_slots_first_without_changing_strata_or_quotas():
    df = fake_sidecar(n_patients=400)
    plain = stratified_sample(df, ["view", "contra_side"], 200, seed=7)
    keep = set(df["key"].sample(n=150, random_state=1))
    pref = stratified_sample(df, ["view", "contra_side"], 200, seed=7,
                             prefer=df["key"].isin(keep))
    assert len(pref) == len(plain) == 200
    # same design: same strata, same per-stratum counts
    g = ["view", "contra_side"]
    assert pref.groupby(g).size().to_dict() == plain.groupby(g).size().to_dict()
    # and it actually preferred them
    assert pref["key"].isin(keep).sum() > plain["key"].isin(keep).sum()
    assert pref["key"].tolist() == stratified_sample(
        df, g, 200, 7, prefer=df["key"].isin(keep))["key"].tolist()


def test_prefer_cannot_take_more_than_a_stratum_holds():
    df = fake_sidecar(n_patients=20)
    everything = stratified_sample(df, ["view"], 999, seed=7, prefer=df["key"].isin(set()))
    assert len(everything) == len(df)


def test_the_audit_sample_flags_which_rows_have_a_decidable_panel():
    cfg = load_config()
    side = fake_sidecar(n_patients=300)
    side["split"] = np.where(side.index < 400, "train", np.where(side.index < 700, "val", "test"))
    side["index_side"] = "L"
    side["horizontal_flip"] = 0
    with_film = set(side[side["split"] != "test"]["key"])
    take, info = build_image_audit(cfg, side, ["train", "val", "test"], 200,
                                   list(cfg["crop_qa"]["score_items"]), 2, 7, {},
                                   full_film_keys=with_film)
    assert set(take["split"]) == {"train", "val", "test"}
    assert take["panel_has_full_film"].sum() == take["key"].isin(with_film).sum()
    assert info["n_with_full_film_panel"] + info["n_crop_only_panel"] == len(take)
    # every test row is crop-only, so `laterality` is undecidable on exactly those
    assert not take.loc[take["split"] == "test", "panel_has_full_film"].any()


def test_the_opaque_patient_index_is_never_renumbered(tmp_path):
    """It is burned into the panel PNGs; renumbering silently relabels the evidence."""
    key = tmp_path / "key.csv"
    pd.DataFrame({"empi_anon": ["b", "a"], "qa_index": ["P0002", "P0001"]}).to_csv(key, index=False)
    out = stable_index_map(key, ["a", "b", "c", "d"])
    assert out["a"] == "P0001" and out["b"] == "P0002"
    assert out["c"] == "P0003" and out["d"] == "P0004"
    assert stable_index_map(tmp_path / "missing.csv", ["z", "y"]) == {"y": "P0001", "z": "P0002"}


def test_sidecars_from_separate_preprocess_runs_are_unioned(tmp_path):
    """preprocess_run.json records only the LAST run; the audit frame is every run."""
    a, b = fake_sidecar(n_patients=10), fake_sidecar(n_patients=10)
    b["split"] = "test"
    b["key"] = b["key"] + "_t"
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    a.to_csv(tmp_path / "a" / "labels.csv", index=False)
    b.to_csv(tmp_path / "b" / "labels.csv", index=False)
    out = load_sidecars([tmp_path / "a" / "labels.csv", tmp_path / "b" / "labels.csv"])
    assert len(out) == len(a) + len(b)
    assert set(out["split"]) == {"train", "val", "test"}
    assert out["_shard_dir"].nunique() == 2
    # a key present in both runs is kept once
    dup = load_sidecars([tmp_path / "a" / "labels.csv", tmp_path / "a" / "labels.csv"])
    assert len(dup) == len(a)


# =============================================================================
# 7. Protocol section 23 (ii) — the OUTCOME-RECORD audit (R3.0 + R3.1)
# =============================================================================
def _outcome_workbook(n_pos: int = 100, n_neg: int = 100,
                      stratum: str = OUTCOME_AUDIT_STRATUM_BASE,
                      prefix: str = "A") -> pd.DataFrame:
    """A FILLED two-reviewer outcome workbook where both reviewers reproduce the label.

    Perfect by construction so each test perturbs exactly the one thing it is about.
    Index 2016-01-04 and event 2018-03-06 are 792 days apart, well inside the horizon.
    """
    rows = []
    for i in range(n_pos + n_neg):
        ev = i < n_pos
        rows.append({
            "record_index": f"{prefix}{i + 1:04d}",
            "sample_stratum": stratum,
            "split": "test" if i % 5 == 0 else "train",
            "index_date": "2016-01-04",
            "n_knee_arthroplasty_cpt_rows": 2,
            "cpt_chronology": "2016-01-04 d0 27447 [(none)]",
            "derived_index_side": "L" if i % 2 else "R",
            "derived_contra_side": "R" if i % 2 else "L",
            "derived_primary_event": "True" if ev else "False",
            "derived_event_date": "2018-03-06" if ev else "",
            "event_confirmed_r1": "Y" if ev else "N",
            "event_confirmed_r2": "Y" if ev else "N",
            "event_date_r1": "2018-03-06" if ev else "",
            "event_date_r2": "2018-03-06" if ev else "",
            "event_side_r1": ("R" if i % 2 else "L") if ev else "",
            "event_side_r2": ("R" if i % 2 else "L") if ev else "",
            "index_side_r1": "L" if i % 2 else "R",
            "index_side_r2": "L" if i % 2 else "R",
            "notes_r1": "", "notes_r2": "",
            "event_confirmed_adjudicated": "", "event_date_adjudicated": "",
            "event_side_adjudicated": "", "index_side_adjudicated": "",
            "adjudicator_notes": "",
        })
    return pd.DataFrame(rows)


def _mixed_outcome_workbook(n_pos: int = 100, n_neg: int = 100,
                            ext_pos: int = 30, ext_neg: int = 30) -> pd.DataFrame:
    """The REAL packet's shape: a cohort-wide pre-specified draw plus the additive
    test-restricted extension.

    This is what makes `combined` a mixture rather than a sample: the 200 are drawn from
    the whole locked cohort and the 60 only from the test split, so pooling them gives a
    simple random sample of no population. Every gate test that cares about the scope
    split builds its fixture here.
    """
    base = _outcome_workbook(n_pos, n_neg)
    ext = _outcome_workbook(ext_pos, ext_neg, stratum=OUTCOME_AUDIT_STRATUM_EXT, prefix="B")
    ext["split"] = "test"                       # the extension is test-restricted by design
    return pd.concat([base, ext], ignore_index=True)


def _outcome_config(tmp_path, workbook: pd.DataFrame):
    """A config whose summary path points into tmp_path, plus the workbook on disk."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_dict = yaml.safe_load((PROJECT_ROOT / "config" / "feasibility.yaml").read_text())
    cfg_dict["paths"]["run_log"] = str(tmp_path / "run.log")
    cfg_dict["crop_qa"]["outcome_audit_csv"] = str(tmp_path / "outcome_audit_summary.csv")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False))
    wb = tmp_path / "outcome_workbook.csv"
    workbook.to_csv(wb, index=False)
    return load_config(path), wb


def _run_outcome(tmp_path, wb, counts=None):
    """Score a workbook and hand back (exit code, summary frame).

    The default anchor is the one the pre-declared rule binds on, spelled the way
    `outcome_audit_cohort_counts` spells it, so these tests exercise the real key rather
    than a name that only exists in the tests. N+ == N- == 100 makes the cohort weighting
    the identity, which keeps the arithmetic visible.
    """
    counts = {OUTCOME_AUDIT_GATE_ANCHOR: (100, 100)} if counts is None else counts
    cfg, path = _outcome_config(tmp_path, wb)
    rc = score_outcome_audit(cfg, path, __import__("logging").getLogger("t"),
                             cohort_counts=counts)
    out = pd.read_csv(cfg.path(cfg["crop_qa"]["outcome_audit_csv"]))
    return rc, out


def _gate(out):
    """The single `gate/outcome` row: the verdict, never inferred from an absent row."""
    hit = out[(out["section"] == "gate") & (out["metric"] == "outcome")]
    assert len(hit) == 1, f"expected exactly one gate/outcome row, got {len(hit)}"
    assert out["gate_outcome"].nunique() == 1
    assert hit.iloc[0]["status"] == out["gate_outcome"].iloc[0]
    assert hit.iloc[0]["status"] in OUTCOME_GATE_STATUS
    return hit.iloc[0]


def _pick(out, section, metric, scope, item="event_confirmed"):
    hit = out[(out["section"] == section) & (out["metric"] == metric)
              & (out["scope"] == scope) & (out["item"] == item)]
    assert len(hit) == 1, f"expected one {section}/{metric}/{scope}/{item}, got {len(hit)}"
    return hit.iloc[0]


# ---- the interval, against values computed by hand -------------------------------
def test_wilson_interval_matches_the_hand_computed_values():
    # 41 of 41 (the pre-specified test subset) and 101 of 101 (with the extension) are
    # the two numbers the sample-size decision was made on, so they are pinned here.
    p, lo, hi = wilson_interval(41, 41)
    assert p == 1.0
    assert lo == pytest.approx(0.9143295511310926, abs=1e-12)
    assert hi == pytest.approx(1.0, abs=1e-12)

    p, lo, hi = wilson_interval(101, 101)
    assert lo == pytest.approx(0.9633580563440465, abs=1e-12)

    # a non-degenerate case, centre and half-width worked through separately
    n, x, z = 100, 95, 1.96
    centre = (0.95 + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * ((0.95 * 0.05 / n + z ** 2 / (4 * n ** 2)) ** 0.5) / (1 + z ** 2 / n)
    p, lo, hi = wilson_interval(x, n)
    assert p == 0.95
    assert lo == pytest.approx(centre - half, abs=1e-12)
    assert hi == pytest.approx(centre + half, abs=1e-12)
    assert (lo, hi) == pytest.approx((0.8882480347279118, 0.9784566385436864), abs=1e-12)


def test_wilson_does_not_collapse_where_wald_would():
    """A clean audit is x == n, exactly where Wald claims 100% to 100%."""
    assert wilson_interval(41, 41)[1] < wilson_interval(101, 101)[1] < 1.0
    assert wilson_interval(0, 40)[2] > 0.0        # and it does not collapse at zero either
    # an empty denominator has no proportion, and NaN says so rather than 0/0 raising.
    # `all()` over an empty tuple is True, so the width is pinned before it is used.
    for degenerate in (wilson_interval(0, 0), wilson_interval(3, -1)):
        assert len(degenerate) == 3
        assert all(np.isnan(v) for v in degenerate)


# ---- kappa and its standard error -------------------------------------------------
def test_cohens_kappa_se_matches_a_hand_computed_2x2():
    """80 both-OK, 5 + 5 split, 10 both-ERROR: p_o 0.90, p_e 0.745."""
    a = [SCORE_OK] * 85 + [SCORE_ERROR] * 15
    b = [SCORE_OK] * 80 + [SCORE_ERROR] * 5 + [SCORE_OK] * 5 + [SCORE_ERROR] * 10
    assert len(a) == len(b) == 100
    po, pe = 0.90, (85 * 85 + 15 * 15) / 100 ** 2
    assert pe == pytest.approx(0.745)
    assert cohens_kappa(a, b) == pytest.approx((po - pe) / (1 - pe))
    assert cohens_kappa(a, b) == pytest.approx(0.6078431372549019, abs=1e-12)
    se = (po * (1 - po) / (100 * (1 - pe) ** 2)) ** 0.5
    assert cohens_kappa_se(a, b) == pytest.approx(se, abs=1e-12)
    assert cohens_kappa_se(a, b) == pytest.approx(0.11764705882352941, abs=1e-12)


def test_kappa_se_is_undefined_exactly_where_kappa_is():
    one_category = [SCORE_OK] * 50
    assert np.isnan(cohens_kappa(one_category, one_category))
    assert np.isnan(cohens_kappa_se(one_category, one_category))
    assert np.isnan(cohens_kappa_se([], []))
    # perfect agreement WITH variation is defined, and the SE is zero by construction:
    # the p_o(1 - p_o) factor vanishes. The scorer has to say so, not print a 1.000 to
    # 1.000 interval as if it were precision.
    varied = [SCORE_OK] * 30 + [SCORE_ERROR] * 20
    assert cohens_kappa(varied, varied) == pytest.approx(1.0)
    assert cohens_kappa_se(varied, varied) == pytest.approx(0.0)


# ---- the PPV / NPV back-out -------------------------------------------------------
def test_the_backout_recovers_a_known_sensitivity_and_specificity():
    """Synthetic cohort with truth fixed: 600 true events, 3100 non-events,
    sensitivity 0.95, specificity 0.99. Derive the algorithm's strata, then check the
    back-out returns the sensitivity and specificity it started from."""
    tp, fn, fp, tn = 570, 30, 31, 3069
    assert tp / (tp + fn) == pytest.approx(0.95)
    assert tn / (tn + fp) == pytest.approx(0.99)
    n_pos, n_neg = tp + fp, fn + tn                     # 601 algorithm-positive, 3099 negative
    ppv, npv = tp / n_pos, tn / n_neg
    sens, spec = backout_sens_spec(ppv, npv, n_pos, n_neg)
    assert sens == pytest.approx(0.95, abs=1e-12)
    assert spec == pytest.approx(0.99, abs=1e-12)
    # and the naive in-sample rate under a 100/100 draw is NOT this; that is the point
    assert backout_sens_spec(ppv, npv, n_pos, n_pos)[0] != pytest.approx(0.95)
    undefined = backout_sens_spec(float("nan"), 0.9, 10, 10)
    assert len(undefined) == 2                      # `all()` over () would be True
    assert all(np.isnan(v) for v in undefined)


# ---- the parsers ------------------------------------------------------------------
def test_the_side_and_date_parsers_keep_blank_distinct_from_not_assessable():
    for v in ("L", "left", " lt ", "LEFT"):
        assert _normalize_side(v) == "L"
    for v in ("R", "right", "RT"):
        assert _normalize_side(v) == "R"
    assert _normalize_side("NOT_ASSESSABLE") == SCORE_NA
    assert _normalize_side("") is None and _normalize_side("NA") is None
    assert _normalize_side("both") == "UNPARSED"

    assert _normalize_date("2018-03-06") == "2018-03-06"
    assert _normalize_date("3/6/2018") == "2018-03-06"
    assert _normalize_date("") is None and _normalize_date("NA") is None
    assert _normalize_date("undecidable") == SCORE_NA
    assert _normalize_date("sometime in 2018") == "UNPARSED"


# ---- the sample: additive, test-only, and blinded ---------------------------------
def _fake_pool(n_train: int = 300, n_test: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n_train + n_test):
        rows.append({"empi_anon": f"{10_000_000 + i}",
                     "split": "train" if i < n_train else "test",
                     "primary_event": i % 7 == 0,
                     "side_source": "coded" if i % 3 else "recovered"})
    return pd.DataFrame(rows)


def test_the_extension_is_additive_test_only_and_disjoint():
    pool = _fake_pool()
    already = set(pool[pool["split"] == "test"]["empi_anon"].head(41))
    ext = draw_outcome_audit_extension(pool, already, 60, seed=20260904)
    assert len(ext) == 60
    assert set(ext["split"]) == {"test"}
    assert not (set(ext["empi_anon"]) & already)          # the 200 are never re-drawn
    # deterministic given the recorded seed
    assert ext["empi_anon"].tolist() == draw_outcome_audit_extension(
        pool, already, 60, seed=20260904)["empi_anon"].tolist()
    # events are over-sampled the same way the pre-specified draw over-samples them
    assert 0 < int(ext["primary_event"].sum()) <= 30
    # and it cannot exceed what the split holds
    assert len(draw_outcome_audit_extension(pool, already, 10_000, seed=1)) == 200 - 41
    assert draw_outcome_audit_extension(pool, already, 0, seed=1).empty


def test_the_scoresheet_carries_no_derived_label_column():
    """The blinding contract, asserted rather than eyeballed."""
    base = _outcome_workbook(4, 4).rename(
        columns=lambda c: c[len("derived_"):] if c.startswith("derived_") else c)
    base["empi_anon"] = [f"{i}" for i in range(len(base))]
    base["side_source"] = "coded"
    widened = widen_outcome_audit_workbook(base, n_reviewers=2, shuffle_seed=7)
    sheet = outcome_audit_scoresheet(widened)

    assert [c for c in sheet.columns if c.startswith("derived_")] == []
    for leaked in ("primary_event", "event_indicator", "augmented_event",
                   "composite_uni_event", "upper_bound_event", "contra_side",
                   "days_index_to_event", "censor_reason", "empi_anon", "split",
                   "side_source", "sample_stratum"):
        assert leaked not in sheet.columns, f"{leaked} leaks the derived answer"
    # the reviewer's own answer columns exist and are blank; index_side is one of them,
    # NOT the derived value, which lives in the workbook as derived_index_side
    assert list(sheet.columns) == ["record_index", "index_date",
                                   "n_knee_arthroplasty_cpt_rows", "cpt_chronology",
                                   "event_confirmed", "event_date", "event_side",
                                   "index_side", "notes"]
    assert len(sheet) == len(widened) == len(base)          # `.all()` is True when empty
    assert (sheet[["event_confirmed", "event_date", "event_side", "index_side",
                   "notes"]] == "").all().all()
    assert "derived_index_side" in widened.columns


def test_widening_mirrors_the_image_audit_triplet_convention():
    base = _outcome_workbook(3, 3).rename(
        columns=lambda c: c[len("derived_"):] if c.startswith("derived_") else c)
    base["empi_anon"] = [f"{i}" for i in range(len(base))]
    w = widen_outcome_audit_workbook(base, n_reviewers=2)
    for item in OUTCOME_AUDIT_ITEMS:
        for suffix in ("_r1", "_r2", "_adjudicated"):
            assert f"{item}{suffix}" in w.columns
    for c in ("notes_r1", "notes_r2", "adjudicator_notes"):
        assert c in w.columns
    assert w["record_index"].tolist() == [f"A{i + 1:04d}" for i in range(len(base))]
    assert w["record_index"].is_unique
    # the _r1 block precedes the _r2 block, which precedes the adjudicated block
    order = list(w.columns)
    assert order.index("event_confirmed_r1") < order.index("event_confirmed_r2") \
        < order.index("event_confirmed_adjudicated")


def test_the_row_shuffle_breaks_the_position_label_signal():
    """The pre-specified sample is sorted with all 100 events first. Handing a reviewer
    that order would let them read the derived label off the row number.

    The determinism half of this test used to compare `record_index` across two calls at
    the same seed. `widen_outcome_audit_workbook` assigns `record_index` AFTER the shuffle,
    so it reads A0001..A0120 in order whatever the rows did, and the comparison passed with
    `random_state` deleted from the implementation. What is pinned now is a value that
    travels WITH a row, so the assertion fails the moment the permutation changes.
    """
    base = _outcome_workbook(60, 60).rename(
        columns=lambda c: c[len("derived_"):] if c.startswith("derived_") else c)
    # A per-row identity that survives widening: `cpt_chronology` is reviewer context, so
    # it is neither renamed with the `derived_` prefix nor dropped from the sheet.
    base["cpt_chronology"] = [f"2016-01-04 d0 27447 row-{i:04d}" for i in range(len(base))]
    ident, seed = "cpt_chronology", 20260904

    unshuffled = widen_outcome_audit_workbook(base, shuffle_seed=None)
    assert unshuffled["derived_primary_event"].head(60).eq("True").all()      # the defect
    assert unshuffled[ident].tolist() == base[ident].tolist()                 # unmoved

    w = widen_outcome_audit_workbook(base, shuffle_seed=seed)
    first_half = int(w["derived_primary_event"].head(60).eq("True").sum())
    assert 20 < first_half < 40                                              # the fix

    order = w[ident].tolist()
    assert order == base.sample(frac=1.0, random_state=seed)[ident].tolist(), \
        "the rows are not in the order this seed produces"
    assert order != base[ident].tolist(), "nothing moved"
    assert sorted(order) == sorted(base[ident].tolist()), "rows were lost or duplicated"
    assert order == widen_outcome_audit_workbook(base, shuffle_seed=seed)[ident].tolist(), \
        "the same seed produced a different order"
    assert order != widen_outcome_audit_workbook(base, shuffle_seed=seed + 1)[ident].tolist(), \
        "a different seed produced the same order, so the seed is not being used"
    # and the index really is positional, which is why it cannot witness any of the above
    assert w["record_index"].tolist() == [f"A{i + 1:04d}" for i in range(len(base))]


# ---- the scorer -------------------------------------------------------------------
def test_score_outcome_audit_reports_ppv_npv_and_the_backout(tmp_path):
    """2 false positives among 100 algorithm-positives, 1 false negative among 100."""
    wb = _outcome_workbook()
    wb.loc[wb.index[:2], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    wb.loc[wb.index[100], ["event_confirmed_r1", "event_confirmed_r2"]] = "Y"
    rc, out = _run_outcome(tmp_path, wb)
    assert rc == 0

    ppv = _pick(out, "label_accuracy", "ppv", "combined")
    npv = _pick(out, "label_accuracy", "npv", "combined")
    assert (int(ppv["n"]), int(ppv["k"])) == (100, 98)
    assert float(ppv["estimate"]) == pytest.approx(0.98)
    assert float(ppv["ci_low"]) == pytest.approx(wilson_interval(98, 100)[1], abs=1e-6)
    assert (int(npv["n"]), int(npv["k"])) == (100, 99)

    sens = _pick(out, "label_accuracy", "sensitivity", f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")
    spec = _pick(out, "label_accuracy", "specificity", f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")
    exp_s, exp_p = backout_sens_spec(0.98, 0.99, 100, 100)
    assert float(sens["estimate"]) == pytest.approx(exp_s, abs=1e-6)
    assert float(spec["estimate"]) == pytest.approx(exp_p, abs=1e-6)

    # agreement is perfect before adjudication because both reviewers were given the
    # same answers; kappa is defined because they used two categories
    agree = _pick(out, "inter_reviewer", "raw_agreement", "all")
    assert float(agree["estimate"]) == 1.0 and float(agree["ci_low"]) < 1.0


def test_not_assessable_leaves_the_outcome_denominator_and_is_counted(tmp_path):
    wb = _outcome_workbook()
    wb.loc[wb.index[:20], ["event_confirmed_r1", "event_confirmed_r2"]] = SCORE_NA
    rc, out = _run_outcome(tmp_path, wb)
    assert rc == 0
    agree = out[(out["section"] == "inter_reviewer") & (out["metric"] == "raw_agreement")
                & (out["item"] == "event_confirmed")].iloc[0]
    assert int(agree["n"]) == 180
    assert "n_not_assessable=20" in agree["detail"]
    # they leave the PPV stratum too: 20 of the 100 algorithm-positives are undecidable
    assert int(_pick(out, "label_accuracy", "ppv", "combined")["n"]) == 80
    assert int(_pick(out, "label_accuracy", "npv", "combined")["n"]) == 100


def test_index_side_agreement_is_reported_separately_for_the_test_subset(tmp_path):
    """The separate test-subset number is the whole of the answer to R3.1."""
    wb = _outcome_workbook()
    test_rows = wb.index[wb["split"] == "test"]
    train_rows = wb.index[wb["split"] == "train"]
    assert len(test_rows) == 40
    for i in test_rows[:2]:                       # 2 wrong sides among the test patients
        wb.loc[i, ["index_side_r1", "index_side_r2"]] = \
            "R" if wb.loc[i, "derived_index_side"] == "L" else "L"
    for i in train_rows[:5]:
        wb.loc[i, ["index_side_r1", "index_side_r2"]] = \
            "R" if wb.loc[i, "derived_index_side"] == "L" else "L"
    wb.loc[test_rows[10], ["index_side_r1", "index_side_r2"]] = SCORE_NA

    rc, out = _run_outcome(tmp_path, wb)
    assert rc == 0
    overall = _pick(out, "index_side", "agreement", "all", item="index_side")
    test = _pick(out, "index_side", "agreement", "test", item="index_side")
    assert (int(overall["n"]), int(overall["k"])) == (199, 192)
    assert (int(test["n"]), int(test["k"])) == (39, 37)          # 40 less the undecidable
    assert float(test["estimate"]) == pytest.approx(37 / 39)
    assert (float(test["ci_low"]), float(test["ci_high"])) == pytest.approx(
        wilson_interval(37, 39)[1:], abs=1e-6)
    assert float(test["ci_low"]) < float(overall["ci_low"])     # 39 buys a wider interval
    assert "R3.1" in test["detail"]


def test_the_event_date_difference_and_the_five_year_flip(tmp_path):
    wb = _outcome_workbook()
    ev = wb.index[wb["derived_primary_event"] == "True"]
    for i, days in zip(ev[:5], (1, 2, 3, 4, 10)):
        d = (pd.Timestamp("2018-03-06") + pd.to_timedelta(days, unit="D")).date().isoformat()
        wb.loc[i, ["event_date_r1", "event_date_r2"]] = d
    # one event the reviewers place beyond day 1826, so its five-year label flips
    wb.loc[ev[6], ["event_date_r1", "event_date_r2"]] = "2021-04-01"   # index + 1914 days
    # and one they place INSIDE the day-90 landmark, which also flips it out of the window
    wb.loc[ev[7], ["event_date_r1", "event_date_r2"]] = "2016-03-01"   # index + 57 days
    rc, out = _run_outcome(tmp_path, wb)
    assert rc == 0
    med = _pick(out, "event_date", "median_abs_diff_days", "confirmed_events",
                item="event_date")
    assert int(med["n"]) == 100
    assert float(med["estimate"]) == 0.0            # 93 of 100 dates match exactly
    # The max is the DERIVED-to-REFERENCE difference, 2018-03-06 to 2021-04-01, which is
    # 1122 days. It is NOT 1914: that is the index-to-reference offset, a different
    # quantity, and asserting it under an `or "max " in ...` disjunct made the whole
    # assertion vacuous — the second half is true of every detail string this branch emits.
    assert "; max 1122;" in med["detail"]
    assert med["detail"].startswith("IQR 0.0 to 0.0; max 1122; ")
    assert "0 confirmed events had no derived date" in med["detail"]
    flip = _pick(out, "event_date", "five_year_window_flip", "confirmed_events",
                 item="event_date")
    assert (int(flip["n"]), int(flip["k"])) == (100, 2)
    assert float(flip["estimate"]) == pytest.approx(0.02)
    # the LABEL window (day 90, day 1826], not the day-1825 evaluation clamp (D8)
    assert int(out["label_horizon_days"].iloc[0]) == 1826
    assert int(out["label_landmark_days"].iloc[0]) == 90


def test_the_two_percent_label_error_rule_branches_both_ways(tmp_path):
    """A rule that logs its own failure and exits 0 is not a rule.

    With N+ == N- == 100 the cohort weighting is the identity, so the arithmetic is
    visible: 4 of 100 algorithm-positives wrong is (0.04*100 + 0)/200 == exactly 2%,
    which the strict `>` does not trip; 5 is 2.5% and does.
    """
    at_threshold = _outcome_workbook()
    at_threshold.loc[at_threshold.index[:4],
                     ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc, out = _run_outcome(tmp_path / "at", at_threshold)
    rate = _pick(out, "label_error", "cohort_weighted_rate", GATE_PAIR)
    assert float(rate["estimate"]) == pytest.approx(0.02)
    assert "PRE-SPECIFIED GATE" in rate["detail"]
    verdict = _pick(out, "label_error", "exceeds_threshold", GATE_PAIR)
    assert float(verdict["estimate"]) == 0.0
    assert "retained" in verdict["detail"]
    assert _gate(out)["status"] == "passed"
    assert rc == OUTCOME_GATE_PASSED

    over = _outcome_workbook()
    over.loc[over.index[:5], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc2, out2 = _run_outcome(tmp_path / "over", over)
    assert float(_pick(out2, "label_error", "cohort_weighted_rate",
                       GATE_PAIR)["estimate"]) == pytest.approx(0.025)
    assert float(_pick(out2, "label_error", "exceeds_threshold",
                       GATE_PAIR)["estimate"]) == 1.0
    assert "reopen" in _pick(out2, "label_error", "exceeds_threshold", GATE_PAIR)["detail"]
    assert _gate(out2)["status"] == "failed"
    assert rc2 == OUTCOME_GATE_FAILED     # the gate, not a log line

    # every non-binding scope/anchor pair says in as many words that it is not the gate
    others = out2[(out2["metric"] == "exceeds_threshold") & (out2["scope"] != GATE_PAIR)]
    assert len(others) == 1                     # `combined|locked_cohort`, and only it
    assert others["detail"].str.contains("REPORTED, NOT THE GATE").all()


def test_the_naive_sample_rate_is_reported_but_is_not_the_gate(tmp_path):
    """Events are over-sampled about six-fold, so the in-sample discordance rate is not
    the cohort label error rate. Quoting it as one would inflate the error six-fold."""
    wb = _outcome_workbook()
    wb.loc[wb.index[:5], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc, out = _run_outcome(tmp_path, wb, counts={OUTCOME_AUDIT_GATE_ANCHOR: (533, 3176)})
    naive = _pick(out, "label_error", "sample_rate", "combined")
    weighted = _pick(out, "label_error", "cohort_weighted_rate", f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")
    assert float(naive["estimate"]) == pytest.approx(5 / 200)
    assert float(weighted["estimate"]) == pytest.approx(0.05 * 533 / 3709, abs=1e-6)
    assert float(weighted["estimate"]) < float(naive["estimate"])
    assert "NOT the cohort rate" in naive["detail"]
    assert rc == 0                        # 0.72% weighted, under the threshold


# ---- the scope split: `combined` is a mixture, `prespecified` is the sample -----------
def test_every_scope_gets_its_own_rate_and_verdict(tmp_path):
    """PPV, NPV, the design-weighted rate and the verdict are emitted for all three
    scopes, and exactly one scope/anchor pair is labelled as the gate."""
    rc, out = _run_outcome(tmp_path, _mixed_outcome_workbook())
    assert rc == OUTCOME_GATE_PASSED
    scopes = {"combined", OUTCOME_AUDIT_STRATUM_BASE, OUTCOME_AUDIT_STRATUM_EXT}
    for metric in ("ppv", "npv"):
        assert set(out[out["metric"] == metric]["scope"]) == scopes
    pairs = {f"{s}|{OUTCOME_AUDIT_GATE_ANCHOR}" for s in scopes}
    assert set(out[out["metric"] == "cohort_weighted_rate"]["scope"]) == pairs
    assert set(out[out["metric"] == "exceeds_threshold"]["scope"]) == pairs
    # the 260 rows are 200 pre-specified drawn cohort-wide plus 60 test-restricted
    assert int(out["n_workbook_rows"].iloc[0]) == 260
    assert int(_pick(out, "label_error", "sample_rate",
                     OUTCOME_AUDIT_STRATUM_EXT)["n"]) == 60
    binding = out[out["detail"].str.contains("PRE-SPECIFIED GATE", na=False)]
    assert set(binding["scope"]) == {GATE_PAIR}


def test_the_prespecified_scope_gates_even_when_the_combined_pool_would_not(tmp_path):
    """This is the whole of B4, and it is the direction that matters.

    5 of the 100 pre-specified algorithm-positives are wrong, which is 2.5% weighted and
    trips the rule. Diluted by the 30 clean algorithm-positives in the test extension the
    same 5 errors become 3.85% of 130, or 1.92% weighted, which does not. A gate read off
    `combined` would therefore have let a FAILING pre-specified audit through, and would
    have closed deviation D22 on a pool assembled after the reviews were read.
    """
    wb = _mixed_outcome_workbook()
    wb.loc[wb.index[:5], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc, out = _run_outcome(tmp_path, wb)

    pre = _pick(out, "label_error", "cohort_weighted_rate", GATE_PAIR)
    comb = _pick(out, "label_error", "cohort_weighted_rate",
                 f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")
    assert float(pre["estimate"]) == pytest.approx(0.025)
    assert float(comb["estimate"]) == pytest.approx(5 / 130 / 2, abs=1e-6)   # 1.92%
    assert float(comb["estimate"]) < 0.02 < float(pre["estimate"])

    # the two verdicts DISAGREE, both are recorded, and the pre-specified one decides
    assert float(_pick(out, "label_error", "exceeds_threshold",
                       GATE_PAIR)["estimate"]) == 1.0
    assert float(_pick(out, "label_error", "exceeds_threshold",
                       f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")["estimate"]) == 0.0
    assert _gate(out)["status"] == "failed"
    assert rc == OUTCOME_GATE_FAILED


def test_a_non_binding_scope_over_threshold_is_reported_but_does_not_move_the_status(
        tmp_path, caplog):
    """The mirror case: the extension is filthy and the pre-specified sample is clean.

    The rule that decides the exit status is the one signed before scoring began, so a
    20-of-30 error rate inside the test extension is shouted about and written into the
    summary, but it does not silently promote itself into the gate.
    """
    caplog.set_level("INFO")
    wb = _mixed_outcome_workbook()
    ext_pos = wb.index[(wb["sample_stratum"] == OUTCOME_AUDIT_STRATUM_EXT)
                       & (wb["derived_primary_event"] == "True")]
    assert len(ext_pos) == 30
    wb.loc[ext_pos[:20], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc, out = _run_outcome(tmp_path, wb)

    assert float(_pick(out, "label_error", "cohort_weighted_rate",
                       GATE_PAIR)["estimate"]) == 0.0
    ext = _pick(out, "label_error", "cohort_weighted_rate",
                f"{OUTCOME_AUDIT_STRATUM_EXT}|{OUTCOME_AUDIT_GATE_ANCHOR}")
    comb = _pick(out, "label_error", "cohort_weighted_rate",
                 f"combined|{OUTCOME_AUDIT_GATE_ANCHOR}")
    assert float(ext["estimate"]) == pytest.approx(20 / 30 / 2, abs=1e-6)     # 33.3%
    assert float(comb["estimate"]) == pytest.approx(20 / 130 / 2, abs=1e-6)   # 7.69%
    assert float(_pick(out, "label_error", "exceeds_threshold",
                       f"{OUTCOME_AUDIT_STRATUM_EXT}|"
                       f"{OUTCOME_AUDIT_GATE_ANCHOR}")["estimate"]) == 1.0

    g = _gate(out)
    assert g["status"] == "passed"
    assert rc == OUTCOME_GATE_PASSED
    # ... but the pass is not silent about it
    assert "not the pre-declared gate" in g["detail"]
    assert OUTCOME_AUDIT_STRATUM_EXT in g["detail"]
    assert "OVER THRESHOLD OUTSIDE THE PRE-DECLARED GATE" in caplog.text
    assert "GATE PASSED" in caplog.text


def test_the_test_split_anchor_is_reported_and_does_not_trip_the_gate_alone(tmp_path):
    """`outcome_audit_cohort_counts` emits a `test_split` anchor beside `locked_cohort`.

    DECISION_RULE.md section 3 names both count sets, but its section 1 defines the
    consequence over the locked cohort, so only the locked-cohort weighting binds. The
    test-split anchor is reported. Here it is made to exceed on its own — an event
    fraction that could never happen with real counts, precisely so the code path is
    exercised — and the exit status stays a pass.
    """
    wb = _outcome_workbook()
    wb.loc[wb.index[:3], ["event_confirmed_r1", "event_confirmed_r2"]] = "N"
    rc, out = _run_outcome(tmp_path, wb, counts={OUTCOME_AUDIT_GATE_ANCHOR: (100, 100),
                                                 "test_split": (900, 100)})
    binding = _pick(out, "label_error", "cohort_weighted_rate", GATE_PAIR)
    other = _pick(out, "label_error", "cohort_weighted_rate",
                  f"{OUTCOME_AUDIT_STRATUM_BASE}|test_split")
    assert float(binding["estimate"]) == pytest.approx(0.015)          # 3/200
    assert float(other["estimate"]) == pytest.approx(0.03 * 900 / 1000, abs=1e-6)
    assert float(_pick(out, "label_error", "exceeds_threshold",
                       f"{OUTCOME_AUDIT_STRATUM_BASE}|test_split")["estimate"]) == 1.0
    assert "REPORTED, NOT THE GATE" in other["detail"]
    assert _gate(out)["status"] == "passed"
    assert rc == OUTCOME_GATE_PASSED


def test_the_reference_prefers_the_adjudicator_then_reviewer_consensus(tmp_path):
    """Adjudication is a separate recorded step that touches only the disagreements."""
    wb = _outcome_workbook()
    # rows 0 and 1: reviewers split. Row 0 adjudicated to N, row 1 left unadjudicated.
    wb.loc[wb.index[0], "event_confirmed_r2"] = "N"
    wb.loc[wb.index[0], "event_confirmed_adjudicated"] = "N"
    wb.loc[wb.index[1], "event_confirmed_r2"] = "N"
    rc, out = _run_outcome(tmp_path, wb)
    assert rc == 0
    ppv = _pick(out, "label_accuracy", "ppv", "combined")
    # row 1 has no reference at all and drops out; row 0 is a resolved false positive
    assert (int(ppv["n"]), int(ppv["k"])) == (99, 98)
    agree = _pick(out, "inter_reviewer", "raw_agreement", "all")
    assert (int(agree["n"]), int(agree["k"])) == (200, 198)   # BEFORE adjudication


def test_an_unfilled_outcome_workbook_is_awaiting_input_not_a_failure(tmp_path):
    wb = _outcome_workbook()
    for c in [c for c in wb.columns if c.endswith(("_r1", "_r2", "_adjudicated"))]:
        wb[c] = ""
    rc, out = _run_outcome(tmp_path, wb)
    assert rc == OUTCOME_GATE_AWAITING_INPUT
    # `.all()` over an empty selection is True, so both selections are sized first
    inter = out[out["section"] == "inter_reviewer"]
    acc = out[out["section"] == "label_accuracy"]
    assert len(inter) == len(OUTCOME_AUDIT_ITEMS) == 4      # raw_agreement, no kappa row
    assert len(acc) == 4                                    # ppv + npv over 2 scopes
    assert (inter["status"] == "awaiting reviewer input").all()
    assert (acc["status"] == "awaiting adjudicated reference").all()
    g = _gate(out)
    assert g["status"] == "awaiting_reviewer_input"
    assert g["status"] != "passed"
    assert "THE GATE HAS NOT RUN" in g["detail"] and "is NOT a pass" in g["detail"]


def test_the_blank_shipped_packet_does_not_exit_zero(tmp_path, caplog):
    """The defect this closes. `revision/outcome-audit/` ships with every judgement cell
    blank, so running the scorer on it is the FIRST thing the operator does, and the gate
    row it writes reads "THE GATE HAS NOT RUN ... and is NOT a pass". That state used to
    return 0, against a published contract naming only 0 (passed), 2 (failed) and 3 (not
    evaluated), so the exit status said pass while the CSV said the opposite.

    0 is now reserved for a gate that RAN and measured a rate at or under the threshold.
    """
    blank = _outcome_workbook()
    for c in [c for c in blank.columns if c.endswith(("_r1", "_r2", "_adjudicated"))]:
        blank[c] = ""
    with caplog.at_level("WARNING"):
        rc, out = _run_outcome(tmp_path, blank)

    assert rc != OUTCOME_GATE_PASSED, "a blank packet must never exit 0"
    assert rc == OUTCOME_GATE_AWAITING_INPUT == 4
    assert rc not in (OUTCOME_GATE_FAILED, OUTCOME_GATE_NOT_EVALUATED), \
        "nothing is missing and no threshold was crossed; this needs its own code"
    assert bool(rc), "a shell `&&` chain must stop here"

    # the status in the CSV and the exit code are the same fact told twice
    g = _gate(out)
    assert OUTCOME_GATE_EXIT_CODES[g["status"]] == rc
    assert set(OUTCOME_GATE_EXIT_CODES) == set(OUTCOME_GATE_STATUS)
    assert len(set(OUTCOME_GATE_EXIT_CODES.values())) == 4, "four states, four codes"
    assert [k for k, v in OUTCOME_GATE_EXIT_CODES.items() if v == 0] == ["passed"]
    assert "does not exceed" not in caplog.text
    assert "not a pass" in caplog.text


# =========================================================================== #
# THE FROZEN-ARTIFACT GUARD ON THIS MODULE'S WRITE PATHS.                       #
#                                                                              #
# derived-data/cohort/train_arms.json and test_scoring.json carry the training- #
# contract hash the single sealed read was performed under. Overwriting either  #
# does not corrupt a number: it makes make_manuscript.py, manuscript_figures.py #
# and eval_models.py all refuse to render, so the paper stops building with no  #
# warning until the next render. Three write paths here take a caller-supplied  #
# destination and every one of them reached open() unchecked.                   #
# =========================================================================== #
def _sealed_cohort(tmp_path, workbook=None):
    """A config whose cohort_dir is a SANDBOX carrying a stand-in `train_arms.json`.

    Never the real `derived-data/cohort`: these tests aim writes at a sealed filename on
    purpose, and the point is to prove the guard stops them, not to find out the hard way.
    Returns (cfg, workbook path, sealed path, its bytes).
    """
    from pathlib import Path as _P

    tmp_path.mkdir(parents=True, exist_ok=True)
    coh = _P(tmp_path) / "cohort"
    coh.mkdir(parents=True, exist_ok=True)
    cfg_dict = yaml.safe_load((PROJECT_ROOT / "config" / "feasibility.yaml").read_text())
    cfg_dict["paths"]["run_log"] = str(tmp_path / "run.log")
    cfg_dict["paths"]["cohort_dir"] = str(coh)
    cfg_dict["crop_qa"]["outcome_audit_csv"] = str(tmp_path / "outcome_audit_summary.csv")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False))

    sealed = coh / "train_arms.json"
    sealed.write_text(json.dumps({"module": "train_model",
                                  "training_contract_hash": "4b862b5ecb947314"}, indent=2))
    wb = tmp_path / "outcome_workbook.csv"
    (workbook if workbook is not None else _outcome_workbook(2, 2)).to_csv(wb, index=False)
    return load_config(cfg_path), wb, sealed, sealed.read_bytes()


def test_outcome_summary_refuses_to_write_a_sealed_artifact(tmp_path):
    """`--outcome-summary derived-data/cohort/train_arms.json` used to replace the record
    of the single sealed read and exit 0."""
    cfg, wb, sealed, before = _sealed_cohort(tmp_path)
    log = __import__("logging").getLogger("t")
    coh = sealed.parent

    with pytest.raises(AssertionError, match="REFUSED"):
        score_outcome_audit(cfg, wb, log, out_csv=sealed)
    assert sealed.read_bytes() == before, "the sealed artifact was written anyway"

    # the same file spelled three other ways: case, a symlink, and the other frozen name
    (coh / "link.csv").symlink_to(sealed)
    for other in (coh / "TRAIN_ARMS.JSON", coh / "link.csv", coh / "test_scoring.json",
                  coh / "test_hazards_m4_fusion.npz"):
        with pytest.raises(AssertionError, match="REFUSED"):
            score_outcome_audit(cfg, wb, log, out_csv=other)
    assert sealed.read_bytes() == before

    # and an ordinary destination still works, so the guard is not refusing everything
    ok = tmp_path / "elsewhere" / "summary.csv"
    assert score_outcome_audit(cfg, wb, log, out_csv=ok,
                               cohort_counts={OUTCOME_AUDIT_GATE_ANCHOR: (100, 100)}) == 0
    assert ok.exists()


def test_backup_workbook_refuses_to_write_a_sealed_artifact(tmp_path):
    """`--backup-workbook` is a caller-supplied FILENAME joined onto the cohort directory,
    which is where both sealed artifacts live."""
    import src.crop_qa as q

    cfg, _, sealed, before = _sealed_cohort(tmp_path)
    coh = sealed.parent
    log = __import__("logging").getLogger("t")

    for name in ("train_arms.json", "TRAIN_ARMS.JSON", "test_scoring.json"):
        with pytest.raises(AssertionError, match="REFUSED"):
            q.rebuild_image_audit(cfg, [], log, write_panels=False, backup_name=name)
    assert sealed.read_bytes() == before
    # the refusal lands before any work: nothing was read, no index key was written
    assert not (coh / "crop_qa_index_key.csv").exists()


def test_build_outcome_packet_refuses_to_write_a_sealed_artifact(tmp_path):
    """The packet's basenames are fixed, so the way it reaches a sealed artifact is a link.
    `Path.name` is the name of the LINK, so the guard has to resolve before it compares."""
    import src.crop_qa as q

    cfg, _, sealed, before = _sealed_cohort(tmp_path)
    log = __import__("logging").getLogger("t")

    out_dir = tmp_path / "packet"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adjudication_workbook.csv").symlink_to(sealed)

    with pytest.raises(AssertionError, match="REFUSED"):
        q.build_outcome_audit_packet(cfg, out_dir, log)
    assert sealed.read_bytes() == before
    # and it refused BEFORE drawing the sample, so no scoresheet was half-written
    assert not (out_dir / "scoresheet_reviewer1.csv").exists()


def test_a_missing_outcome_workbook_exits_non_zero(tmp_path):
    cfg, _ = _outcome_config(tmp_path, _outcome_workbook(2, 2))
    assert score_outcome_audit(cfg, tmp_path / "nope.csv",
                               __import__("logging").getLogger("t")) == 2


def test_absent_cohort_counts_drop_the_backout_and_do_not_report_a_pass(tmp_path, caplog):
    """Without N+ and N- the design-weighted rate is UNDEFINED, so the gate did not run.

    PPV and NPV are still reported (they do not depend on the cohort counts) and the
    back-out is dropped rather than guessed — but the run must not exit 0, must not claim
    the rate is under the threshold, and must name what was missing. This test used to
    assert `rc == 0` on exactly this path with a perfect fixture, so it passed while
    pinning a gate that returned PASS without ever having been evaluated.
    """
    caplog.set_level("INFO")
    rc, out = _run_outcome(tmp_path, _outcome_workbook(), counts={})
    assert rc == OUTCOME_GATE_NOT_EVALUATED
    assert rc != OUTCOME_GATE_PASSED
    assert out[out["metric"].isin(["sensitivity", "specificity"])].empty
    assert not out[out["metric"] == "ppv"].empty
    # no design-weighted rate was computed for ANY scope, so none is reported as scored
    assert out[(out["metric"] == "cohort_weighted_rate")
               & (out["status"] == "scored")].empty
    g = _gate(out)
    assert g["status"] == "not_evaluated"
    assert "COULD NOT BE EVALUATED" in g["detail"]
    assert OUTCOME_AUDIT_GATE_ANCHOR in g["detail"]          # says what was missing
    assert "does not exceed" not in caplog.text              # never the reassuring line
    assert "WAS NOT EVALUATED" in caplog.text


def test_a_badly_mislabelled_workbook_with_no_counts_does_not_report_success(tmp_path,
                                                                            caplog):
    """The B3 fail-open, end to end: 60% of BOTH strata wrong and no cohort counts.

    The old code caught the missing-parquet exception, set the counts to {}, iterated the
    gate loop zero times, found no exceedance, logged that the cohort-weighted rate did
    not exceed the threshold and returned 0. A 60% label error rate exited clean.
    """
    caplog.set_level("INFO")
    wb = _outcome_workbook()
    bad = list(wb.index[:60]) + list(wb.index[100:160])       # 60% of each stratum
    for i in bad:
        flip = "N" if wb.loc[i, "derived_primary_event"] == "True" else "Y"
        wb.loc[i, ["event_confirmed_r1", "event_confirmed_r2"]] = flip
    rc, out = _run_outcome(tmp_path, wb, counts={})
    assert rc != 0
    assert rc == OUTCOME_GATE_NOT_EVALUATED
    assert _gate(out)["status"] == "not_evaluated"
    # the naive rate is still reported, and it is enormous — 0.60 in both scopes
    assert float(_pick(out, "label_error", "sample_rate", "combined")["estimate"]) == \
        pytest.approx(0.60)
    assert float(_pick(out, "label_error", "sample_rate",
                       OUTCOME_AUDIT_STRATUM_BASE)["estimate"]) == pytest.approx(0.60)
    assert "does not exceed" not in caplog.text
    assert "GATE PASSED" not in caplog.text


def test_unreachable_cohort_parquets_are_a_not_evaluated_gate_not_a_pass(tmp_path, caplog):
    """The real-world shape of B3: `derived-data/` is simply not there.

    `cohort_counts` is left to be fetched, `outcome_audit_cohort_counts` raises
    FileNotFoundError, and the run must surface that rather than swallow it.
    """
    caplog.set_level("INFO")
    wb = _outcome_workbook()
    cfg_dict = yaml.safe_load((PROJECT_ROOT / "config" / "feasibility.yaml").read_text())
    cfg_dict["paths"]["run_log"] = str(tmp_path / "run.log")
    cfg_dict["paths"]["cohort_dir"] = str(tmp_path / "no-such-derived-data")
    cfg_dict["crop_qa"]["outcome_audit_csv"] = str(tmp_path / "summary.csv")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False))
    wb_path = tmp_path / "wb.csv"
    wb.to_csv(wb_path, index=False)

    cfg = load_config(cfg_path)
    rc = score_outcome_audit(cfg, wb_path, __import__("logging").getLogger("t"))
    assert rc == OUTCOME_GATE_NOT_EVALUATED
    out = pd.read_csv(tmp_path / "summary.csv")
    g = _gate(out)
    assert g["status"] == "not_evaluated"
    assert "FileNotFoundError" in g["detail"]                # says what was missing
    assert "does not exceed" not in caplog.text


def test_the_gate_is_not_evaluated_when_the_prespecified_scope_is_absent(tmp_path):
    """A workbook of nothing but extension rows has no pre-specified scope to gate on.

    Silently gating the extension instead would swap the sample the rule was written for
    with one drawn from the test split after the reviews were read.
    """
    ext = _outcome_workbook(50, 50, stratum=OUTCOME_AUDIT_STRATUM_EXT, prefix="B")
    ext["split"] = "test"
    rc, out = _run_outcome(tmp_path, ext)
    assert rc == OUTCOME_GATE_NOT_EVALUATED
    g = _gate(out)
    assert g["status"] == "not_evaluated"
    assert OUTCOME_AUDIT_STRATUM_BASE in g["detail"]
    assert OUTCOME_AUDIT_STRATUM_EXT in g["detail"]          # names what IS there
    # the extension's own weighted rate is still computed and reported, just not gated on
    assert not out[(out["metric"] == "cohort_weighted_rate")
                   & (out["scope"] == f"{OUTCOME_AUDIT_STRATUM_EXT}|"
                                      f"{OUTCOME_AUDIT_GATE_ANCHOR}")].empty
