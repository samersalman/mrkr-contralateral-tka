"""sweep_convnext.py - the ConvNeXt-Tiny hyperparameter sweep D28 never ran.

Peer review, reviewer 2 comment 1 and reviewer 1 comment 2: the manuscript abandons the
pre-specified ConvNeXt-Tiny encoder on the evidence of a single configuration, and there is
no sweep script, no grid and no sweep output anywhere in the project. This module is that
sweep. It exists to answer one question with numbers rather than with an argument: does
ConvNeXt-Tiny fit these 2,597 training patients under ANY reasonable optimisation recipe, or
was the original recipe the whole problem?

What it measures, and why that choice is not negotiable
-------------------------------------------------------
**Training NLL, and only training NLL.** That is the exact quantity D28 used to abandon the
encoder, so a sweep reported on anything else would not answer the reviewer's question. It
also means no split beyond TRAIN is ever SCORED: there is no early stopping here, no
validation pass, no checkpoint selection, and therefore nothing for a reviewer to call
tuning on the 54-event validation split. The module runs a fixed number of epochs and
records what the training loss did.

D28's own figures for that quantity, a "best training NLL 0.587 against a base rate of
0.610", are **WITHDRAWN** (2026-09-04). No artifact in this repository carries either
number, the run that produced them was not preserved, and
``outputs/protocol_deviations.md`` forbids any document in the package from quoting them.
They are named here only so a reader who met them elsewhere sees them retracted rather than
quietly deleted. What reproduces, from ``outputs/tables/train_history.csv``, is the mean
over five seeds of each seed's MINIMUM training NLL: 0.607128 for the ConvNeXt-Tiny arm
(key ``r1_densenet_frontal``, a misnomer) against 0.371118 for DenseNet121 on the identical
frontal crops, measured against mean FIRST-EPOCH training NLLs of 0.611804 and 0.612705 in
the same table. No arm's first-epoch training NLL is 0.610; the five arms span 0.5997 to
0.6127. The base rate is therefore not a round constant to be quoted, and this module does
not quote one. It COMPUTES ``train_nll_base`` per cell, the NLL of that cell's own marginal
discrete-time hazard on its own training set, and records it in every row and every summary
line beside the fitted loss. That is the operational definition every sweep number is read
against.

Three structural guards, not three promises:

* :func:`assert_training_side_only` refuses ``test`` (through
  ``src.train_model.assert_development_splits``, so there is still exactly one predicate in
  the repository that decides what "not the test set" means) and then narrows further and
  refuses ``val`` as well. Every dataset this module builds routes through it. Precisely:
  ``src.train_model.TrainingData.__init__`` MATERIALISES both development splits, because
  it loops ``DEV_SPLITS = ("train", "val")``, so the ``val-*.tar`` shards are decoded to
  ``.npy`` on the way in. What this guard forbids is HOLDING or SCORING a validation
  dataset: :func:`run_cell` builds ``data.dataset("train", ...)`` and nothing else, and no
  validation row reaches a loss anywhere in this module.
* :func:`assert_development_shards` refuses to start if the resolved shard tree is the
  sealed one (``model_image.local.test_shard_dir``) or if
  ``model_image.local.forbid_test_split`` has been turned off.
* There is no ``--split`` flag, no ``allow_sealed`` argument and no call into
  ``src/score_test.py``. The sealed path is simply not implemented here, exactly as in
  ``src/train_model.py``.

Nothing is checkpointed. A sweep cell is a throwaway run whose only artefact is a row in a
CSV, so this module cannot write into ``model_image.local.checkpoint_dir`` and cannot
disturb the 35 frozen checkpoints the manuscript's ensemble is built from.

The two stages
--------------
A full grid over every axis is 96 cells, which does not fit in a Colab session, so the
sweep is staged and the second stage is chosen by the first. That 96 is DERIVED, not typed:
:data:`FULL_GRID_AXES` lists the five axes and the levels the sweep varies them over, and
:data:`FULL_GRID_CELLS` is their product, printed by ``--dry-run`` and pinned to this
sentence by ``tests/test_train_model.py``. An earlier draft of this docstring said 288,
which is three times the real grid and matches no product of these axes.

*Stage 1, screen.* Encoder learning rate {3e-5, 1e-4, 3e-4, 1e-3} crossed with layer-wise
learning-rate decay {none, 0.75, 0.9} = 12 configurations, one seed, 10 epochs, drop-path
fixed at 0.0. Ten epochs is enough because the failure signature D28 describes (a loss that
sits on the base rate instead of falling below it) is visible by epoch three to five.

*Stage 2, confirm.* The best two Stage-1 configurations, re-run at five seeds and 40 epochs,
crossed with warm-up {0, 5}, drop-path {0.0, 0.1} and input size {512, 224}. The 224 px arm
tests D28's own stated but never tested hypothesis, that feeding 512 px crops to a backbone
pretrained at 224 px is what broke it.

``--design ofat`` replaces the Stage-2 full cross with a one-factor-at-a-time design (the
reference cell plus one cell per off-reference level). It answers the same three questions
at half the compute and cannot see an interaction. ``--dry-run`` prints the cost of both,
so the choice is made on numbers.

What is held at production, and why that is the whole point
-----------------------------------------------------------
The sweep writes its rows into the same summary as the A1 baselines, 0.607128 and 0.371118,
which were trained under ``freeze_encoder_epochs: 3``: head-only for three epochs, then the
backbone thaws (``src.train_model.set_encoder_trainable``). Any axis this module silently
changed away from those runs would be attributable for a cell that beat 0.607128 just as
much as the axis it means to be varying, and D41 pre-commits the deviation register to
calling the original abandonment premature if a cell converges. A confounded comparison is
the one thing that verdict must not rest on.

So gradual unfreezing IS applied here, on the production schedule, and it is RECORDED.
:attr:`SweepCell.freeze_epochs` defaults to ``model_image.freeze_encoder_epochs`` from the
same config the arms were trained from, appears in ``config_id``, in
:data:`SWEEP_COLUMNS`, in :data:`SUMMARY_COLUMNS` and in every log line, and
:func:`a1_baselines` reads the A1 rows' own value out of the frozen
``derived-data/cohort/train_arms.json`` contract rather than assuming it, so the two are
comparable on the record and not merely by assertion. ``--freeze-encoder-epochs`` can move
it deliberately; doing so logs a warning that those cells are no longer like-for-like with
the A1 rows printed beside them, and every affected row carries the value it ran under.

Every other knob is production too, by construction rather than by inspection:
:func:`run_cell` calls ``src.train_model.train_one_epoch`` unchanged and takes the fresh
half of the optimiser straight out of ``src.train_model.param_groups``. A sweep cell and a
production epoch therefore differ in the five swept axes, in the absence of a validation
pass and of early stopping, and in nothing else.

Layer-wise learning-rate decay
------------------------------
LLRD is the axis most likely to matter and the easiest to get wrong, so it is implemented
against ConvNeXt's actual parameter groups rather than against a name heuristic.
``src/train_model.param_groups`` already splits the network into a freshly initialised half
(head, projection, view embedding, pooling) at ``lr * head_lr_mult`` and the ImageNet
encoder at ``lr``. This module keeps that split verbatim - the fresh group comes straight
out of ``param_groups``, so the half of the optimiser this sweep is not varying is provably
identical to production - and re-splits only the encoder half, one group per depth:

    stem -> 0,  stages.i.blocks.j -> (blocks before stage i) + j + 1,  timm head -> last

with ``lr(layer) = encoder_lr * decay ** (n_layers - 1 - layer)``. ConvNeXt-Tiny has
[3, 3, 9, 3] blocks, so there are 20 depths; at decay 0.75 the stem trains at 0.42% of the
encoder rate and at 0.9 it trains at 13.5%. A stage's downsample layer takes the depth of
the first block it feeds. With ``llrd = None`` the function delegates to ``param_groups``
unchanged, so the twelve Stage-1 cells contain the production optimiser exactly.

Outputs
-------
``outputs/tables/convnext_sweep_stage1.csv``          one row per (config, seed, epoch)
``outputs/tables/convnext_sweep_stage1_summary.csv``  one row per config, plus the A1 rows
``outputs/tables/convnext_sweep_stage2.csv``          same schema as stage 1
``outputs/tables/convnext_sweep_stage2_summary.csv``  same schema as the stage-1 summary

The summary reports, per configuration, the MEAN OVER SEEDS OF EACH SEED'S MINIMUM training
NLL, which is the statistic ``outputs/tables/train_history.csv`` yields for the arms already
trained. :func:`a1_baselines` recomputes those A1 numbers from that file and writes them into
the same summary as reference rows, so the sweep is read beside the baseline it has to beat
and neither number is typed by hand.

Run::

    ~/.venvs/mrkr-torch/bin/python -m src.sweep_convnext --config config/feasibility.yaml \\
        --dry-run                                   # enumerate the grid, cost it, touch nothing
    ~/.venvs/mrkr-torch/bin/python -m src.sweep_convnext --stage 1
    ~/.venvs/mrkr-torch/bin/python -m src.sweep_convnext --stage 2 [--design full|ofat]

Accept before starting: if a configuration makes ConvNeXt-Tiny converge, honesty requires
reporting it and D28 has to say the original abandonment was premature. That is a real
possible outcome of running this file.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.model_clinical import SEALED_SPLIT
from src.train_model import (
    DEV_SPLITS,
    TrainSettings,
    TrainingData,
    arm_spec,
    assert_development_splits,
    base_hazard_from,
    make_loader,
    make_scheduler,
    param_groups,
    seed_everything,
    require_torch,
    resolve_device,
    SurvivalFusionNet,
    N_INTERVALS,
    dt_nll_numpy,
    train_one_epoch,
    empty_device_cache,
    assert_not_frozen_artifact,
    set_encoder_trainable,
    read_json_retrying,
)

MODULE = "sweep_convnext"

# --------------------------------------------------------------------------- #
# FROZEN GRID - deliberately NOT in config, for the same reason the discrete-   #
# time grid is not: a config edit must not be able to quietly redefine what the #
# manuscript calls "the sweep".                                                 #
# --------------------------------------------------------------------------- #
SWEEP_ARCHITECTURE = "convnext_tiny"
SWEEP_ARM = "r1_densenet_frontal"      # the key is a misnomer; this arm IS the ConvNeXt run
SWEEP_METRIC = "train_nll"
SWEEP_SPLIT = "train"                  # the ONLY split this module may hold
SWEEP_BASENAME_PREFIX = "convnext_sweep"   # the ONLY basename it may write

STAGE1_ENCODER_LRS = (3e-5, 1e-4, 3e-4, 1e-3)
STAGE1_LLRD = (None, 0.75, 0.9)        # None = one rate for the whole encoder (production)
STAGE1_EPOCHS = 10
STAGE1_N_SEEDS = 1
STAGE1_DROP_PATH = 0.0
STAGE1_WARMUP = 2                      # the configured production warm-up; not an axis here
STAGE1_INPUT_PX = 512

#: The production gradual-unfreeze schedule: head-only for three epochs, then the backbone
#: thaws. NOT an axis, and held identical in both stages. Every arm in
#: ``derived-data/cohort/train_arms.json`` was trained under it, including the ConvNeXt run
#: whose 0.607128 the sweep is printed beside, so a cell that ran without it would be
#: cheaper to beat for a reason that has nothing to do with the axes being swept. Declared
#: here rather than read from config for the same reason the rest of this block is:
#: :func:`assert_freeze_matches_baselines` then CHECKS the config and the frozen contract
#: against it, so a config edit surfaces as a refusal instead of as a silent redefinition.
SWEEP_FREEZE_EPOCHS = 3

STAGE2_TOP_K = 2
STAGE2_EPOCHS = 40
STAGE2_N_SEEDS = 5

#: What the A1 rows the sweep is printed beside actually cost, in epochs. They were trained
#: by ``src/train_model.py`` with early stopping on validation NLL, so they stopped at 18
#: and 17 epochs respectively while this module runs a FIXED loop with no validation pass
#: and therefore no early stopping. At :data:`STAGE2_EPOCHS` a stage-2 cell gets more than
#: twice the descent budget of the rows it is compared against, and "mean of per-seed
#: minimum training NLL" is monotone in that budget: the comparison flatters the sweep for
#: a reason that has nothing to do with the axes being swept. ``--epochs`` exists to match
#: it. The numbers are advisory, printed by :func:`describe_epoch_budget`, never enforced,
#: because the honest record is the ``n_epochs`` column every row already carries.
A1_EPOCHS_RUN = {"r1_densenet_frontal": 18, "m2_frontal": 17}
STAGE2_WARMUP = (0, 5)
STAGE2_DROP_PATH = (0.0, 0.1)
STAGE2_INPUT_PX = (512, 224)

#: The five axes this module varies, and the levels it varies them over. Stage 1 screens the
#: first two with the rest held at production; stage 2 crosses the last three over the best
#: stage-1 cells. The staging exists to avoid the full cross of all five, so the size of that
#: cross belongs in ONE place and is derived rather than typed: the module docstring said 288
#: for a grid that is 4 x 3 x 2 x 2 x 2 = 96, and nothing in the code contradicted it.
#: ``freeze_encoder_epochs`` is deliberately NOT here. It is held at the production value the
#: A1 baselines were trained under so that a cell beating 0.607128 is attributable to these
#: axes; see :attr:`SweepCell.freeze_epochs`.
FULL_GRID_AXES = {
    "encoder_lr": STAGE1_ENCODER_LRS,
    "llrd": STAGE1_LLRD,
    "warmup": STAGE2_WARMUP,
    "drop_path": STAGE2_DROP_PATH,
    "input_px": STAGE2_INPUT_PX,
}
FULL_GRID_CELLS = math.prod(len(v) for v in FULL_GRID_AXES.values())

#: ConvNeXt-Tiny stage depths. Asserted against the built model, never trusted.
CONVNEXT_TINY_BLOCKS = (3, 3, 9, 3)

#: Fallback per-epoch cost when outputs/tables/train_history.csv is unreadable. The real
#: default is the MEDIAN measured ``secs`` of the ConvNeXt arm in that file; this constant
#: exists only so ``--dry-run`` still prints something on a machine with no history.
FALLBACK_SECS_PER_EPOCH = 60.0

#: ``freeze_epochs`` and ``encoder_frozen`` are in this schema because the sweep is read
#: beside the A1 baselines, which were trained with three frozen epochs. The first records
#: what schedule the cell ran under; the second records, per epoch, whether the backbone was
#: actually frozen for THAT epoch, so the schedule can be audited off the CSV instead of
#: taken on trust.
SWEEP_COLUMNS = ["stage", "config_id", "seed", "epoch", "arch", "arm", "encoder_lr",
                 "head_lr_mult", "llrd", "warmup", "drop_path", "input_px",
                 "freeze_epochs", "encoder_frozen", "n_epochs",
                 "train_nll", "train_nll_base", "lr_now", "secs"]
SUMMARY_COLUMNS = ["stage", "config_id", "arch", "encoder_lr", "head_lr_mult", "llrd",
                   "warmup", "drop_path", "input_px", "freeze_epochs", "n_epochs",
                   "n_seeds", "seeds",
                   "min_train_nll_per_seed", "best_epoch_per_seed", "mean_min_train_nll",
                   "sd_min_train_nll", "train_nll_base", "pct_fall_from_base", "source"]


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(MODULE)
    lg.setLevel(logging.INFO); lg.propagate = False
    if not any(getattr(h, "_mrkr", False) for h in lg.handlers):
        fh = logging.FileHandler(log_path, mode="a"); fh._mrkr = True  # type: ignore[attr-defined]
        fh.setFormatter(logging.Formatter(f"{MODULE} | %(asctime)s | %(levelname)s | %(message)s",
                                          datefmt="%Y-%m-%dT%H:%M:%S")); lg.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout); sh._mrkr = True  # type: ignore[attr-defined]
        sh.setFormatter(logging.Formatter(f"{MODULE} | %(levelname)s | %(message)s"))
        lg.addHandler(sh)
    return lg


# =========================================================================== #
# 1. GUARDS - the first thing that touches anything                            #
# =========================================================================== #
def assert_training_side_only(splits, *, metric: str = SWEEP_METRIC) -> list[str]:
    """The sweep may hold TRAIN rows and may report TRAIN NLL. Nothing else.

    Two narrowings, in this order:

    1. ``src.train_model.assert_development_splits`` refuses the sealed split. It is called
       rather than reimplemented so that the repository keeps ONE predicate for what "not
       the test set" means, and so a future change to that predicate reaches this module.
    2. Then ``val`` is refused as well. D28's decision was taken on training NLL, so a
       sweep that answers it has no reason to score the validation split, and one that
       never scores it cannot be accused of tuning on 54 events.

    ``metric`` is checked too: this module may not be repurposed to select on a validation
    quantity by passing a different string.
    """
    out = assert_development_splits(splits)          # refuses SEALED_SPLIT, loudly
    forbidden = sorted(set(out) - {SWEEP_SPLIT})
    assert not forbidden, (
        f"REFUSED: {MODULE} was asked for split(s) {forbidden}. This sweep reports "
        f"{SWEEP_METRIC} on the {SWEEP_SPLIT} split alone: it runs a fixed number of epochs "
        f"with no early stopping, so it has no use for validation and must not be able to "
        f"tune on it. The sealed split is refused one level up by "
        f"src.train_model.assert_development_splits.")
    assert str(metric) == SWEEP_METRIC, (
        f"REFUSED: {MODULE} selects on {SWEEP_METRIC!r}, the exact quantity D28 used, not on "
        f"{metric!r}.")
    return out


def assert_development_shards(cfg: Config, settings: TrainSettings) -> None:
    """Refuse to start against the sealed shard tree, or with the split guard turned off."""
    loc = cfg["model_image"]["local"]
    assert bool(loc["forbid_test_split"]), (
        "model_image.local.forbid_test_split is false; this sweep will not run without it")
    sealed = cfg.path(loc["test_shard_dir"]).expanduser()
    here = Path(settings.shard_dir).expanduser()
    assert here.resolve(strict=False) != sealed.resolve(strict=False), (
        f"REFUSED: the shard tree resolves to the SEALED tree {sealed}. The sweep reads "
        f"development crops only.")
    assert SEALED_SPLIT not in here.name, (
        f"REFUSED: shard tree {here} looks like the sealed one")


def a1_freeze_epochs(train_arms_json) -> int | None:
    """The unfreeze schedule the A1 baselines were ACTUALLY trained under, off the record.

    ``derived-data/cohort/train_arms.json`` stores the whole ``training_contract`` the
    single sealed read was performed under, so the schedule the 0.607128 and 0.371118 rows
    ran with is on disk and does not have to be assumed. Returns ``None`` when the file is
    absent (a fresh checkout, or Colab before the artifacts are restored), which
    :func:`assert_freeze_matches_baselines` treats as "cannot check", never as "agrees".
    """
    p = Path(train_arms_json)
    if not p.exists():
        return None
    doc = read_json_retrying(p) or {}
    v = (doc.get("training_contract") or {}).get("freeze_encoder_epochs")
    return None if v is None else int(v)


def assert_freeze_matches_baselines(freeze_epochs: int, settings: TrainSettings, *,
                                    train_arms_json=None, deliberate: bool = False,
                                    log: logging.Logger | None = None) -> int:
    """The sweep's unfreeze schedule must be the one the A1 baselines were trained under.

    This is the guard for the confound the sweep would otherwise carry. Its rows are written
    into the same summary as ``A1:r1_densenet_frontal`` (0.607128) and ``A1:m2_frontal``
    (0.371118), and D41 pre-commits the register to recording that the ConvNeXt abandonment
    was premature if a cell converges. Both A1 arms were trained with three frozen epochs.
    A sweep that ran with none would hand every cell a differently-optimised network, so a
    cell that beat 0.607128 would be evidence about the freeze at least as much as about the
    encoder learning rate, and the verdict would fire on a comparison that does not hold.

    Three sources must agree, and each is checked separately so the message says WHICH
    moved: this module's frozen declaration, the live config, and the frozen training
    contract on disk. ``deliberate`` (``--freeze-encoder-epochs``) turns the refusal into a
    loud warning, for the one legitimate use, asking whether the freeze itself was the
    problem. Cells run that way are not like-for-like with the A1 rows beside them, they say
    so in ``config_id`` and in the ``freeze_epochs`` column, and the warning says it too.
    """
    want, cfg_val = int(freeze_epochs), int(settings.freeze_encoder_epochs)
    a1 = a1_freeze_epochs(train_arms_json) if train_arms_json is not None else None
    mismatch = [f"this module declares SWEEP_FREEZE_EPOCHS = {SWEEP_FREEZE_EPOCHS}"
                ] if want != SWEEP_FREEZE_EPOCHS else []
    if want != cfg_val:
        mismatch.append(f"model_image.freeze_encoder_epochs is {cfg_val}")
    if a1 is not None and want != a1:
        mismatch.append(f"the A1 baselines were trained at {a1} "
                        f"(training_contract in {Path(train_arms_json).name})")
    if mismatch:
        detail = ("; ".join(mismatch) + f", but this run would use {want}")
        if not deliberate:
            raise AssertionError(
                f"REFUSED: the sweep's gradual-unfreeze schedule does not match the runs it "
                f"is compared against. {detail}. Every cell is written into the same summary "
                f"as A1:{SWEEP_ARM} (0.607128) and A1:m2_frontal (0.371118), so a cell that "
                f"beat either under a different freeze schedule would be evidence about the "
                f"schedule, not about the swept axes, and D41's 'the abandonment was "
                f"premature' would fire on a confounded comparison. Restore the schedule, or "
                f"pass --freeze-encoder-epochs to move it deliberately and accept that those "
                f"cells are not like-for-like.")
        if log:
            log.warning("DELIBERATE freeze-schedule change: %s. These cells are NOT "
                        "like-for-like with the A1 rows in the same summary; every row "
                        "carries freeze_epochs=%d and every config_id ends _fr%d.",
                        detail, want, want)
    elif log:
        log.info("gradual unfreezing ON at %d epoch(s), the schedule the A1 baselines were "
                 "trained under%s", want,
                 "" if a1 is None else f" (confirmed against {Path(train_arms_json).name})")
    return want


# =========================================================================== #
# 2. THE GRID                                                                  #
# =========================================================================== #
@dataclass(frozen=True)
class SweepCell:
    """One configuration of the sweep. ``config_id`` is its stable, readable name.

    ``freeze_epochs`` is a FIELD rather than an implicit zero because the sweep is read
    beside baselines that were trained with three frozen epochs. It is not an axis: it
    defaults to :data:`SWEEP_FREEZE_EPOCHS` on every cell of both stages, which is what
    makes a cell's training NLL comparable to 0.607128. It is carried on the cell, in
    ``config_id``, and in every written row so that a reader can see WHICH schedule
    produced a number instead of having to trust that one was applied.
    """

    stage: int
    encoder_lr: float
    llrd: float | None
    warmup: int
    drop_path: float
    input_px: int
    freeze_epochs: int
    n_epochs: int
    seeds: tuple[int, ...]

    @property
    def config_id(self) -> str:
        d = "none" if self.llrd is None else f"{self.llrd:g}"
        return (f"s{self.stage}_lr{self.encoder_lr:g}_llrd{d}_wu{self.warmup}"
                f"_dp{self.drop_path:g}_px{self.input_px}_fr{self.freeze_epochs}")

    def as_row(self) -> dict:
        return {"stage": self.stage, "config_id": self.config_id,
                "encoder_lr": float(self.encoder_lr),
                "llrd": ("none" if self.llrd is None else float(self.llrd)),
                "warmup": int(self.warmup), "drop_path": float(self.drop_path),
                "input_px": int(self.input_px),
                "freeze_epochs": int(self.freeze_epochs), "n_epochs": int(self.n_epochs)}

    def encoder_is_frozen_at(self, epoch: int) -> bool:
        """The production predicate, verbatim: ``src/train_model.py`` thaws at
        ``epoch >= settings.freeze_encoder_epochs``."""
        return int(epoch) < int(self.freeze_epochs)


def stage1_grid(seeds, *, freeze_epochs: int = SWEEP_FREEZE_EPOCHS) -> list[SweepCell]:
    """12 cells: encoder LR x layer-wise decay, one seed, 10 epochs, drop-path 0.0.

    Warm-up, drop-path, input size and the gradual-unfreeze schedule are all held at their
    production values here, so a stage-1 cell differs from the A1 ConvNeXt run in the
    encoder learning rate and the layer-wise decay and in nothing else.
    """
    s = tuple(int(x) for x in seeds)[:STAGE1_N_SEEDS]
    assert len(s) == STAGE1_N_SEEDS, f"stage 1 needs {STAGE1_N_SEEDS} seed, got {seeds}"
    cells = [SweepCell(stage=1, encoder_lr=lr, llrd=d, warmup=STAGE1_WARMUP,
                       drop_path=STAGE1_DROP_PATH, input_px=STAGE1_INPUT_PX,
                       freeze_epochs=int(freeze_epochs),
                       n_epochs=STAGE1_EPOCHS, seeds=s)
             for lr in STAGE1_ENCODER_LRS for d in STAGE1_LLRD]
    assert len(cells) == len(STAGE1_ENCODER_LRS) * len(STAGE1_LLRD) == 12
    return cells


def stage2_grid(best: list[SweepCell], seeds, *, design: str = "full") -> list[SweepCell]:
    """The best Stage-1 cells re-run at 5 seeds and 40 epochs over the three Stage-2 axes.

    ``full`` is the complete cross (``len(best)`` x 2 x 2 x 2). ``ofat`` is the reference
    cell (first level of every axis) plus one cell per off-reference level, which answers
    the same three questions at half the compute and can see no interaction between them.

    The unfreeze schedule is INHERITED from the stage-1 cell being confirmed rather than
    reset, so stage 2 confirms the configuration stage 1 actually screened.
    """
    assert design in ("full", "ofat"), f"unknown design {design!r}; have full, ofat"
    s = tuple(int(x) for x in seeds)
    assert len(s) == STAGE2_N_SEEDS, f"stage 2 needs {STAGE2_N_SEEDS} seeds, got {list(s)}"
    ref = (STAGE2_WARMUP[0], STAGE2_DROP_PATH[0], STAGE2_INPUT_PX[0])
    if design == "full":
        combos = [(w, dp, px) for w in STAGE2_WARMUP for dp in STAGE2_DROP_PATH
                  for px in STAGE2_INPUT_PX]
    else:
        combos = [ref]
        for i, levels in enumerate((STAGE2_WARMUP, STAGE2_DROP_PATH, STAGE2_INPUT_PX)):
            for lv in levels[1:]:
                combos.append(tuple(lv if j == i else ref[j] for j in range(3)))
    return [SweepCell(stage=2, encoder_lr=b.encoder_lr, llrd=b.llrd, warmup=w, drop_path=dp,
                      input_px=px, freeze_epochs=int(b.freeze_epochs),
                      n_epochs=STAGE2_EPOCHS, seeds=s)
            for b in best for (w, dp, px) in combos]


def with_epoch_budget(cells: list[SweepCell], n_epochs: int | None) -> list[SweepCell]:
    """Re-budget every cell to ``n_epochs``. ``None`` leaves the stage default alone.

    The budget is not an axis and is not swept: every cell gets the same one, so a
    re-budgeted grid still differs from the A1 rows in the axes it declares and in the
    budget, and in nothing else. ``config_id`` deliberately does NOT encode it, because the
    stage-1 Config 1..12 mapping the supplementary table already prints is keyed on that
    string; the budget travels in the ``n_epochs`` column of every row and summary instead.
    """
    if n_epochs is None:
        return cells
    n = int(n_epochs)
    assert n >= 1, f"--epochs must be at least 1, got {n_epochs}"
    return [replace(c, n_epochs=n) for c in cells]


def describe_epoch_budget(cells: list[SweepCell], log: logging.Logger) -> None:
    """Say out loud how this run's budget compares with the rows it will be printed beside.

    Reported rather than enforced. A sweep cell has no validation pass, so it cannot early
    stop the way the A1 rows did, and there is no budget at which the two are strictly
    like-for-like; stating the numbers lets a reader weigh the gap instead of discovering
    it in the ``n_epochs`` column after the fact.
    """
    budgets = sorted({int(c.n_epochs) for c in cells})
    a1 = ", ".join(f"{k} {v}" for k, v in A1_EPOCHS_RUN.items())
    log.info("epoch budget %s; the A1 rows ran %s with early stopping on validation NLL",
             budgets if len(budgets) > 1 else budgets[0], a1)
    if max(budgets) > max(A1_EPOCHS_RUN.values()):
        log.warning(
            "this run gives each cell up to %d epochs against the A1 rows' %d and %d. "
            "Minimum training NLL falls monotonically with budget, so a cell that beats an "
            "A1 row here has not necessarily beaten it like for like. Pass --epochs %d to "
            "match, or report the contrast at a matched budget from the per-epoch CSV.",
            max(budgets), A1_EPOCHS_RUN["r1_densenet_frontal"],
            A1_EPOCHS_RUN["m2_frontal"], max(A1_EPOCHS_RUN.values()))


# =========================================================================== #
# 3. LAYER-WISE LEARNING-RATE DECAY, against ConvNeXt's real parameter groups   #
# =========================================================================== #
_STEM = re.compile(r"(?:^|\.)stem\.")
_BLOCK = re.compile(r"(?:^|\.)stages\.(\d+)\.blocks\.(\d+)\.")
_DOWNSAMPLE = re.compile(r"(?:^|\.)stages\.(\d+)\.downsample\.")


def convnext_layer_id(name: str, blocks=CONVNEXT_TINY_BLOCKS) -> int:
    """Depth of one ConvNeXt parameter: 0 = stem, 1..sum(blocks) = blocks, last = head.

    Matched by search rather than by prefix so the function keeps working when the encoder
    is wrapped (the 224 px arm wraps it in :class:`ResizedEncoder`), and so a parameter that
    belongs to no stage falls through to the top depth rather than being silently binned
    with the stem, which would give it the smallest learning rate of the whole network.

    A stage's downsample layer takes the depth of the first block it feeds, which is where
    it sits in the forward pass.
    """
    n_layers = len(blocks) and (1 + sum(blocks) + 1)
    if _STEM.search(name):
        return 0
    m = _BLOCK.search(name)
    if m:
        stage, blk = int(m.group(1)), int(m.group(2))
        assert 0 <= stage < len(blocks) and 0 <= blk < blocks[stage], \
            f"{name} is outside the declared ConvNeXt block layout {list(blocks)}"
        return 1 + sum(blocks[:stage]) + blk
    m = _DOWNSAMPLE.search(name)
    if m:
        stage = int(m.group(1))
        assert 0 < stage < len(blocks), f"{name}: stage 0 has no downsample"
        return 1 + sum(blocks[:stage])
    return n_layers - 1


def convnext_block_counts(encoder) -> tuple[int, ...]:
    """Read the block layout off the built model instead of assuming it."""
    counts = []
    for name, _ in encoder.named_parameters():
        m = _BLOCK.search(name)
        if m:
            s, b = int(m.group(1)), int(m.group(2))
            while len(counts) <= s:
                counts.append(0)
            counts[s] = max(counts[s], b + 1)
    return tuple(counts)


def sweep_param_groups(model, settings: TrainSettings, *, encoder_lr: float,
                       llrd: float | None, blocks=None) -> list[dict]:
    """``src.train_model.param_groups`` with the encoder half optionally split by depth.

    The freshly initialised group is taken STRAIGHT from ``param_groups`` at
    ``encoder_lr * head_lr_mult``, so the half of the optimiser this sweep does not vary is
    the production one by construction rather than by inspection. With ``llrd is None`` the
    encoder group is taken from there too and the result is exactly what
    ``src/train_model.py`` builds. Otherwise the encoder is re-split, one group per depth,
    at ``encoder_lr * llrd ** (n_layers - 1 - depth)``.
    """
    require_torch()
    tuned = copy.copy(settings)
    tuned.lr = float(encoder_lr)
    base = param_groups(model, tuned)
    if llrd is None:
        return base
    decay = float(llrd)
    assert 0.0 < decay <= 1.0, f"layer-wise decay must be in (0, 1], got {decay}"
    enc = getattr(model, "encoder", None)
    assert enc is not None, "layer-wise decay needs an encoder; this arm has none"
    counts = tuple(blocks) if blocks else convnext_block_counts(enc)
    assert counts, "no ConvNeXt blocks found; layer-wise decay is implemented for ConvNeXt"
    n_layers = 1 + sum(counts) + 1
    by_depth: dict[int, list] = {}
    for name, p in enc.named_parameters():
        by_depth.setdefault(convnext_layer_id(name, counts), []).append(p)
    groups = [g for g in base if g["name"] == "head"]
    for depth in sorted(by_depth):
        groups.append({"params": by_depth[depth],
                       "lr": encoder_lr * decay ** (n_layers - 1 - depth),
                       "name": f"encoder_L{depth:02d}"})
    return groups


# =========================================================================== #
# 4. THE MODEL FOR ONE CELL                                                    #
# =========================================================================== #
class ResizedEncoder:
    """Bilinear-resize wrapper, so the 224 px arm changes the INPUT and nothing else.

    Defined lazily inside :func:`build_sweep_model` when torch is present; this class body
    is only the documentation anchor. The 512 px crop is the pre-specified one (protocol
    section 13) and stays the default; 224 px exists because D28 asserted, without testing
    it, that feeding 512 px crops to a 224 px-pretrained backbone is what broke ConvNeXt.
    Resizing at the encoder boundary rather than in the dataset keeps the masked border
    band, the augmentation caps and the label construction untouched.
    """


def build_sweep_model(spec: dict, train_ds, settings: TrainSettings, cell: SweepCell,
                      device, *, head_init_scale: float | None = None,
                      dropout: float | None = None):
    """One cell's network: production ``SurvivalFusionNet`` plus drop-path and input size."""
    require_torch()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    assert spec["arch"] == SWEEP_ARCHITECTURE, (
        f"{MODULE} sweeps {SWEEP_ARCHITECTURE}; arm {spec['arm']!r} declares "
        f"{spec['arch']!r}. Point --arm at the ConvNeXt arm.")
    net = SurvivalFusionNet(
        n_intervals=N_INTERVALS, n_clinical=train_ds.clin.shape[1],
        n_views=len(settings.views), mode=spec["mode"], arch=spec["arch"], pretrained=True,
        view_emb_dim=settings.view_emb_dim, base_hazard=base_hazard_from(train_ds),
        head_init_scale=(settings.head_init_scale if head_init_scale is None
                         else float(head_init_scale)),
        dropout=(settings.dropout if dropout is None else float(dropout)),
        drop_path_rate=float(cell.drop_path))

    if int(cell.input_px) != int(settings.out_size):
        px = int(cell.input_px)

        class _Resized(nn.Module):
            __doc__ = ResizedEncoder.__doc__

            def __init__(self, enc):
                super().__init__()
                self.enc = enc
                self.num_features = int(enc.num_features)
                self.px = px

            def forward(self, x):
                x = F.interpolate(x, size=(self.px, self.px), mode="bilinear",
                                  align_corners=False, antialias=True)
                return self.enc(x)

        net.encoder = _Resized(net.encoder)
    return net.to(device)


# =========================================================================== #
# 5. RUN ONE CELL                                                              #
# =========================================================================== #
def run_cell(cell: SweepCell, *, data: TrainingData, spec: dict, settings: TrainSettings,
             device, amp: bool, log: logging.Logger) -> list[dict]:
    """Train every seed of one cell for ``cell.n_epochs`` epochs and return the rows.

    No validation pass, no early stopping, no checkpoint. Everything else is production.
    The loop is deliberately thin: the optimisation step is
    ``src.train_model.train_one_epoch``, unchanged, and the gradual-unfreeze schedule below
    is ``src.train_model.set_encoder_trainable`` under the same predicate the trainer uses
    (``epoch >= freeze_encoder_epochs``). A sweep cell and a production epoch therefore
    differ in the swept axes (encoder learning rate, layer-wise decay, warm-up, drop-path,
    input size), in the absence of a validation pass and early stopping, and in nothing
    else.

    An earlier version of this docstring claimed the difference was "the optimiser's
    learning rates and nothing else" while the module never called
    ``set_encoder_trainable`` at all, so every cell trained the backbone from epoch 0 and
    the A1 rows printed beside it did not. That is the confound this loop now removes.
    """
    require_torch()
    import torch

    assert_training_side_only([SWEEP_SPLIT])
    train_ds = data.dataset(SWEEP_SPLIT, spec, train=True)
    base_nll = float(dt_nll_numpy(np.tile(base_hazard_from(train_ds), (len(train_ds), 1)),
                                  train_ds.at_risk, train_ds.target)[0])
    rows: list[dict] = []
    for seed in cell.seeds:
        seed_everything(int(seed))
        tuned = copy.copy(settings)
        tuned.lr = float(cell.encoder_lr)
        tuned.warmup_epochs = int(cell.warmup)
        tuned.max_epochs = int(cell.n_epochs)
        tuned.freeze_encoder_epochs = int(cell.freeze_epochs)
        net = build_sweep_model(spec, train_ds, tuned, cell, device)
        opt = torch.optim.AdamW(
            sweep_param_groups(net, tuned, encoder_lr=cell.encoder_lr, llrd=cell.llrd),
            lr=float(cell.encoder_lr), weight_decay=tuned.weight_decay)
        loader = make_loader(train_ds, tuned.micro_batch_size, shuffle=True, seed=int(seed),
                             event_aware=tuned.event_aware_minibatch,
                             num_workers=tuned.num_workers,
                             pin_memory=(device.type == "cuda"))
        sched = make_scheduler(
            opt, max(1, math.ceil(len(loader) / max(1, tuned.grad_accum_steps))), tuned)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        for epoch in range(int(cell.n_epochs)):
            t0 = time.time()
            # Gradual unfreezing, on the production schedule and by the production
            # predicate. Every encoder parameter is already registered in the optimiser
            # (see src.train_model.param_groups), so a frozen group simply has no gradient
            # and AdamW skips it; nothing is left out when it thaws.
            frozen = cell.encoder_is_frozen_at(epoch)
            set_encoder_trainable(net, not frozen)
            if epoch == int(cell.freeze_epochs) and int(cell.freeze_epochs):
                log.info("  %-44s seed %d  encoder unfrozen at epoch %d (head-only for the "
                         "first %d)", cell.config_id, seed, epoch, cell.freeze_epochs)
            train_ds.epoch = epoch
            tr = train_one_epoch(net, loader, opt, sched, scaler, train_ds, device=device,
                                 settings=tuned, amp=amp)
            rows.append({
                "stage": cell.stage, "config_id": cell.config_id, "seed": int(seed),
                "epoch": int(epoch), "arch": spec["arch"], "arm": spec["arm"],
                "encoder_lr": float(cell.encoder_lr),
                "head_lr_mult": float(tuned.head_lr_mult),
                "llrd": ("none" if cell.llrd is None else float(cell.llrd)),
                "warmup": int(cell.warmup), "drop_path": float(cell.drop_path),
                "input_px": int(cell.input_px),
                "freeze_epochs": int(cell.freeze_epochs), "encoder_frozen": bool(frozen),
                "n_epochs": int(cell.n_epochs),
                "train_nll": float(tr), "train_nll_base": base_nll,
                "lr_now": float(sched.get_last_lr()[0]),
                "secs": round(time.time() - t0, 2)})
            log.info("  %-44s seed %d  epoch %2d  train NLL %.6f  (base %.6f, %+.2f%%)  "
                     "encoder %s  %.0fs",
                     cell.config_id, seed, epoch, tr, base_nll,
                     100.0 * (tr - base_nll) / base_nll,
                     "FROZEN" if frozen else "thawed", rows[-1]["secs"])
        del net, opt, loader
        empty_device_cache(device)
    return rows


# =========================================================================== #
# 6. SUMMARY: mean over seeds of each seed's MINIMUM training NLL               #
# =========================================================================== #
def summarize(rows, cells: list[SweepCell]) -> pd.DataFrame:
    """One row per configuration, on the statistic ``train_history.csv`` also yields."""
    df = pd.DataFrame(rows, columns=SWEEP_COLUMNS) if not isinstance(rows, pd.DataFrame) else rows
    by_id = {c.config_id: c for c in cells}
    out = []
    for cid, g in df.groupby("config_id", sort=False):
        per_seed = g.groupby("seed")["train_nll"].min()
        best_ep = g.loc[g.groupby("seed")["train_nll"].idxmin()].set_index("seed")["epoch"]
        c = by_id.get(cid)
        base = float(g["train_nll_base"].iloc[0])
        mean_min = float(per_seed.mean())
        out.append({
            "stage": int(g["stage"].iloc[0]), "config_id": cid,
            "arch": str(g["arch"].iloc[0]), "encoder_lr": float(g["encoder_lr"].iloc[0]),
            "head_lr_mult": float(g["head_lr_mult"].iloc[0]), "llrd": g["llrd"].iloc[0],
            "warmup": int(g["warmup"].iloc[0]), "drop_path": float(g["drop_path"].iloc[0]),
            "input_px": int(g["input_px"].iloc[0]),
            "freeze_epochs": int(g["freeze_epochs"].iloc[0]),
            "n_epochs": int(g["n_epochs"].iloc[0]),
            "n_seeds": int(per_seed.size),
            "seeds": str([int(s) for s in per_seed.index]),
            "min_train_nll_per_seed": str([round(float(v), 6) for v in per_seed]),
            "best_epoch_per_seed": str([int(v) for v in best_ep.reindex(per_seed.index)]),
            "mean_min_train_nll": mean_min,
            "sd_min_train_nll": (float(per_seed.std(ddof=1)) if per_seed.size > 1 else 0.0),
            "train_nll_base": base,
            "pct_fall_from_base": 100.0 * (base - mean_min) / base,
            "source": f"{MODULE} stage {int(g['stage'].iloc[0])}"
                      + ("" if c else " (config not in this grid)")})
    df_out = pd.DataFrame(out, columns=SUMMARY_COLUMNS)
    return df_out.sort_values("mean_min_train_nll", ignore_index=True)


def a1_baselines(history_csv: Path, arms=("r1_densenet_frontal", "m2_frontal"), *,
                 train_arms_json=None) -> pd.DataFrame:
    """The A1 reference rows, RECOMPUTED from ``train_history.csv``, never typed.

    Same statistic as :func:`summarize`: the mean over seeds of each seed's minimum training
    NLL. ``r1_densenet_frontal`` is the ConvNeXt-Tiny frontal arm (the key is a misnomer) and
    ``m2_frontal`` is the DenseNet121 arm on the identical crops, so a sweep row sitting
    between them is exactly the comparison reviewer 2 asks for.

    ``freeze_epochs`` is filled from the frozen ``training_contract`` in
    ``train_arms.json`` when that file is available, so the summary states the schedule
    these rows ACTUALLY ran under beside the schedule the sweep cells ran under, and the
    reader can see the comparison is like-for-like rather than being told so. It is left
    blank, never guessed, when the file is not there.
    """
    p = Path(history_csv)
    if not p.exists():
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    h = pd.read_csv(p)
    fr = a1_freeze_epochs(train_arms_json) if train_arms_json is not None else None
    rows = []
    for arm in arms:
        g = h[h["arm"] == arm]
        if g.empty:
            continue
        per_seed = g.groupby("seed")["train_nll"].min()
        best_ep = g.loc[g.groupby("seed")["train_nll"].idxmin()].set_index("seed")["epoch"]
        rows.append({
            "stage": 0, "config_id": f"A1:{arm}", "arch": "", "encoder_lr": np.nan,
            "head_lr_mult": np.nan, "llrd": "", "warmup": np.nan, "drop_path": np.nan,
            "input_px": np.nan, "freeze_epochs": (np.nan if fr is None else int(fr)),
            "n_epochs": int(g["epoch"].max() + 1),
            "n_seeds": int(per_seed.size), "seeds": str([int(s) for s in per_seed.index]),
            "min_train_nll_per_seed": str([round(float(v), 6) for v in per_seed]),
            "best_epoch_per_seed": str([int(v) for v in best_ep.reindex(per_seed.index)]),
            "mean_min_train_nll": float(per_seed.mean()),
            "sd_min_train_nll": (float(per_seed.std(ddof=1)) if per_seed.size > 1 else 0.0),
            "train_nll_base": np.nan, "pct_fall_from_base": np.nan,
            "source": f"A1 baseline recomputed from {p.name}"
                      + ("" if fr is None else
                         f"; freeze_encoder_epochs {fr} from the frozen training_contract")})
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def write_sweep(path: Path, rows) -> pd.DataFrame:
    """Write one stage's rows. Every write in this module routes through here.

    The sweep writes ``convnext_sweep_*`` and nothing else. It must never be able to touch
    ``train_arms.json`` or ``test_scoring.json``: those two carry the training-contract
    hash the single sealed read was performed under, and
    ``src.eval_models.assert_sealed_read_is_recorded`` fails EVERY sealed-split render the
    moment they diverge. A sweep is exploratory and disposable; the manuscript's ability to
    rebuild itself is not.
    """
    df = pd.DataFrame(rows, columns=SWEEP_COLUMNS)
    assert "empi_anon" not in df.columns, "outputs/ is aggregate only (protocol section 28)"
    p = assert_not_frozen_artifact(path, what=f"{MODULE}")
    assert p.name.startswith(SWEEP_BASENAME_PREFIX), (
        f"REFUSED: {MODULE} writes {SWEEP_BASENAME_PREFIX}* and nothing else, not {p.name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


# =========================================================================== #
# 7. COST MODEL AND THE DRY RUN                                                #
# =========================================================================== #
def measured_secs_per_epoch(history_csv: Path, arm: str = SWEEP_ARM) -> tuple[float, str]:
    """Median measured seconds per epoch for ``arm``, from ``train_history.csv``.

    A measured rate from the run this sweep is auditing beats a guess, and the caller is
    told which it got. It is still the rate of the DEVICE that produced that file; a Colab
    tier with different silicon will differ, which is what ``--secs-per-epoch`` is for.
    """
    p = Path(history_csv)
    if p.exists():
        h = pd.read_csv(p)
        g = h[h["arm"] == arm]
        if len(g):
            return float(g["secs"].median()), f"median of {len(g)} measured epochs of {arm}"
    return FALLBACK_SECS_PER_EPOCH, "fallback constant (no measured history found)"


def cell_hours(cell: SweepCell, secs_per_epoch: float, *, base_px: int = 512) -> float:
    """Projected GPU-hours for one cell. The 224 px arm is scaled by the pixel ratio."""
    scale = (float(cell.input_px) / float(base_px)) ** 2
    return len(cell.seeds) * cell.n_epochs * secs_per_epoch * scale / 3600.0


def describe_grid(cells: list[SweepCell], secs_per_epoch: float, label: str) -> list[str]:
    """The dry-run block for one stage: every cell, its seeds, epochs and projected cost."""
    L = [f"{label}: {len(cells)} configuration(s)"]
    tot_runs = tot_epochs = 0
    tot_h = 0.0
    L.append(f"  {'config_id':44s} {'seeds':>5s} {'ep/run':>6s} {'ep_tot':>6s} {'GPU-h':>7s}")
    for c in cells:
        h = cell_hours(c, secs_per_epoch)
        tot_runs += len(c.seeds); tot_epochs += len(c.seeds) * c.n_epochs; tot_h += h
        L.append(f"  {c.config_id:44s} {len(c.seeds):5d} {c.n_epochs:6d} "
                 f"{len(c.seeds) * c.n_epochs:6d} {h:7.2f}")
    L.append(f"  {'TOTAL':44s} {'':5s} {'':6s} {tot_epochs:6d} {tot_h:7.2f}   "
             f"({tot_runs} training runs)")
    return L


def dry_run(settings: TrainSettings, seeds: list[int], *, secs_per_epoch: float,
            secs_source: str, design: str, log: logging.Logger,
            freeze_epochs: int = SWEEP_FREEZE_EPOCHS, n_epochs: int | None = None,
            top_k: int = STAGE2_TOP_K) -> int:
    """Enumerate both stages and cost them. Touches no data, builds no model."""
    s1 = with_epoch_budget(stage1_grid(seeds, freeze_epochs=freeze_epochs), n_epochs)
    # Stage 2 cannot know the real winners before stage 1 runs, so the dry run costs it
    # with the first ``top_k`` stage-1 cells as stand-ins. The COUNT and the COST are exact
    # whichever cells win; only the config_ids shown would change. ``top_k`` is threaded
    # through from --top-k rather than pinned at the default so that the dry run costs the
    # command the operator is about to type, which is the only reason to run it.
    s2_full = with_epoch_budget(stage2_grid(s1[:top_k], seeds, design="full"), n_epochs)
    s2_ofat = with_epoch_budget(stage2_grid(s1[:top_k], seeds, design="ofat"), n_epochs)
    axes = " x ".join(f"{k} {len(v)}" for k, v in FULL_GRID_AXES.items())
    L = ["", "=" * 88,
         f"{MODULE} --dry-run: no data read, no model built, no GPU touched".center(88),
         "=" * 88,
         f"metric              {SWEEP_METRIC} on the {SWEEP_SPLIT} split only "
         f"(no validation pass, no early stopping)",
         f"architecture        {SWEEP_ARCHITECTURE}   arm {SWEEP_ARM}",
         f"seeds available     {seeds}",
         f"full cross          {axes} = {FULL_GRID_CELLS} cells, which is why the sweep is "
         f"staged",
         f"held at production  freeze_encoder_epochs {freeze_epochs} (gradual unfreezing, "
         f"the schedule the A1",
         "                    baselines were trained under), head_lr_mult, weight decay, "
         "augmentation,",
         "                    batch size and the discrete-time grid",
         f"cost model          {secs_per_epoch:.1f} s/epoch at 512 px, {secs_source}",
         "                    the 224 px arm is scaled by (224/512)^2 = "
         f"{(224 / 512) ** 2:.3f}",
         f"epoch budget        stage 1 {s1[0].n_epochs}, stage 2 {s2_full[0].n_epochs}"
         + ("  (--epochs given)" if n_epochs is not None else "  (stage defaults)"),
         "                    the A1 rows ran "
         + ", ".join(f"{k} {v}" for k, v in A1_EPOCHS_RUN.items())
         + " with early stopping on",
         "                    validation NLL; a sweep cell has no validation pass and so "
         "cannot stop early",
         ""]
    L += describe_grid(s1, secs_per_epoch, "STAGE 1 (screen)")
    L += ["",
          f"  axes: encoder_lr {list(STAGE1_ENCODER_LRS)} x llrd "
          f"{['none' if d is None else d for d in STAGE1_LLRD]}",
          f"  fixed: drop_path {STAGE1_DROP_PATH}, warmup {STAGE1_WARMUP}, "
          f"input {STAGE1_INPUT_PX} px, freeze {freeze_epochs} epoch(s), "
          f"{s1[0].n_epochs} epochs, {STAGE1_N_SEEDS} seed", ""]
    L += describe_grid(s2_full, secs_per_epoch,
                       f"STAGE 2 (confirm, --design full; best {top_k} of stage 1 "
                       f"stood in for by the first {top_k})")
    L += ["",
          f"  axes: warmup {list(STAGE2_WARMUP)} x drop_path {list(STAGE2_DROP_PATH)} x "
          f"input_px {list(STAGE2_INPUT_PX)}",
          f"  fixed: {s2_full[0].n_epochs} epochs, {STAGE2_N_SEEDS} seeds, freeze "
          f"{freeze_epochs} epoch(s) inherited from the stage-1 cell", ""]
    L += describe_grid(s2_ofat, secs_per_epoch, "STAGE 2 (confirm, --design ofat)")
    h1 = sum(cell_hours(c, secs_per_epoch) for c in s1)
    hf = sum(cell_hours(c, secs_per_epoch) for c in s2_full)
    ho = sum(cell_hours(c, secs_per_epoch) for c in s2_ofat)
    L += ["", "-" * 88,
          f"  stage 1                     {len(s1):3d} cells   "
          f"{sum(len(c.seeds) * c.n_epochs for c in s1):5d} epochs   {h1:6.2f} GPU-h",
          f"  stage 2 --design full       {len(s2_full):3d} cells   "
          f"{sum(len(c.seeds) * c.n_epochs for c in s2_full):5d} epochs   {hf:6.2f} GPU-h",
          f"  stage 2 --design ofat       {len(s2_ofat):3d} cells   "
          f"{sum(len(c.seeds) * c.n_epochs for c in s2_ofat):5d} epochs   {ho:6.2f} GPU-h",
          f"  TOTAL with --design {design:4s}    "
          f"{len(s1) + len(s2_full if design == 'full' else s2_ofat):3d} cells   "
          f"{sum(len(c.seeds) * c.n_epochs for c in s1) + sum(len(c.seeds) * c.n_epochs for c in (s2_full if design == 'full' else s2_ofat)):5d} epochs   "
          f"{h1 + (hf if design == 'full' else ho):6.2f} GPU-h",
          "-" * 88,
          "  These are projections from a recorded per-epoch rate, not measurements.",
          "  Run `python -m src.train_model --time-steps 20 --arms " + SWEEP_ARM +
          "` on the",
          "  target machine first if the number has to be right.",
          "=" * 88, ""]
    for line in L:
        log.info("%s", line)
    return 0


# =========================================================================== #
# 8. CLI                                                                       #
# =========================================================================== #
def select_best(summary_csv: Path, k: int = STAGE2_TOP_K) -> list[SweepCell]:
    """The ``k`` Stage-1 cells with the lowest mean-of-per-seed-minimum training NLL.

    ``freeze_epochs`` is read back off the summary, never re-defaulted, so stage 2 confirms
    the configuration stage 1 actually screened even if the file came from a Colab session
    that moved the schedule deliberately.
    """
    p = Path(summary_csv)
    assert p.exists(), (
        f"stage 2 needs {p}, which stage 1 writes. Run `--stage 1` first, or point "
        f"--stage1-summary at the file the Colab run brought back.")
    df = pd.read_csv(p)
    assert "freeze_epochs" in df.columns, (
        f"REFUSED: {p} has no freeze_epochs column, so it predates the gradual-unfreeze "
        f"contract and its cells were trained with the backbone thawed from epoch 0 while "
        f"the A1 rows beside them were not. Re-run stage 1; do not confirm a grid whose "
        f"schedule is unknown.")
    df = df[df["stage"] == 1].sort_values("mean_min_train_nll")
    assert len(df) >= k, f"{p} carries {len(df)} stage-1 configs; need at least {k}"
    out = []
    for _, r in df.head(int(k)).iterrows():
        llrd = None if str(r["llrd"]) in ("none", "nan", "") else float(r["llrd"])
        out.append(SweepCell(stage=1, encoder_lr=float(r["encoder_lr"]), llrd=llrd,
                             warmup=int(r["warmup"]), drop_path=float(r["drop_path"]),
                             input_px=int(r["input_px"]),
                             freeze_epochs=int(r["freeze_epochs"]),
                             n_epochs=int(r["n_epochs"]),
                             seeds=tuple(json.loads(str(r["seeds"])))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config/feasibility.yaml")
    ap.add_argument("--stage", choices=["1", "2"], default="1",
                    help="1 screens the 12-cell grid; 2 confirms the best cells")
    ap.add_argument("--design", choices=["full", "ofat"], default="full",
                    help="stage 2 only: the full cross, or one factor at a time")
    ap.add_argument("--arm", default=SWEEP_ARM,
                    help="the ConvNeXt arm to sweep (model_image.local.arms key)")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default: config)")
    ap.add_argument("--top-k", type=int, default=STAGE2_TOP_K,
                    help="how many stage-1 configs stage 2 confirms")
    ap.add_argument("--out-dir", default=None,
                    help="where the sweep CSVs go (default: paths.tables_dir)")
    ap.add_argument("--stage1-summary", default=None,
                    help="stage-2 input; default is the stage-1 summary in --out-dir")
    ap.add_argument("--secs-per-epoch", type=float, default=None,
                    help="--dry-run cost model; default is the measured median for this arm")
    ap.add_argument("--freeze-encoder-epochs", type=int, default=None,
                    help="DELIBERATELY move the gradual-unfreeze schedule off the "
                         "production value the A1 baselines were trained under. Cells run "
                         "this way are NOT like-for-like with the A1 rows in the same "
                         "summary; every row records the value it ran under and every "
                         "config_id ends _fr<n>. Omit it to keep the comparison clean.")
    ap.add_argument("--epochs", type=int, default=None,
                    help="epochs per seed for every cell of this run, replacing the stage "
                         "default (stage 1: %d, stage 2: %d). The A1 rows the summary "
                         "prints alongside stopped at %d and %d epochs on validation NLL, "
                         "and a sweep cell has no validation pass to stop on, so the "
                         "stage-2 default gives it more than twice their descent budget. "
                         "Every row and every summary records the value it ran under."
                         % (STAGE1_EPOCHS, STAGE2_EPOCHS,
                            A1_EPOCHS_RUN["r1_densenet_frontal"],
                            A1_EPOCHS_RUN["m2_frontal"]))
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="enumerate the grid and cost it; read no data, build no model")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else cfg.path(cfg["paths"]["tables_dir"])
    log = setup_logging(cfg.path(cfg["paths"]["run_log"]))

    # TrainSettings is pure config, so --dry-run reaches it without torch installed.
    settings = TrainSettings(cfg, grad_accum_override=args.grad_accum,
                             num_workers_override=args.num_workers)
    assert_development_shards(cfg, settings)
    seeds = ([int(s) for s in str(args.seeds).split(",")] if args.seeds
             else list(settings.seeds))
    unknown = [s for s in seeds if s not in settings.seeds]
    assert not unknown, (f"seed(s) {unknown} are not in the five pre-specified "
                         f"model_image.local.seeds {settings.seeds}")

    history_csv = cfg.path(cfg["model_image"]["local"]["history_csv"])
    train_arms_json = cfg.path(cfg["paths"]["cohort_dir"]) / "train_arms.json"
    if args.secs_per_epoch is not None:
        secs, src = float(args.secs_per_epoch), "given on the command line"
    else:
        secs, src = measured_secs_per_epoch(history_csv, args.arm)

    # The unfreeze schedule is settled BEFORE anything else, because it is the one axis
    # that has to match the runs the sweep is compared against rather than be explored.
    freeze_epochs = assert_freeze_matches_baselines(
        (settings.freeze_encoder_epochs if args.freeze_encoder_epochs is None
         else int(args.freeze_encoder_epochs)),
        settings, train_arms_json=train_arms_json,
        deliberate=(args.freeze_encoder_epochs is not None), log=log)

    if args.dry_run:
        return dry_run(settings, seeds, secs_per_epoch=secs, secs_source=src,
                       design=args.design, log=log, freeze_epochs=freeze_epochs,
                       n_epochs=args.epochs, top_k=int(args.top_k))

    require_torch()
    import torch                                        # noqa: F401  (device resolution)

    spec = arm_spec(settings, args.arm)
    assert spec["arch"] == SWEEP_ARCHITECTURE, (
        f"arm {args.arm!r} declares arch {spec['arch']!r}; {MODULE} sweeps "
        f"{SWEEP_ARCHITECTURE}. r1_densenet_frontal is the ConvNeXt arm despite its key.")
    device, amp = resolve_device(settings.device_preference, settings.amp_devices)
    log.info("device %s | AMP %s | arm %s (%s, views %s) | metric %s on %s only",
             device, amp, args.arm, spec["arch"], spec["views"], SWEEP_METRIC, SWEEP_SPLIT)
    log.info("no checkpoint is written; a sweep cell is throwaway and must not disturb %s",
             settings.ckpt_dir)

    stage = int(args.stage)
    if stage == 1:
        cells = stage1_grid(seeds, freeze_epochs=freeze_epochs)
    else:
        cells = stage2_grid(
            select_best(Path(args.stage1_summary) if args.stage1_summary
                        else out_dir / "convnext_sweep_stage1_summary.csv", k=int(args.top_k)),
            seeds, design=args.design)
    cells = with_epoch_budget(cells, args.epochs)
    log.info("stage %d: %d cell(s), %d run(s), %d epoch(s) total", stage, len(cells),
             sum(len(c.seeds) for c in cells), sum(len(c.seeds) * c.n_epochs for c in cells))
    describe_epoch_budget(cells, log)

    seed_everything(int(cfg["reproducibility"]["random_seed"]))
    data = TrainingData(cfg, settings, log=log)

    rows: list[dict] = []
    sweep_csv = out_dir / f"convnext_sweep_stage{stage}.csv"
    summary_csv = out_dir / f"convnext_sweep_stage{stage}_summary.csv"
    for i, cell in enumerate(cells, 1):
        log.info("=== [%d/%d] %s ===", i, len(cells), cell.config_id)
        rows += run_cell(cell, data=data, spec=spec, settings=settings, device=device,
                         amp=amp, log=log)
        write_sweep(sweep_csv, rows)                    # crash-safe: rewritten every cell
        summary = pd.concat(
            [summarize(rows, cells),
             a1_baselines(history_csv, train_arms_json=train_arms_json)],
            ignore_index=True)
        assert_not_frozen_artifact(summary_csv, what=MODULE)
        assert summary_csv.name.startswith(SWEEP_BASENAME_PREFIX)
        summary.to_csv(summary_csv, index=False)

    L = []; A = L.append
    A(""); A("=" * 88)
    A(f"{MODULE}: stage {stage} complete, {len(cells)} configuration(s)".center(88))
    A("=" * 88)
    final = summarize(rows, cells)
    for _, r in final.iterrows():
        A(f"  {r['config_id']:44s} mean-of-per-seed-min train NLL {r['mean_min_train_nll']:.6f} "
          f"({r['pct_fall_from_base']:+.2f}% vs base {r['train_nll_base']:.6f})")
    for _, r in a1_baselines(history_csv, train_arms_json=train_arms_json).iterrows():
        A(f"  {r['config_id']:44s} mean-of-per-seed-min train NLL {r['mean_min_train_nll']:.6f} "
          f"  [{r['source']}]")
    A(f"  rows      {sweep_csv}")
    A(f"  summary   {summary_csv}")
    A(f"  every cell above ran with freeze_encoder_epochs = {freeze_epochs}, the schedule "
      f"the A1 rows were trained under")
    # Precise provenance, because this block goes into a tracked run log. An earlier
    # version put the sealed split and the validation split in one sentence and said
    # neither was read. That was true of the first and false of the second: TrainingData
    # materialises every development shard, val included. The two claims are separated
    # below, and the val one says materialised-but-never-scored, which is what holds.
    A(f"  the {SEALED_SPLIT} split was NOT READ: no {SEALED_SPLIT}-* shard is opened, no "
      f"{SEALED_SPLIT} row is decoded, and the")
    A(f"            sealed path is not implemented in this module")
    A(f"  the {DEV_SPLITS[1]} shards WERE MATERIALISED, because "
      f"src.train_model.TrainingData loops")
    A(f"            DEV_SPLITS = {list(DEV_SPLITS)} on the way in, but no {DEV_SPLITS[1]} "
      f"row was SCORED: this module")
    A(f"            builds only the {SWEEP_SPLIT} dataset, runs no validation pass and no "
      f"early stopping,")
    A(f"            and every cell above is selected on {SWEEP_METRIC} alone")
    A("=" * 88)
    for line in L:
        log.info("%s", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
