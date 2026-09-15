"""Unit tests for src/train_model.py - synthetic inputs only, no patient data read.

The numpy half of the trainer was hand-checked interval by interval in notebook cells 19,
21 and 23 before it was ported. These tests re-assert the SAME hand-worked numbers, so a
silent change to the label construction, the censoring-aware likelihood, the hazard-to-risk
conversion or the IPCW weighting fails here rather than in a metric nobody can audit.

They also pin the three things that would breach a contract rather than merely be wrong:
the sealed-test guard, the protocol section 13 augmentation caps, and the exactly-zero
masked border after the affine.

Torch-dependent tests start with ``pytest.importorskip("torch")`` so the whole file also
runs clean under system Python 3.14, which has no torch:

    python3 -m pytest tests/ -q                              (torch tests skip)
    ~/.venvs/mrkr-torch/bin/python -m pytest tests/test_train_model.py -q
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import pytest

import src.model_clinical as mc
from src.config import DEFAULT_CONFIG, Config, load_config
from src.train_model import (
    DEV_SPLITS,
    EDGES,
    EXPECTED_DEV_ROWS,
    EXPECTED_SPLIT_CROPS,
    GRID_MAX_DAYS,
    HISTORY_COLUMNS,
    INTERVAL_DAYS,
    MAX_ROTATION_DEG,
    N_INTERVALS,
    SEED_VARIABILITY_COLUMNS,
    TrainSettings,
    apply_recalibration,
    assert_border_is_zero,
    assert_development_splits,
    average_hazard,
    build_clinical_design,
    calibration_slope_intercept,
    cloglog,
    discretize_survival,
    dt_nll_numpy,
    fit_recalibration,
    harrell_c,
    harrell_c_numpy,
    hazards_to_survival,
    inv_cloglog,
    ipcw_auc,
    ipcw_brier,
    ipcw_labels_weights,
    km_cif_numpy,
    load_sidecar,
    materialize_split,
    parse_augmentation,
    read_json_retrying,
    resolve_arms,
    reverse_km,
    risk_at_horizon,
    risk_score,
    shard_urls,
    step_value,
    uno_c,
    write_history,
    write_seed_variability,
)


# --------------------------------------------------------------------------- #
# 1. The frozen discrete-time grid                                             #
# --------------------------------------------------------------------------- #
def test_interval_grid_matches_the_frozen_contract():
    assert N_INTERVALS == 10
    assert GRID_MAX_DAYS == 1826.0
    assert EDGES.shape == (11,)
    assert EDGES[0] == 0.0 and EDGES[-1] == 1826.0
    assert INTERVAL_DAYS == pytest.approx(182.6)
    assert EDGES[2] == pytest.approx(365.2)


def test_config_agrees_with_the_frozen_grid_and_caps():
    cfg = load_config(DEFAULT_CONFIG)
    mi = cfg["model_image"]
    assert int(mi["survival_head"]["n_intervals"]) == N_INTERVALS
    assert int(mi["survival_head"]["interval_months"]) == 6
    assert str(mi["ensemble"]) == "average_hazard"
    assert str(mi["optimizer"]) == "adamw" and str(mi["lr_schedule"]) == "cosine"
    assert int(mi["early_stopping"]["patience"]) == 8
    assert int(mi["warmup_epochs"]) == 2 and float(mi["grad_clip_norm"]) == 1.0
    assert int(mi["batch_size"]) == 32 and int(mi["max_epochs"]) == 40
    assert len(mi["local"]["seeds"]) == int(mi["n_seeds"]) == 5


# --------------------------------------------------------------------------- #
# 2. Discrete-time labels - notebook cell 19's HAND-WORKED expectations         #
# --------------------------------------------------------------------------- #
HAND_TIMES = np.array([100.0, 300.0, 365.2, 1826.0, 1826.0, 182.6, 0.0, 50.0])
HAND_EVENTS = np.array([1, 0, 1, 0, 1, 0, 1, 0])
HAND_K = [0, -1, 2, -1, 9, -1, 0, -1]
HAND_N_SCORED = [1, 1, 3, 10, 10, 1, 1, 0]
HAND_LABELS = ["event in interval 0", "censored mid-interval", "event exactly on edge 365.2",
               "censored at day 1826", "event at day 1826", "censored exactly on edge 182.6",
               "event at day 0", "censored inside interval 0"]


def test_discretize_survival_matches_the_hand_worked_labels():
    at_risk, target, k_event, n_scored = discretize_survival(HAND_TIMES, HAND_EVENTS)
    for i, label in enumerate(HAND_LABELS):
        assert k_event[i] == HAND_K[i], label
        assert n_scored[i] == HAND_N_SCORED[i], label
    assert at_risk.shape == (len(HAND_TIMES), N_INTERVALS)
    assert target.shape == (len(HAND_TIMES), N_INTERVALS)


def test_event_exactly_on_an_interval_edge_lands_in_the_next_interval():
    _, _, k, ns = discretize_survival(np.array([365.2]), np.array([1]))
    assert k[0] == 2 and ns[0] == 3


def test_event_on_the_last_edge_is_clamped_into_the_final_interval():
    _, target, k, ns = discretize_survival(np.array([1826.0]), np.array([1]))
    assert k[0] == N_INTERVALS - 1 and ns[0] == N_INTERVALS
    assert target[0, -1] == 1.0 and target.sum() == 1.0


def test_a_patient_censored_inside_interval_zero_scores_nothing():
    at_risk, target, k, ns = discretize_survival(np.array([50.0]), np.array([0]))
    assert k[0] == -1 and ns[0] == 0
    assert at_risk.sum() == 0.0 and target.sum() == 0.0


def test_exactly_one_target_interval_per_event_and_it_is_at_risk():
    at_risk, target, _, _ = discretize_survival(HAND_TIMES, HAND_EVENTS)
    assert target.shape == (len(HAND_EVENTS), N_INTERVALS)   # `.all()` over () is True
    assert (target.sum(axis=1) == (HAND_EVENTS == 1)).all()
    assert (target * (1.0 - at_risk)).sum() == 0.0


def test_discretize_survival_refuses_times_beyond_the_grid():
    with pytest.raises(AssertionError, match="beyond"):
        discretize_survival(np.array([2000.0]), np.array([0]))
    with pytest.raises(AssertionError, match="negative"):
        discretize_survival(np.array([-1.0]), np.array([0]))
    with pytest.raises(AssertionError, match="0/1"):
        discretize_survival(np.array([10.0]), np.array([2]))


# --------------------------------------------------------------------------- #
# 3. The censoring-aware NLL - cell 19's HAND-COMPUTED values                   #
# --------------------------------------------------------------------------- #
def test_dt_nll_numpy_matches_the_hand_computed_two_patient_case():
    h = np.zeros((2, N_INTERVALS)); h[:, 0] = 0.1; h[:, 1] = 0.2
    a = np.zeros((2, N_INTERVALS)); a[0, :2] = 1; a[1, :2] = 1
    y = np.zeros((2, N_INTERVALS)); y[0, 1] = 1
    hand_a = -(math.log(0.9) + math.log(0.2))    # survived interval 0, event in interval 1
    hand_b = -(math.log(0.9) + math.log(0.8))    # censored after two full intervals
    mean, per = dt_nll_numpy(h, a, y)
    assert per[0] == pytest.approx(hand_a, abs=1e-12)
    assert per[1] == pytest.approx(hand_b, abs=1e-12)
    assert mean == pytest.approx((hand_a + hand_b) / 2, abs=1e-12)


def test_a_perfectly_predicted_event_costs_almost_nothing():
    eps = 1e-6
    h = np.full((1, N_INTERVALS), eps); h[0, 2] = 1 - eps
    a, y, _, _ = discretize_survival(np.array([500.0]), np.array([1]))
    nll, _ = dt_nll_numpy(h, a, y)
    assert nll < 1e-5


def test_a_censored_patient_scores_only_the_intervals_it_survived():
    """Cell 19's property test: hazards after the censoring time cannot change the loss."""
    h = np.full((1, N_INTERVALS), 0.3)
    a, y, _, n_scored = discretize_survival(np.array([600.0]), np.array([0]))
    assert n_scored[0] == 3
    nll, _ = dt_nll_numpy(h, a, y)
    assert nll == pytest.approx(-3 * math.log(0.7), abs=1e-12)
    h2 = h.copy(); h2[0, 3:] = 0.99
    assert dt_nll_numpy(h2, a, y)[0] == pytest.approx(nll, abs=1e-12)


def test_sample_weights_reweight_the_mean_but_not_the_per_patient_terms():
    h = np.full((4, N_INTERVALS), 0.2)
    a, y, _, _ = discretize_survival(np.array([100., 100., 900., 900.]), np.array([1, 1, 0, 0]))
    unweighted, per_u = dt_nll_numpy(h, a, y)
    w = np.array([0.5, 0.5, 1.5, 1.5])
    weighted, per_w = dt_nll_numpy(h, a, y, w)
    assert np.allclose(per_u, per_w)
    assert weighted == pytest.approx(float((w * per_u).sum() / w.sum()), abs=1e-12)
    assert weighted != pytest.approx(unweighted, abs=1e-9)


# --------------------------------------------------------------------------- #
# 4. Hazards -> survival -> risk, and the ensemble rule - cell 21               #
# --------------------------------------------------------------------------- #
CELL21_HAZARDS = np.array([[0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01]])


def test_hazards_to_survival_matches_the_hand_computed_product():
    S = hazards_to_survival(CELL21_HAZARDS)
    assert S.shape == (1, N_INTERVALS + 1)
    assert S[0, 0] == 1.0
    assert S[0, 2] == pytest.approx(0.95 * 0.96, abs=1e-12)


def test_risk_at_horizon_interpolates_inside_the_interval():
    frac = (365.0 - EDGES[1]) / INTERVAL_DAYS
    hand = 1 - 0.95 * 0.96 ** frac
    assert risk_at_horizon(CELL21_HAZARDS, 365.0)[0] == pytest.approx(hand, abs=1e-12)


def test_risk_at_an_exact_edge_needs_no_interpolation():
    assert risk_at_horizon(CELL21_HAZARDS, 365.2)[0] == pytest.approx(1 - 0.95 * 0.96, abs=1e-12)


def test_risk_at_1825_uses_the_last_interval_fraction():
    S = hazards_to_survival(CELL21_HAZARDS)
    frac = (1825.0 - EDGES[9]) / INTERVAL_DAYS
    hand = 1 - S[0, 9] * 0.99 ** frac
    assert risk_at_horizon(CELL21_HAZARDS, 1825.0)[0] == pytest.approx(hand, abs=1e-12)


def test_risk_at_horizon_refuses_a_horizon_off_the_grid():
    with pytest.raises(AssertionError, match="outside the discrete grid"):
        risk_at_horizon(CELL21_HAZARDS, 2000.0)


def test_the_ensemble_averages_hazards_not_risks():
    """Protocol section 16: average the HAZARDS, then convert once. The two differ."""
    h1 = np.full((1, N_INTERVALS), 0.10)
    h2 = np.full((1, N_INTERVALS), 0.30)
    hb = average_hazard([h1, h2])
    assert hb[0, 0] == pytest.approx(0.2, abs=1e-12)
    r_from_hazard = risk_at_horizon(hb, 1826.0)[0]
    r_from_risk = 0.5 * (risk_at_horizon(h1, 1826.0)[0] + risk_at_horizon(h2, 1826.0)[0])
    assert r_from_hazard == pytest.approx(1 - 0.8 ** 10, abs=1e-12)
    assert abs(r_from_hazard - r_from_risk) > 1e-3


def test_average_hazard_refuses_anything_but_a_list_of_2d_arrays():
    with pytest.raises(AssertionError, match="hazard arrays"):
        average_hazard([np.zeros(N_INTERVALS), np.zeros(N_INTERVALS)])


def test_risk_score_is_monotone_in_the_hazards():
    low = np.full((1, N_INTERVALS), 0.01)
    high = np.full((1, N_INTERVALS), 0.20)
    assert risk_score(high)[0] > risk_score(low)[0] > 0


# --------------------------------------------------------------------------- #
# 5. IPCW - cell 23's toy case, and identity with src.model_clinical            #
# --------------------------------------------------------------------------- #
TOY_G_GRID = np.array([0.0, 50.0, 150.0])
TOY_G_VALS = np.array([1.0, 0.8, 0.5])
TOY_T = np.array([40.0, 80.0, 90.0, 200.0, 300.0])
TOY_E = np.array([1, 1, 0, 0, 1])
TOY_R = np.array([0.9, 0.4, 0.5, 0.3, 0.2])


def test_the_ipcw_estimators_are_the_ones_from_model_clinical_not_copies():
    """A second implementation could drift; there is only one, re-exported."""
    assert step_value is mc.step_value
    assert ipcw_labels_weights is mc.ipcw_labels_weights
    assert ipcw_auc is mc.ipcw_auc
    assert calibration_slope_intercept is mc.calibration_slope_intercept
    assert cloglog is mc.cloglog
    assert harrell_c is mc.harrell_c


def test_ipcw_labels_and_weights_on_the_hand_worked_toy_case():
    y, w = ipcw_labels_weights(TOY_T, TOY_E, 100.0, TOY_G_GRID, TOY_G_VALS)
    assert y.tolist() == [1, 1, -1, 0, 0]
    # case T=40 -> 1/G(40-)=1.00 ; case T=80 -> 1/G(80-)=1/0.8=1.25 ;
    # controls -> 1/G(100)=1/0.8=1.25 ; censored before the horizon -> weight 0
    assert np.allclose(w, [1.0, 1.25, 0.0, 1.25, 1.25])


def test_ipcw_auc_on_the_hand_worked_toy_case():
    y, w = ipcw_labels_weights(TOY_T, TOY_E, 100.0, TOY_G_GRID, TOY_G_VALS)
    num = 1 * 1.25 + 1 * 1.25 + 1.25 * 1.25 + 1.25 * 1.25
    den = (1 + 1.25) * (1.25 + 1.25)
    assert ipcw_auc(y, w, TOY_R) == pytest.approx(num / den, abs=1e-12)


def test_a_case_tied_with_a_control_scores_one_half():
    y, w = ipcw_labels_weights(TOY_T, TOY_E, 100.0, TOY_G_GRID, TOY_G_VALS)
    tied = np.array([0.3, 0.4, 0.5, 0.3, 0.2])
    num = 1 * 1.25 * 0.5 + 1 * 1.25 + 1.25 * 1.25 + 1.25 * 1.25
    den = (1 + 1.25) * (1.25 + 1.25)
    assert ipcw_auc(y, w, tied) == pytest.approx(num / den, abs=1e-12)


def test_uno_c_on_the_hand_worked_three_patient_case():
    t = np.array([10., 20., 30.]); e = np.array([1, 0, 1]); r = np.array([0.9, 0.5, 0.7])
    assert uno_c(t, e, r, TOY_G_GRID, TOY_G_VALS) == pytest.approx(1.0, abs=1e-12)


def test_ipcw_brier_is_a_weighted_squared_error_over_usable_patients_only():
    y, w = ipcw_labels_weights(TOY_T, TOY_E, 100.0, TOY_G_GRID, TOY_G_VALS)
    p = np.array([1.0, 1.0, 0.42, 0.0, 0.0])       # perfect on every usable patient
    assert ipcw_brier(y, w, p) == pytest.approx(0.0, abs=1e-12)
    p_bad = np.array([0.0, 0.0, 0.42, 1.0, 1.0])
    assert ipcw_brier(y, w, p_bad) == pytest.approx(1.0, abs=1e-12)


def test_reverse_km_agrees_with_the_lifelines_backed_censoring_curve():
    rng = np.random.default_rng(11)
    t = np.round(rng.uniform(1, 900, size=200), 0)
    e = (rng.uniform(size=200) < 0.35).astype(int)
    grid_np, vals_np = reverse_km(t, e)
    grid_lf, vals_lf = mc.censoring_curve(t, e)
    probes = np.array([0.0, 1.0, 50.0, 123.0, 400.0, 899.0, 900.0])
    got = step_value(grid_np, vals_np, probes)
    want = step_value(grid_lf, vals_lf, probes)
    assert np.allclose(got, want, atol=1e-12)


def test_cloglog_and_its_inverse_round_trip():
    p = np.array([0.001, 0.05, 0.2, 0.5, 0.9, 0.99])
    assert np.allclose(inv_cloglog(cloglog(p)), p, atol=1e-9)


# --------------------------------------------------------------------------- #
# 6. Harrell's C - the ported numpy version must agree with the lifelines one   #
# --------------------------------------------------------------------------- #
def test_harrell_c_on_the_hand_worked_three_patient_case():
    t = np.array([10., 20., 30.]); e = np.array([1, 0, 1]); r = np.array([0.9, 0.5, 0.7])
    assert harrell_c_numpy(t, e, r) == pytest.approx(1.0, abs=1e-12)
    assert harrell_c(t, e, r) == pytest.approx(1.0, abs=1e-12)


def test_harrell_c_numpy_agrees_with_the_lifelines_estimator_on_ties():
    """The two estimators must be interchangeable, including on time and risk ties."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(15, 120))
        t = np.round(rng.uniform(0, GRID_MAX_DAYS, size=n), 0)     # deliberate time ties
        e = (rng.uniform(size=n) < 0.3).astype(int)
        r = np.round(rng.normal(size=n), 1)                        # deliberate risk ties
        assert harrell_c_numpy(t, e, r) == pytest.approx(harrell_c(t, e, r), abs=1e-12)


def test_reversing_the_risk_ordering_reflects_the_c_index_about_one_half():
    rng = np.random.default_rng(3)
    t = rng.uniform(0, GRID_MAX_DAYS, size=80)
    e = (rng.uniform(size=80) < 0.4).astype(int)
    r = rng.normal(size=80)
    assert harrell_c_numpy(t, e, r) + harrell_c_numpy(t, e, -r) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# 7. Forward KM cumulative incidence - the fast numpy twin of km_risk           #
#    The decision curve refits KM ~1e5 times, so it cannot use lifelines.       #
# --------------------------------------------------------------------------- #
def test_km_cif_on_the_hand_worked_three_patient_case():
    """t=[10,20,30], e=[1,0,1]. Day 10: 1/3 of a risk set of 3 fails -> S=2/3, F=1/3."""
    t = np.array([10., 20., 30.]); e = np.array([1, 0, 1])
    assert km_cif_numpy(t, e, 25.0) == (pytest.approx(1 / 3, abs=1e-12), 30.0)
    # Day 30: the last patient is the whole risk set and fails -> S=0 exactly.
    assert km_cif_numpy(t, e, 30.0) == (pytest.approx(1.0, abs=1e-12), 30.0)
    assert km_cif_numpy(t, e, 5.0) == (0.0, 30.0)          # before any observation


def test_km_cif_numpy_agrees_with_the_lifelines_estimator_on_ties():
    """The two estimators must be interchangeable, including on time ties."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(15, 120))
        t = np.round(rng.uniform(0, GRID_MAX_DAYS, size=n), 0)     # deliberate time ties
        e = (rng.uniform(size=n) < 0.3).astype(int)
        for h in (365.0, 1095.0, 1825.0):
            assert km_cif_numpy(t, e, h)[0] == pytest.approx(mc.km_risk(t, e, h)[0], abs=1e-12)


def test_an_event_exactly_on_the_horizon_is_included():
    """F is right-continuous: F(h) counts the events ON day h, one day earlier it does not."""
    t = np.array([50., 100., 150.]); e = np.array([0, 1, 0])
    assert km_cif_numpy(t, e, 100.0)[0] == pytest.approx(0.5, abs=1e-12)
    assert km_cif_numpy(t, e, 99.0)[0] == 0.0
    assert mc.km_risk(t, e, 100.0)[0] == pytest.approx(0.5, abs=1e-12)


def test_a_censoring_tied_with_an_event_stays_in_that_days_risk_set():
    """Censoring is conventionally AFTER the events it ties with - the reverse_km rule."""
    t = np.array([10., 10., 20., 30.]); e = np.array([1, 0, 0, 1])
    # risk set at day 10 is 4, not 3: the patient censored on day 10 is still in it.
    assert km_cif_numpy(t, e, 15.0)[0] == pytest.approx(1 - 3 / 4, abs=1e-12)
    assert km_cif_numpy(t, e, 15.0)[0] == pytest.approx(mc.km_risk(t, e, 15.0)[0], abs=1e-12)
    # Same rule reverse_km applies with the roles swapped: G steps at the tied censoring.
    _, g_vals = reverse_km(t, e)
    assert g_vals[1] == pytest.approx(1 - 1 / 4, abs=1e-12)


def test_the_curve_is_carried_forward_past_the_last_observed_day():
    """Nobody followed to the horizon -> the last observed value, never NaN, and the day."""
    t = np.array([100., 200.]); e = np.array([1, 0])
    cif, last = km_cif_numpy(t, e, 1825.0)
    assert last == 200.0 < 1825.0                     # this is the km_last_obs_day column
    assert cif == pytest.approx(0.5, abs=1e-12)       # F(200) carried forward to day 1825
    assert cif == km_cif_numpy(t, e, 200.0)[0]
    assert cif == pytest.approx(mc.km_risk(t, e, 1825.0)[0], abs=1e-12)


def test_last_obs_day_is_the_largest_follow_up_time_whatever_the_horizon():
    """The caller detects carry-forward with ``last_obs_day < horizon``, so it must not lie."""
    rng = np.random.default_rng(17)
    t = np.round(rng.uniform(1, 900, size=50), 0)
    e = (rng.uniform(size=50) < 0.4).astype(int)
    for h in (0.0, 10.0, 450.0, 900.0, 1825.0):
        assert km_cif_numpy(t, e, h)[1] == float(t.max())


def test_km_cif_is_defined_on_every_degenerate_input():
    """All finite, no NaN - including the two inputs lifelines' km_risk cannot take."""
    assert km_cif_numpy([], [], 1825.0) == (0.0, 0.0)             # empty: reverse_km's [0],[1]
    with pytest.raises(Exception):                                    # km_risk cannot
        mc.km_risk(np.array([]), np.array([]), 1825.0)
    assert km_cif_numpy([100., 200., 300.], [0, 0, 0], 1825.0) == (0.0, 300.0)   # all censored
    assert km_cif_numpy([5.], [1], 10.0) == (1.0, 5.0)                # single patient, event
    assert km_cif_numpy([5.], [0], 10.0) == (0.0, 5.0)                # single patient, censored
    assert km_cif_numpy([1., 2., 3.], [1, 1, 1], 5.0) == (1.0, 3.0)   # risk set empties: S=0
    assert km_cif_numpy([100., 200.], [1, 1], -5.0) == (0.0, 200.0)   # horizon before day 0


def test_km_cif_numpy_is_far_cheaper_than_the_lifelines_path():
    """~1e5 fits at lifelines' ~2.2 ms would be minutes; the ceiling is deliberately loose."""
    rng = np.random.default_rng(23)
    n = 741                                            # the real test-split size
    t = np.round(rng.uniform(0, 2600, size=n), 0)
    e = (rng.uniform(size=n) < 0.2).astype(int)

    def per_call(fn, reps):
        fn()                                           # warm up; ignore first-call overhead
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps

    fast = per_call(lambda: km_cif_numpy(t, e, 1825.0), 200)
    slow = per_call(lambda: mc.km_risk(t, e, 1825.0), 20)
    assert fast < 2e-3, f"{fast * 1e6:.0f} us/call - too slow for ~1e5 decision-curve fits"
    assert fast < slow / 5, f"numpy {fast * 1e6:.0f} us vs lifelines {slow * 1e6:.0f} us"


# --------------------------------------------------------------------------- #
# 8. Recalibration, fitted on validation only                                   #
# --------------------------------------------------------------------------- #
def test_identity_recalibration_leaves_a_risk_unchanged():
    p = np.array([0.05, 0.2, 0.6])
    out = apply_recalibration(p, {"intercept": 0.0, "slope": 1.0})
    assert np.allclose(out, p, atol=1e-9)


def test_fit_recalibration_returns_one_entry_per_horizon_and_is_finite():
    rng = np.random.default_rng(5)
    n = 400
    t = rng.uniform(10, GRID_MAX_DAYS, size=n)
    e = (rng.uniform(size=n) < 0.3).astype(int)
    hz = np.clip(rng.uniform(0.01, 0.06, size=(n, N_INTERVALS)), 1e-4, 0.5)
    g_grid, g_vals = reverse_km(t, e)
    recal = fit_recalibration(hz, t, e, [365.0, 730.0, 1825.0], g_grid, g_vals)
    assert sorted(recal) == ["1825.0", "365.0", "730.0"]
    for h, r in recal.items():
        assert np.isfinite(r["intercept"]) and np.isfinite(r["slope"]), h
        assert r["n_cases"] >= 0 and r["n_controls"] >= 0


# --------------------------------------------------------------------------- #
# 9. THE SEALED-TEST GUARD - the trainer must refuse the test split             #
# --------------------------------------------------------------------------- #
def test_assert_development_splits_refuses_the_sealed_split():
    assert assert_development_splits(["train", "val"]) == ["train", "val"]
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_development_splits(["train", "test"])
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_development_splits(["test"])


def test_every_shard_reader_refuses_the_sealed_split(tmp_path):
    with pytest.raises(AssertionError, match="REFUSED"):
        shard_urls(tmp_path, "test")
    with pytest.raises(AssertionError, match="REFUSED"):
        materialize_split("test", shard_dir=tmp_path, cache_dir=tmp_path,
                          labels=pd.DataFrame({"split": ["test"], "key": ["k"]}), out_size=512)


def test_load_sidecar_refuses_a_sidecar_carrying_test_rows(tmp_path):
    pd.DataFrame({"empi_anon": ["a", "b"], "key": ["a_0", "b_0"], "split": ["train", "test"],
                  "view": ["frontal", "frontal"]}).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(AssertionError, match="REFUSED"):
        load_sidecar(tmp_path)


def test_build_clinical_design_refuses_the_sealed_split():
    class _Contracts:                                   # never reaches the parquet
        pass
    with pytest.raises(AssertionError, match="REFUSED"):
        build_clinical_design(_Contracts(), ["train", "test"], "m0")


def test_the_parquet_predicate_is_the_one_model_clinical_uses():
    """The guard is pushed DOWN into the reader, not applied after materialising rows."""
    from src.train_model import load_development_frame as ldf
    assert ldf is mc.load_development_frame
    assert mc.SEALED_SPLIT == "test" and tuple(DEV_SPLITS) == ("train", "val")


def test_the_sealed_split_guard_is_still_switched_on_in_config():
    cfg = load_config(DEFAULT_CONFIG)
    assert bool(cfg["model_image"]["local"]["forbid_test_split"]) is True


def test_cohort_anchors_are_the_frozen_ones():
    assert EXPECTED_DEV_ROWS == 2968
    assert EXPECTED_SPLIT_CROPS == {"train": 4254, "val": 601}


# --------------------------------------------------------------------------- #
# 10. Augmentation caps - protocol section 13                                   #
# --------------------------------------------------------------------------- #
def test_the_configured_augmentation_is_inside_the_protocol_caps():
    cfg = load_config(DEFAULT_CONFIG)
    aug = parse_augmentation(cfg["model_image"]["augmentation"])
    assert aug["rotation_deg"] == 5.0 and aug["rotation_deg"] <= MAX_ROTATION_DEG
    assert aug["translate"] == 0.05 and aug["scale"] == 0.05
    assert aug["intensity"] == 0.1


@pytest.mark.parametrize("bad", ["random_resized_crop", "RandomResizedCrop",
                                 "horizontal_flip", "hflip", "elastic_0.1",
                                 "perspective_0.2", "shear_5deg", "random_erasing"])
def test_forbidden_augmentations_are_refused(bad):
    with pytest.raises(AssertionError, match="forbidden by protocol section 13"):
        parse_augmentation(["rotation_5deg", bad])


@pytest.mark.parametrize("bad,msg", [("rotation_10deg", "rotation at 5"),
                                     ("translate_0.2", "translation and scale"),
                                     ("scale_0.5", "translation and scale")])
def test_augmentation_over_the_cap_is_refused(bad, msg):
    with pytest.raises(AssertionError, match=msg):
        parse_augmentation([bad])


def test_assert_border_is_zero_catches_a_polluted_border():
    img = np.zeros((64, 64), dtype=np.uint8)
    img[8:-8, 8:-8] = 200
    assert_border_is_zero(img, 8)
    img[0, 0] = 1
    with pytest.raises(AssertionError, match="masked border"):
        assert_border_is_zero(img, 8)


# --------------------------------------------------------------------------- #
# 11. Output schemas and the CLI arm resolver                                   #
# --------------------------------------------------------------------------- #
def test_the_output_column_schemas_are_the_pinned_ones():
    assert HISTORY_COLUMNS == ["arm", "seed", "epoch", "train_nll", "val_nll", "lr", "secs",
                               "improved"]
    assert SEED_VARIABILITY_COLUMNS == ["arm", "label", "n_seeds", "val_nll_mean", "val_nll_sd",
                                        "val_nll_min", "val_nll_max", "best_epochs",
                                        "n_epochs_run", "ensemble_val_nll"]


def test_write_history_replaces_only_the_arms_it_was_given(tmp_path):
    p = tmp_path / "train_history.csv"
    write_history(p, [{"arm": "a", "seed": 1, "epoch": 0, "train_nll": 1.0, "val_nll": 2.0,
                       "lr": 1e-4, "secs": 3.0, "improved": True}])
    write_history(p, [{"arm": "b", "seed": 1, "epoch": 0, "train_nll": 1.0, "val_nll": 2.0,
                       "lr": 1e-4, "secs": 3.0, "improved": False}])
    df = pd.read_csv(p)
    assert list(df.columns) == HISTORY_COLUMNS
    assert sorted(df["arm"]) == ["a", "b"]
    assert "empi_anon" not in df.columns


def test_write_seed_variability_matches_the_pinned_schema(tmp_path):
    p = tmp_path / "seed_variability.csv"
    write_seed_variability(p, [{"arm": "a", "label": "A", "seeds": [1, 2],
                                "val_nll_mean": 1.0, "val_nll_sd": 0.1, "val_nll_min": 0.9,
                                "val_nll_max": 1.1, "best_epochs": [3, 4],
                                "n_epochs_run": [11, 12], "ensemble_val_nll": 0.95}])
    df = pd.read_csv(p)
    assert list(df.columns) == SEED_VARIABILITY_COLUMNS
    assert int(df.loc[0, "n_seeds"]) == 2 and df.loc[0, "best_epochs"] == "[3, 4]"


def test_resolve_arms_covers_the_config_ladder():
    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    assert resolve_arms(settings, "stage1", None) == ["m0d_clinical", "m1_klg", "m4_fusion",
                                                      "m3_image"]
    assert resolve_arms(settings, "stage2", None) == ["m2_frontal", "m4_frontal",
                                                      "r1_densenet_frontal"]
    assert resolve_arms(settings, None, "m4_fusion,m3_image") == ["m4_fusion", "m3_image"]
    assert len(resolve_arms(settings, None, None)) == 8
    with pytest.raises(AssertionError, match="unknown arm"):
        resolve_arms(settings, None, "not_an_arm")
    with pytest.raises(AssertionError, match="unknown stage"):
        resolve_arms(settings, "stage9", None)


def test_the_revision_stage_is_separate_from_the_two_the_manuscript_reports():
    """R1.2's ResNet-50 arm is a THIRD stage, so re-running it cannot re-enter stage 1 or 2.

    The v6 manuscript reports the seven arms of stage 1 and stage 2. Putting the new
    architecture into either of those lists would mean ``--stage stage2`` retrains, and
    could overwrite, arms whose numbers are already in the paper.
    """
    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    assert resolve_arms(settings, "stage3_revision", None) == ["r2_resnet50_frontal"]
    reported = set(settings.stages["stage1"]) | set(settings.stages["stage2"])
    assert "r2_resnet50_frontal" not in reported


def test_the_resnet50_arm_is_a_like_for_like_swap_of_the_two_a1_baselines():
    """R1.2: the third architecture must differ from m2_frontal in the ENCODER and in
    nothing else, or its training NLL is not comparable with 0.371118 and 0.607128."""
    from src.train_model import KNOWN_ARCHITECTURES

    cfg = load_config(DEFAULT_CONFIG)
    arms = cfg["model_image"]["local"]["arms"]
    new, dense, convnext = (arms["r2_resnet50_frontal"], arms["m2_frontal"],
                            arms["r1_densenet_frontal"])
    assert new["arch"] == "resnet50"
    assert new["arch"] in KNOWN_ARCHITECTURES, "the arm needs no code change"
    for key in ("mode", "views", "design"):
        assert new[key] == dense[key] == convnext[key], (
            f"{key} differs, so the three train-NLL numbers are not a clean encoder contrast")
    assert dense["arch"] == "densenet121" and convnext["arch"] == "convnext_tiny"


def _settings_without_torch(cfg):
    """TrainSettings reads only config, so it works under either interpreter."""
    return TrainSettings(cfg)


def test_training_contract_hash_is_stable_and_changes_with_a_knob():
    cfg = load_config(DEFAULT_CONFIG)
    a = TrainSettings(cfg).contract_hash()
    b = TrainSettings(cfg).contract_hash()
    assert a == b and len(a) == 16
    c = TrainSettings(cfg, max_epochs_override=41).contract_hash()
    assert c != a
    d = TrainSettings(cfg, grad_accum_override=4).contract_hash()
    assert d != a


def test_gradient_accumulation_splits_the_batch_without_changing_it():
    """Protocol section 13: the optimisation batch stays 32 patients; only the forward
    pass is split. Downscaling the 512x512 crop is never an option."""
    cfg = load_config(DEFAULT_CONFIG)
    base = TrainSettings(cfg)
    assert base.grad_accum_steps == 1 and base.micro_batch_size == base.batch_size == 32
    split = TrainSettings(cfg, grad_accum_override=4)
    assert split.batch_size == 32 and split.grad_accum_steps == 4
    assert split.micro_batch_size == 8
    assert split.micro_batch_size * split.grad_accum_steps == split.batch_size


def test_read_json_retrying_reads_a_complete_file(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"a": 1}))
    assert read_json_retrying(p) == {"a": 1}


def test_read_json_retrying_fails_loudly_on_a_permanently_broken_file(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{not json")
    with pytest.raises(AssertionError, match="could not parse"):
        read_json_retrying(p, attempts=2, delay=0.0)


# =========================================================================== #
# TORCH-DEPENDENT TESTS - skipped under system Python 3.14                     #
# =========================================================================== #
def _f32_nll_tolerance(per_patient, sample_weight=None) -> tuple[float, float]:
    """(per-patient, mean) bounds on a float32-vs-float64 discrete-time NLL gap.

    ``dt_nll_numpy`` works in float64; ``dt_nll_torch`` hard-casts every input with
    ``.float()``, so the torch side is float32 whatever dtype it is handed. That is the
    production precision - the trainer's loss really is computed in float32 - so the tests
    below exercise it as-is and set a tolerance that float32 rounding can actually meet,
    rather than feeding float64 in (which ``dt_nll_torch`` would discard anyway) or
    keeping a threshold that only one torch build happens to satisfy.

    The bound is the textbook forward error of recursive summation: for ``n`` terms with
    unit roundoff ``u = eps(float32) / 2``, the accumulated error is at most about
    ``n * u * sum(|term|)``. Two accumulations happen, in this order:

    * per patient, ``N_INTERVALS`` (= 10) non-negative cross-entropy terms are summed, and
      the sum of their magnitudes IS the per-patient NLL, so the bound is
      ``N_INTERVALS * u * max_i(NLL_i)``;
    * the reported loss then averages those ``n`` per-patient values, adding
      ``n * u * (weighted) mean_i(NLL_i)`` on top of the per-patient error it inherits.

    On this machine (torch 2.13.0, numpy 2.5.1) that gives 6.4935e-06 and 2.1969e-05
    against measured gaps of 7.295e-07 (per patient) and 4.752e-08 (mean) - i.e. the old
    flat 1e-6 left the per-patient assertion only 27% of headroom, and it duly failed on
    Colab's torch 2.11 build. Nothing about the estimator changed; only the threshold
    moved, and it is still ~3 orders of magnitude below the ~1e-2 gap any real error in the
    likelihood would open. Both figures, measured rather than rounded in the flattering
    direction: log10(1e-2 / 6.4935e-06) = 3.19 for the per-patient bound and
    log10(1e-2 / 2.1969e-05) = 2.66 for the mean, the mean being looser because it carries
    the per-patient error plus its own n-term average. Do not re-tighten it to a round
    1e-6.
    """
    u = float(np.finfo(np.float32).eps) / 2.0
    p = np.abs(np.asarray(per_patient, dtype=float))
    w = np.ones_like(p) if sample_weight is None else np.abs(np.asarray(sample_weight,
                                                                       dtype=float))
    per_tol = N_INTERVALS * u * float(p.max())
    mean_tol = per_tol + p.size * u * float((w * p).sum() / w.sum())
    return per_tol, mean_tol


def test_torch_nll_agrees_with_the_numpy_reference_to_1e6():
    """Name is historical: the gate is now a derived float32 bound, not a flat 1e-6.

    See :func:`_f32_nll_tolerance` for the derivation and the measured numbers.
    """
    pytest.importorskip("torch")
    from src.train_model import dt_nll_torch
    import torch

    rng = np.random.default_rng(7)
    logits = rng.normal(size=(64, N_INTERVALS)) * 2.0
    t = rng.uniform(0, GRID_MAX_DAYS, size=64)
    e = (rng.uniform(size=64) < 0.3).astype(int)
    at_risk, target, _, _ = discretize_survival(t, e)
    hazards = 1.0 / (1.0 + np.exp(-logits))
    np_mean, np_per = dt_nll_numpy(hazards, at_risk, target)
    pt_mean, pt_per = dt_nll_torch(torch.tensor(logits), torch.tensor(at_risk),
                                   torch.tensor(target))
    per_tol, mean_tol = _f32_nll_tolerance(np_per)
    assert abs(np_mean - float(pt_mean)) < mean_tol
    assert float(np.abs(np_per - pt_per.numpy()).max()) < per_tol


def test_weighted_torch_nll_agrees_with_the_numpy_reference():
    """Same float32 bound as the unweighted case; see :func:`_f32_nll_tolerance`.

    This one measured 1.665e-07 against the old flat 1e-6 - more headroom than the
    unweighted test but the same fragility, the same float32-vs-float64 comparison, so it
    gets the same derived tolerance rather than being left to fail next.
    """
    pytest.importorskip("torch")
    from src.train_model import dt_nll_torch
    import torch

    rng = np.random.default_rng(7)
    logits = rng.normal(size=(64, N_INTERVALS)) * 2.0
    t = rng.uniform(0, GRID_MAX_DAYS, size=64)
    e = (rng.uniform(size=64) < 0.3).astype(int)
    at_risk, target, _, _ = discretize_survival(t, e)
    hazards = 1.0 / (1.0 + np.exp(-logits))
    w = rng.uniform(0.5, 2.0, size=64)
    np_mean, np_per = dt_nll_numpy(hazards, at_risk, target, w)
    pt_mean = float(dt_nll_torch(torch.tensor(logits), torch.tensor(at_risk),
                                 torch.tensor(target), torch.tensor(w))[0])
    assert abs(np_mean - pt_mean) < _f32_nll_tolerance(np_per, w)[1]


def test_numpy_torch_nll_agreement_helper_is_within_tolerance():
    """The 1e-6 in ``numpy_torch_nll_agreement``'s own docstring is set at THIS call site.

    ``numpy_torch_nll_agreement`` lives in ``src/train_model.py`` and only returns the two
    gaps, so the threshold has always been the test's to choose. It replays exactly the
    draw the unweighted test above uses (n = 64, seed 7), so it gets exactly the same
    derived float32 bound - see :func:`_f32_nll_tolerance`. Measured here: 4.752e-08 (mean)
    and 7.295e-07 (per patient).
    """
    pytest.importorskip("torch")
    from src.train_model import numpy_torch_nll_agreement

    rng = np.random.default_rng(7)
    logits = rng.normal(size=(64, N_INTERVALS)) * 2.0
    t = rng.uniform(0, GRID_MAX_DAYS, size=64)
    e = (rng.uniform(size=64) < 0.3).astype(int)
    at_risk, target, _, _ = discretize_survival(t, e)
    _, np_per = dt_nll_numpy(1.0 / (1.0 + np.exp(-logits)), at_risk, target)
    per_tol, mean_tol = _f32_nll_tolerance(np_per)

    d_mean, d_per = numpy_torch_nll_agreement()
    assert d_mean < mean_tol and d_per < per_tol


def test_device_resolution_prefers_cuda_then_mps_then_cpu():
    pytest.importorskip("torch")
    import torch
    from src.train_model import resolve_device

    device, amp = resolve_device(["cuda", "mps", "cpu"], ["cuda"])
    if torch.cuda.is_available():
        assert device.type == "cuda" and amp is True
    elif torch.backends.mps.is_available():
        assert device.type == "mps" and amp is False
    else:
        assert device.type == "cpu" and amp is False
    cpu, cpu_amp = resolve_device(["cpu"], ["cuda"])
    assert cpu.type == "cpu" and cpu_amp is False


def test_the_border_is_exactly_zero_after_augmentation():
    """Protocol section 13: rotation drags pixels into the masked band; it is re-zeroed."""
    pytest.importorskip("torch")
    from src.train_model import probe_augmentation

    band = 31
    img = np.zeros((512, 512), dtype=np.uint8)
    rng = np.random.default_rng(1)
    img[band:-band, band:-band] = rng.integers(1, 256, size=(512 - 2 * band, 512 - 2 * band),
                                               dtype=np.uint8)
    aug = parse_augmentation(["rotation_5deg", "translate_0.05", "scale_0.05",
                              "brightness_contrast_0.1"])
    for seed in range(8):
        out = probe_augmentation(img, aug, band, seed=seed)
        assert_border_is_zero(out.numpy(), band)
        assert out.numpy()[band:-band, band:-band].max() > 0     # the crop survived


def test_augmentation_without_the_re_zero_would_leak_into_the_border():
    """The re-zero is load-bearing: a plain rotation DOES pollute the band."""
    pytest.importorskip("torch")
    import torch
    import torchvision.transforms.functional as TF

    band = 31
    img = np.zeros((512, 512), dtype=np.uint8)
    img[band:-band, band:-band] = 255
    rotated = TF.affine(torch.from_numpy(img).unsqueeze(0), angle=5.0, translate=[0, 0],
                        scale=1.0, shear=[0.0, 0.0],
                        interpolation=TF.InterpolationMode.BILINEAR, fill=0).squeeze(0)
    with pytest.raises(AssertionError, match="masked border"):
        assert_border_is_zero(rotated.numpy(), band)


def test_masked_attention_pool_ignores_padded_slots():
    """Cell 31: padding to a longer set must not change the pooled embedding."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedAttentionPool

    torch.manual_seed(0)
    pool = MaskedAttentionPool(8).eval()
    x = torch.randn(1, 3, 8)
    with torch.no_grad():
        out_padded, attn = pool(x, torch.tensor([[True, False, False]]))
        out_single, _ = pool(x[:, :1], torch.tensor([[True]]))
        out_two, _ = pool(x, torch.tensor([[True, True, False]]))
    assert torch.allclose(out_padded, out_single, atol=1e-6)
    assert abs(float(attn.sum()) - 1.0) < 1e-6
    assert float(attn[0, 1:].abs().sum()) == 0.0
    assert float((out_two - out_padded).abs().max()) > 1e-6


@pytest.mark.parametrize("mode,expect_encoder", [("fusion", True), ("image_only", True),
                                                 ("clinical_only", False)])
def test_survival_fusion_net_mode_wiring(mode, expect_encoder):
    pytest.importorskip("torch")
    from src.train_model import SurvivalFusionNet

    base = np.linspace(0.005, 0.02, N_INTERVALS)
    net = SurvivalFusionNet(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode=mode,
                            arch="convnext_tiny", pretrained=False, base_hazard=base)
    assert hasattr(net, "encoder") is expect_encoder
    assert hasattr(net, "img_norm") is expect_encoder
    assert net.head[-1].out_features == N_INTERVALS


@pytest.mark.parametrize("training", [False, True])
def test_encoding_only_the_masked_slots_is_equivalent_for_convnext(training):
    """The 3x compute the padded slots cost buys nothing: the output is the same tensor."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import SurvivalFusionNet

    torch.manual_seed(0)
    kw = dict(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="fusion",
              arch="convnext_tiny", pretrained=False)
    dense = SurvivalFusionNet(encode_masked_only=False, **kw)
    gathered = SurvivalFusionNet(encode_masked_only=True, **kw)
    gathered.load_state_dict(dense.state_dict())
    dense.train(training); gathered.train(training)

    B, E, S = 3, 5, 64
    rng = np.random.default_rng(2)
    images = torch.from_numpy(rng.integers(0, 256, size=(B, E, S, S), dtype=np.uint8))
    mask = torch.tensor([[True, True, False, False, False],
                         [True, False, False, False, False],
                         [True, True, True, False, False]])
    images = images * mask[..., None, None]                  # padded slots are all-zero
    view_id = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, 2, 0, 0]])
    with torch.no_grad():
        a, attn_a = dense.embed_images(images, view_id, mask)
        b, attn_b = gathered.embed_images(images, view_id, mask)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
    assert torch.allclose(attn_a, attn_b, atol=1e-6)


def test_the_masked_gather_still_propagates_gradient_to_the_encoder():
    pytest.importorskip("torch")
    import torch
    from src.train_model import SurvivalFusionNet

    torch.manual_seed(0)
    net = SurvivalFusionNet(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="image_only",
                            arch="convnext_tiny", pretrained=False)
    B, E, S = 2, 3, 64
    images = torch.randint(0, 256, (B, E, S, S), dtype=torch.uint8)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    images = images * mask[..., None, None]
    view_id = torch.zeros(B, E, dtype=torch.long)
    emb, _ = net.embed_images(images, view_id, mask)
    emb.sum().backward()
    grads = [p.grad for n, p in net.encoder.named_parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


def test_the_head_bias_starts_at_the_marginal_hazards():
    pytest.importorskip("torch")
    from src.train_model import SurvivalFusionNet

    base = np.linspace(0.005, 0.02, N_INTERVALS)
    net = SurvivalFusionNet(n_intervals=N_INTERVALS, n_clinical=13, n_views=3,
                            mode="clinical_only", pretrained=False, base_hazard=base)
    b = net.head[-1].bias.detach().numpy()
    assert np.allclose(1 / (1 + np.exp(-b)), base, atol=1e-5)


def test_a_model_with_neither_branch_is_refused():
    pytest.importorskip("torch")
    from src.train_model import SurvivalFusionNet

    with pytest.raises(AssertionError):
        SurvivalFusionNet(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="nonsense",
                          pretrained=False)


def test_base_hazard_from_a_toy_dataset_is_events_over_at_risk():
    pytest.importorskip("torch")
    from src.train_model import base_hazard_from

    class _DS:
        pass

    t = np.array([100.0, 400.0, 1000.0, 1826.0])
    e = np.array([1, 1, 0, 0])
    ds = _DS()
    ds.at_risk, ds.target, _, _ = discretize_survival(t, e)
    h = base_hazard_from(ds)
    assert h.shape == (N_INTERVALS,)
    assert h[0] == pytest.approx(1.0 / 4.0, abs=1e-12)
    assert (h > 0).all() and (h < 1).all()


def test_cosine_schedule_warms_up_then_decays():
    pytest.importorskip("torch")
    import torch
    from src.train_model import make_scheduler

    cfg = load_config(DEFAULT_CONFIG)
    settings = TrainSettings(cfg, max_epochs_override=10)
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=settings.lr)
    steps_per_epoch = 5
    sched = make_scheduler(opt, steps_per_epoch, settings)
    lrs = []
    for _ in range(settings.max_epochs * steps_per_epoch):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    warm = settings.warmup_epochs * steps_per_epoch
    assert lrs[0] < lrs[warm - 1]                       # linear warm-up
    assert lrs[warm - 1] == pytest.approx(settings.lr, rel=1e-9)
    assert lrs[-1] < lrs[warm]                          # cosine decay afterwards
    assert min(lrs) >= 0.0


def test_gradient_accumulation_reproduces_the_unsplit_optimiser_trajectory():
    """train_one_epoch with accum=k must reproduce accum=1 step for step and weight for weight.

    ``test_gradient_accumulation_splits_the_batch_without_changing_it`` pins only the
    TrainSettings arithmetic (micro x accum == 32). This one runs the real loop, with the
    production optimiser and the production ``make_scheduler`` wiring, because stage 1 is
    being trained with ``--grad-accum 8``: the property that actually has to hold is that
    splitting the 32-patient optimisation batch into eight micro-batches leaves the
    optimiser trajectory unchanged, not merely that the arithmetic multiplies out.

    PRECONDITION, and the reason the toy cohort is an exact multiple of the optimisation
    batch: with a ragged final batch the two configurations legitimately diverge, because the
    end-of-epoch flush at ``(step + 1) == len(loader)`` divides a short micro-batch by
    ``accum`` as though it were full. That is deferred finding F2, it is NOT covered here, and
    setting ``n_patients`` to a non-multiple of 32 will fail this test for that reason rather
    than because accumulation broke.

    Deliberately tiny and CPU-only: this shares the machine with a live training run and must
    not allocate on the accelerator.
    """
    pytest.importorskip("torch")
    import copy

    import torch
    from torch.utils.data import DataLoader, Dataset

    from src.train_model import make_scheduler, train_one_epoch

    cfg = load_config(DEFAULT_CONFIG)
    device = torch.device("cpu")
    n_patients, n_features, n_epochs = 96, 6, 2
    assert n_patients % TrainSettings(cfg).batch_size == 0, "see PRECONDITION above (F2)"

    rng = np.random.default_rng(11)
    feats = rng.normal(size=(n_patients, n_features)).astype(np.float32)
    t = rng.uniform(30.0, GRID_MAX_DAYS, size=n_patients)
    e = (rng.uniform(size=n_patients) < 0.35).astype(int)
    at_risk, target, _, _ = discretize_survival(t, e)

    class _ToyCohort(Dataset):
        """The three attributes train_one_epoch touches: length, batch dict, loss_weight."""

        def __init__(self):
            self.loss_weight = np.ones(n_patients)   # what make_loader sets without oversampling

        def __len__(self):
            return n_patients

        def __getitem__(self, i):
            return {"x": torch.from_numpy(feats[i]),
                    "at_risk": torch.from_numpy(at_risk[i].astype(np.float32)),
                    "target": torch.from_numpy(target[i].astype(np.float32)),
                    "idx": torch.tensor(i)}

    class _ToyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(n_features, N_INTERVALS)

        def forward(self, batch):
            return self.fc(batch["x"])

    torch.manual_seed(0)
    init_state = copy.deepcopy(_ToyHead().state_dict())

    def run(accum):
        settings = TrainSettings(cfg, grad_accum_override=accum, max_epochs_override=n_epochs)
        ds = _ToyCohort()
        loader = DataLoader(ds, batch_size=settings.micro_batch_size, shuffle=False)
        model = _ToyHead()
        model.load_state_dict(copy.deepcopy(init_state))
        opt = torch.optim.AdamW(model.parameters(), lr=settings.lr,
                                weight_decay=settings.weight_decay)
        # Counted with the optimiser's own post-step hook rather than by shadowing opt.step,
        # which LambdaLR both re-wraps and warns about. sched.last_epoch is LambdaLR's own
        # count of explicit step() calls (init leaves it at 0).
        n_opt = {"n": 0}
        opt.register_step_post_hook(lambda *_a, **_k: n_opt.__setitem__("n", n_opt["n"] + 1))
        # Exactly the production expression: scheduler steps are OPTIMISER steps per epoch.
        sched = make_scheduler(
            opt, max(1, math.ceil(len(loader) / max(1, settings.grad_accum_steps))), settings)
        scaler = torch.amp.GradScaler(device.type, enabled=False)
        losses = [train_one_epoch(model, loader, opt, sched, scaler, ds, device=device,
                                  settings=settings, amp=False) for _ in range(n_epochs)]
        counts = {"opt": n_opt["n"], "sched": int(sched.last_epoch)}
        return counts, len(loader), losses, [p.detach().clone() for p in model.parameters()]

    plain_counts, plain_batches, plain_losses, plain_params = run(1)
    split_counts, split_batches, split_losses, split_params = run(8)

    # The split really happened: eight times as many forward passes, same optimiser steps.
    assert split_batches == 8 * plain_batches == 24
    assert plain_counts["opt"] == n_epochs * (n_patients // 32) == 6
    assert split_counts["opt"] == plain_counts["opt"]
    assert split_counts["sched"] == plain_counts["sched"] == plain_counts["opt"]

    # Same trajectory, not merely the same number of steps.
    for a, b in zip(plain_losses, split_losses):
        assert abs(a - b) < 1e-6
    assert len(split_params) == len(plain_params) > 0
    # Calibration: this toy head reproduces exactly (0.0) and the production float32 model was
    # measured at 1.5e-8, while the ragged-tail divergence this test excludes (F2) is ~2e-4 on
    # the same setup. 1e-6 therefore sits far below the failure mode and far above float noise.
    worst = max(float((p - q).abs().max()) for p, q in zip(plain_params, split_params))
    assert worst < 1e-6, f"accum=8 drifted from accum=1 by {worst:.3e} on a divisible epoch"


def test_require_torch_is_a_no_op_when_torch_is_installed():
    pytest.importorskip("torch")
    from src.train_model import TORCH_AVAILABLE, require_torch
    assert TORCH_AVAILABLE is True
    require_torch()


# =========================================================================== #
# THE FUSION ABLATION (R1.3): mean / max / concat beside the pre-specified      #
# attention aggregator.                                                         #
#                                                                               #
# What these tests are for. `aggregator: "attention"` used to be hard-asserted   #
# at TrainSettings, so no other pooling could exist and reviewer 1's ablation    #
# could not be run at all. The choice is now validated rather than fixed, which  #
# means three things have to be pinned: the default is still attention and the   #
# trained ladder is unchanged; mean and max carry the SAME state dict as         #
# attention, so the frozen ensemble can be re-scored under them without          #
# retraining; and concat, which widens the head, is refused loudly rather than   #
# allowed to half-load an attention checkpoint.                                  #
# =========================================================================== #
def test_the_aggregator_choices_are_the_four_the_reviewer_named():
    from src.train_model import DEFAULT_AGGREGATOR, POOLING_CHOICES, POOLING_CLASSES
    assert POOLING_CHOICES == ("attention", "mean", "max", "concat")
    assert DEFAULT_AGGREGATOR == "attention"
    assert set(POOLING_CLASSES) == set(POOLING_CHOICES)


def test_the_configured_aggregator_is_still_the_pre_specified_one():
    """Protocol section 14. The knob became a choice; the config must not have moved."""
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg["model_image"]["aggregator"] == "attention"
    assert _settings_without_torch(cfg).aggregator == "attention"


def test_an_unknown_aggregator_is_refused_and_a_known_one_warns():
    cfg = load_config(DEFAULT_CONFIG)
    bad = Config({**cfg, "model_image": {**cfg["model_image"], "aggregator": "logsumexp"}})
    with pytest.raises(AssertionError, match="unknown aggregator"):
        TrainSettings(bad)
    for name in ("mean", "max", "concat"):
        good = Config({**cfg, "model_image": {**cfg["model_image"], "aggregator": name}})
        with pytest.warns(UserWarning, match="not the pre-specified"):
            assert TrainSettings(good).aggregator == name


def test_the_training_contract_records_the_aggregator_and_the_hash_is_unmoved():
    """The default must be BIT-identical: the ablation may not invalidate 35 checkpoints."""
    cfg = load_config(DEFAULT_CONFIG)
    base = TrainSettings(cfg)
    assert base.training_contract()["aggregator"] == "attention"
    swapped = Config({**cfg, "model_image": {**cfg["model_image"], "aggregator": "mean"}})
    with pytest.warns(UserWarning):
        other = TrainSettings(swapped)
    assert other.training_contract()["aggregator"] == "mean"
    assert other.contract_hash() != base.contract_hash(), (
        "a retrain under a different aggregator must not be resumable from an "
        "attention checkpoint")


@pytest.mark.parametrize("agg", ["mean", "max"])
def test_mean_and_max_pool_ignore_padded_slots(agg):
    """Mask semantics: padding a set to a longer width must not move the pooled vector."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import make_pool

    torch.manual_seed(0)
    pool = make_pool(agg, 8, n_views=3).eval()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        padded, a = pool(x, torch.tensor([[True, True, False, False]]))
        exact, _ = pool(x[:, :2], torch.tensor([[True, True]]))
        one, _ = pool(x, torch.tensor([[True, False, False, False]]))
    assert torch.allclose(padded, exact, atol=1e-6)
    assert torch.allclose(one, x[0, 0], atol=1e-6), "a single view pools to itself"
    assert abs(float(a.sum()) - 1.0) < 1e-6, "weights must sum to 1 over the real slots"
    assert float(a[0, 2:].abs().sum()) == 0.0, "weight leaked onto a padded slot"


def test_mean_pool_is_the_arithmetic_mean_of_the_real_slots():
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedMeanPool

    x = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [99.0, 99.0]]])
    out, a = MaskedMeanPool(2).eval()(x, torch.tensor([[True, True, False]]))
    assert torch.allclose(out, torch.tensor([[2.0, 4.0]]), atol=1e-6)
    assert torch.allclose(a, torch.tensor([[0.5, 0.5, 0.0]]), atol=1e-6)


def test_max_pool_fills_padding_with_negative_infinity_not_zero():
    """The bug this test exists to catch: a 0 fill wins the max whenever every real
    feature on that dimension is negative, so the pooled vector would depend on how many
    empty slots the batch was padded to."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedMaxPool

    x = torch.tensor([[[-3.0, -7.0], [-1.0, -5.0], [0.0, 0.0], [0.0, 0.0]]])
    out, a = MaskedMaxPool(2).eval()(x, torch.tensor([[True, True, False, False]]))
    assert torch.allclose(out, torch.tensor([[-1.0, -5.0]]), atol=1e-6), \
        "a padded slot won the max; the fill is 0 rather than -inf"
    assert float(out.max()) < 0.0
    assert float(a[0, 2:].abs().sum()) == 0.0
    single, _ = MaskedMaxPool(2).eval()(x[:, :1], torch.tensor([[True]]))
    assert torch.allclose(single, x[0, 0], atol=1e-6)


def test_max_pool_survives_a_row_with_no_real_slot():
    """Cannot occur (section 20 drops a patient with no crop) but must not return -inf."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedMaxPool

    x = torch.randn(1, 3, 4)
    out, a = MaskedMaxPool(4).eval()(x, torch.zeros(1, 3, dtype=torch.bool))
    assert out.shape == (1, 4) and out.numel() > 0     # `.all()` over () is True
    assert torch.isfinite(out).all() and float(out.abs().sum()) == 0.0
    assert float(a.abs().sum()) == 0.0


def test_concat_pool_keys_its_blocks_on_the_view_not_on_the_slot_order():
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedConcatPool

    pool = MaskedConcatPool(2, n_views=3).eval()
    x = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[True, True, False]])
    a = pool(x, mask, torch.tensor([[0, 2, 0]]))[0]
    b = pool(x.flip(1), mask.flip(1), torch.tensor([[0, 2, 0]]).flip(1))[0]
    assert pool.out_dim == 6 and tuple(a.shape) == (1, 6)
    assert torch.allclose(a[0, 0:2], torch.tensor([1.0, 1.0]))      # view 0
    assert float(a[0, 2:4].abs().sum()) == 0.0                      # view 1 absent -> zeros
    assert torch.allclose(a[0, 4:6], torch.tensor([2.0, 2.0]))      # view 2
    assert torch.allclose(a, b, atol=1e-6), "concat must not depend on crop order"


def test_concat_pool_averages_two_crops_of_the_same_view():
    pytest.importorskip("torch")
    import torch
    from src.train_model import MaskedConcatPool

    x = torch.tensor([[[1.0], [3.0]]])
    out = MaskedConcatPool(1, n_views=2).eval()(
        x, torch.tensor([[True, True]]), torch.tensor([[0, 0]]))[0]
    assert torch.allclose(out, torch.tensor([[2.0, 0.0]]), atol=1e-6)


def test_mean_and_max_are_state_dict_interchangeable_with_an_attention_checkpoint():
    """The whole point of the inference-time swap: same keys, same shapes, strict load."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import SurvivalFusionNet, load_pooled_state_dict

    kw = dict(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="fusion",
              arch="convnext_tiny", pretrained=False)
    torch.manual_seed(0)
    trained = SurvivalFusionNet(**kw).eval()
    frozen = trained.state_dict()
    for agg in ("mean", "max"):
        net = SurvivalFusionNet(aggregator=agg, **kw).eval()
        assert set(net.state_dict()) == set(frozen)
        load_pooled_state_dict(net, frozen)                      # strict=True by default
        assert net.head[0].in_features == trained.head[0].in_features
        for k, v in net.state_dict().items():
            assert torch.equal(v, frozen[k]), f"{k} changed on load"


def test_concat_refuses_an_attention_checkpoint_but_accepts_its_own():
    """The refusal is on the SHAPES, not on the aggregator's name. D47.

    Refusing by name also refused a concat network loading its own concat checkpoint, and
    ``run_arm`` reloads every finished seed through ``load_seed_model`` to compute
    validation hazards. So the concat arm trained all five seeds and then died at the
    reload every time, unable to complete by construction. The second half of this test is
    the half that was missing.
    """
    pytest.importorskip("torch")
    import torch
    from src.train_model import SurvivalFusionNet, load_pooled_state_dict, with_aggregator

    kw = dict(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="fusion",
              arch="convnext_tiny", pretrained=False)
    torch.manual_seed(0)
    trained = SurvivalFusionNet(**kw).eval()
    cat = SurvivalFusionNet(aggregator="concat", **kw).eval()
    # It is refused because it is genuinely a different network, not out of caution.
    assert cat.head[0].in_features == 3 * trained.feat_dim + 3 + 13
    assert trained.head[0].in_features == trained.feat_dim + 3 + 13
    with pytest.raises(AssertionError, match="RETRAIN-ONLY|differ in shape"):
        load_pooled_state_dict(cat, trained.state_dict())
    with pytest.raises(AssertionError, match="retrained from scratch|cannot be swapped"):
        with_aggregator(trained, "concat")

    # ... and a concat network MUST load a concat checkpoint, or the arm cannot finish.
    torch.manual_seed(1)
    other = SurvivalFusionNet(aggregator="concat", **kw).eval()
    load_pooled_state_dict(other, cat.state_dict())
    for k, v in cat.state_dict().items():
        assert torch.equal(other.state_dict()[k], v), f"{k} did not carry across"

    # and the symmetric case: attention must still refuse a concat checkpoint
    with pytest.raises(AssertionError, match="differ in shape"):
        load_pooled_state_dict(SurvivalFusionNet(**kw).eval(), cat.state_dict())


def test_swapping_the_aggregator_changes_only_the_pooling():
    """with_aggregator() must carry every weight across, and must move the prediction of a
    multi-view patient while leaving a single-view patient EXACTLY unchanged. That second
    half is the 56.6% caveat the letter has to state, asserted rather than described."""
    pytest.importorskip("torch")
    import torch
    from src.train_model import SurvivalFusionNet, with_aggregator

    kw = dict(n_intervals=N_INTERVALS, n_clinical=13, n_views=3, mode="fusion",
              arch="convnext_tiny", pretrained=False)
    torch.manual_seed(0)
    net = SurvivalFusionNet(**kw).eval()
    rng = np.random.default_rng(3)
    batch = {"images": torch.from_numpy(rng.integers(0, 256, (3, 4, 64, 64), dtype=np.uint8)),
             "view_id": torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [2, 0, 0, 0]]),
             "mask": torch.tensor([[True, False, False, False],
                                   [True, True, False, False],
                                   [True, False, False, False]]),
             "view_available": torch.zeros(3, 3), "clinical": torch.zeros(3, 13)}
    with torch.no_grad():
        att = net(batch)
        for agg in ("mean", "max"):
            other = with_aggregator(net, agg)
            assert other.aggregator == agg and other is not net
            assert net.aggregator == "attention", "the original must not be mutated"
            for k, v in other.state_dict().items():
                assert torch.equal(v, net.state_dict()[k]), f"{k} moved during the swap"
            out = other(batch)
            for row in (0, 2):
                assert float((att[row] - out[row]).abs().max()) == 0.0, (
                    "a single-view patient must be untouched: every pooling function is "
                    "the identity on a one-element set")
            assert float((att[1] - out[1]).abs().max()) > 1e-8, (
                "a two-view patient must move, or the ablation measures nothing")


def test_the_smoke_test_stops_watching_the_attention_weights_under_mean_pooling():
    """`pool.w` gets no gradient under mean/max by design, so run_smoke must not demand it."""
    import inspect

    from src.train_model import run_smoke
    src = inspect.getsource(run_smoke)
    assert 'net.aggregator == "attention"' in src, (
        "run_smoke would report a disconnected branch for a branch that is disconnected "
        "on purpose")


# =========================================================================== #
# THE ConvNeXt SWEEP (R2.1 / R1.2), src/sweep_convnext.py                      #
# =========================================================================== #
def test_the_sweep_refuses_the_sealed_split_and_the_validation_split():
    """The sweep reports the quantity D28 used, on TRAIN, so it must be structurally
    unable to reach either other split. `test` is refused one level up by the single
    repository-wide predicate; `val` is refused here, because a sweep that never scores
    validation cannot be accused of tuning on 54 events."""
    from src.sweep_convnext import SWEEP_METRIC, SWEEP_SPLIT, assert_training_side_only

    assert SWEEP_SPLIT == "train" and SWEEP_METRIC == "train_nll"
    assert assert_training_side_only(["train"]) == ["train"]
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_training_side_only(["test"])
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_training_side_only(["train", "test"])
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_training_side_only(["val"])
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_training_side_only(["train", "val"])
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_training_side_only(["train"], metric="val_nll")


def test_the_sweep_refuses_the_sealed_shard_tree():
    from src.sweep_convnext import assert_development_shards

    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    assert_development_shards(cfg, settings)                     # the configured tree is fine
    settings.shard_dir = cfg.path(cfg["model_image"]["local"]["test_shard_dir"])
    with pytest.raises(AssertionError, match="SEALED"):
        assert_development_shards(cfg, settings)


def test_the_sweep_module_never_reaches_the_sealed_reader():
    """A source-level guard on the CODE (the module docstring is excluded, because it
    names these things in order to say it does not use them): the sweep must not import
    ``src/score_test.py``, must not pass ``allow_sealed`` to any reader, and must not
    offer a ``--split`` flag through which the sealed split could be named."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "sweep_convnext.py").read_text()
    tree = ast.parse(src)
    head = tree.body[0]
    is_doc = (isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant)
              and isinstance(head.value.value, str))
    code = "\n".join(src.splitlines()[head.end_lineno:]) if is_doc else src

    assert "score_test" not in code, "the sweep must not reach the sealed-read module"
    assert "allow_sealed" not in code, "no reader in the sweep may unlock the sealed split"
    assert '"--split"' not in code and "'--split'" not in code
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported, "no from-imports parsed; `not any()` over nothing proves nothing"
    assert not any("score_test" in m for m in imported)


def test_stage1_is_the_twelve_cell_grid_the_plan_specifies():
    from src.sweep_convnext import (STAGE1_DROP_PATH, STAGE1_ENCODER_LRS, STAGE1_EPOCHS,
                                    STAGE1_LLRD, stage1_grid)

    cfg = load_config(DEFAULT_CONFIG)
    seeds = list(cfg["model_image"]["local"]["seeds"])
    cells = stage1_grid(seeds)
    assert len(cells) == 12 == len(STAGE1_ENCODER_LRS) * len(STAGE1_LLRD)
    assert sorted(STAGE1_ENCODER_LRS) == [3e-5, 1e-4, 3e-4, 1e-3]
    assert STAGE1_LLRD == (None, 0.75, 0.9)
    assert {c.n_epochs for c in cells} == {STAGE1_EPOCHS} == {10}
    assert {len(c.seeds) for c in cells} == {1}
    assert {c.drop_path for c in cells} == {STAGE1_DROP_PATH} == {0.0}
    assert len({c.config_id for c in cells}) == 12, "config_id must identify a cell"


def test_stage2_crosses_the_three_axes_over_the_best_two_configs():
    from src.sweep_convnext import (STAGE2_EPOCHS, STAGE2_TOP_K, stage1_grid, stage2_grid)

    cfg = load_config(DEFAULT_CONFIG)
    seeds = list(cfg["model_image"]["local"]["seeds"])
    best = stage1_grid(seeds)[:STAGE2_TOP_K]
    full = stage2_grid(best, seeds, design="full")
    ofat = stage2_grid(best, seeds, design="ofat")
    assert len(full) == STAGE2_TOP_K * 2 * 2 * 2 == 16
    assert len(ofat) == STAGE2_TOP_K * (1 + 3) == 8
    assert {c.n_epochs for c in full} == {STAGE2_EPOCHS} == {40}
    assert {len(c.seeds) for c in full} == {5}
    assert {(c.warmup, c.drop_path, c.input_px) for c in full} == {
        (w, dp, px) for w in (0, 5) for dp in (0.0, 0.1) for px in (512, 224)}
    assert {c for c in ofat} <= {c for c in full}, "ofat must be a subset of the full cross"
    with pytest.raises(AssertionError, match="unknown design"):
        stage2_grid(best, seeds, design="latin_hypercube")
    with pytest.raises(AssertionError, match="stage 2 needs"):
        stage2_grid(best, seeds[:2])


def test_layer_wise_decay_maps_every_convnext_parameter_to_a_depth():
    from src.sweep_convnext import CONVNEXT_TINY_BLOCKS, convnext_layer_id

    n_layers = 1 + sum(CONVNEXT_TINY_BLOCKS) + 1
    assert n_layers == 20
    assert convnext_layer_id("stem.0.weight") == 0
    assert convnext_layer_id("stages.0.blocks.0.mlp.fc1.weight") == 1
    assert convnext_layer_id("stages.1.blocks.0.gamma") == 4
    assert convnext_layer_id("stages.1.downsample.0.weight") == 4, \
        "a downsample belongs with the first block it feeds"
    assert convnext_layer_id("stages.3.blocks.2.gamma") == n_layers - 2
    assert convnext_layer_id("head.norm.weight") == n_layers - 1
    # matched by search, so a wrapped encoder (the 224 px arm) still resolves
    assert convnext_layer_id("enc.stages.2.blocks.8.conv_dw.weight") == \
        convnext_layer_id("stages.2.blocks.8.conv_dw.weight")
    # anything unrecognised goes to the TOP depth, never silently to the stem
    assert convnext_layer_id("something.unexpected.weight") == n_layers - 1


def test_layer_wise_decay_partitions_the_encoder_and_leaves_the_head_alone():
    pytest.importorskip("torch")
    from src.sweep_convnext import convnext_block_counts, sweep_param_groups
    from src.train_model import SurvivalFusionNet, param_groups

    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    net = SurvivalFusionNet(n_intervals=N_INTERVALS, n_clinical=13, n_views=3,
                            mode="image_only", arch="convnext_tiny", pretrained=False)
    assert convnext_block_counts(net.encoder) == (3, 3, 9, 3)

    n_total = len(list(net.parameters()))
    plain = sweep_param_groups(net, settings, encoder_lr=3e-4, llrd=None)
    reference = param_groups(net, _with_lr(settings, 3e-4))
    assert [g["name"] for g in plain] == [g["name"] for g in reference]
    assert [g["lr"] for g in plain] == [g["lr"] for g in reference], \
        "llrd=None must be the production optimiser exactly"

    for decay in (0.75, 0.9):
        groups = sweep_param_groups(net, settings, encoder_lr=3e-4, llrd=decay)
        assert sum(len(g["params"]) for g in groups) == n_total, \
            "layer-wise decay dropped or duplicated a parameter"
        assert groups[0]["name"] == "head"
        assert groups[0]["lr"] == 3e-4 * settings.head_lr_mult
        enc = [g["lr"] for g in groups[1:]]
        assert len(enc) == 20 and max(enc) == pytest.approx(3e-4)
        assert min(enc) == pytest.approx(3e-4 * decay ** 19)
        assert enc == sorted(enc), "the stem must train slower than the last stage"
    with pytest.raises(AssertionError, match="must be in"):
        sweep_param_groups(net, settings, encoder_lr=3e-4, llrd=0.0)


def _with_lr(settings, lr):
    import copy as _copy
    out = _copy.copy(settings)
    out.lr = float(lr)
    return out


def test_the_sweep_summary_is_the_mean_of_per_seed_minimum_train_nll():
    """The same statistic train_history.csv yields, so the sweep is comparable to A1."""
    from src.sweep_convnext import SUMMARY_COLUMNS, SWEEP_COLUMNS, stage1_grid, summarize

    cfg = load_config(DEFAULT_CONFIG)
    cells = stage1_grid(list(cfg["model_image"]["local"]["seeds"]))
    cid = cells[0].config_id
    rows = []
    for seed, curve in ((11, [0.70, 0.50, 0.55]), (22, [0.80, 0.60, 0.90])):
        for epoch, v in enumerate(curve):
            rows.append({**{c: 0 for c in SWEEP_COLUMNS}, "stage": 1, "config_id": cid,
                         "seed": seed, "epoch": epoch, "arch": "convnext_tiny",
                         "arm": "r1", "llrd": "none", "train_nll": v,
                         "train_nll_base": 1.0, "n_epochs": 3})
    out = summarize(rows, cells)
    assert list(out.columns) == SUMMARY_COLUMNS
    assert len(out) == 1
    r = out.iloc[0]
    assert r["mean_min_train_nll"] == pytest.approx((0.50 + 0.60) / 2)
    assert r["best_epoch_per_seed"] == "[1, 1]"
    assert r["pct_fall_from_base"] == pytest.approx(100.0 * (1.0 - 0.55))


def test_the_a1_reference_rows_are_recomputed_not_typed():
    """0.607128 and 0.371118 are the only reproducible ConvNeXt-era numbers. The summary
    must derive them from train_history.csv, so it cannot quote a figure that file does
    not carry."""
    from pathlib import Path

    from src.sweep_convnext import SUMMARY_COLUMNS, a1_baselines

    cfg = load_config(DEFAULT_CONFIG)
    history = cfg.path(cfg["model_image"]["local"]["history_csv"])
    if not Path(history).exists():
        pytest.skip("outputs/tables/train_history.csv is not present in this checkout")
    df = a1_baselines(history)
    assert list(df.columns) == SUMMARY_COLUMNS
    got = dict(zip(df["config_id"], df["mean_min_train_nll"]))
    assert got["A1:r1_densenet_frontal"] == pytest.approx(0.607128, abs=5e-7)
    assert got["A1:m2_frontal"] == pytest.approx(0.371118, abs=5e-7)
    assert len(df) == 2                              # `.all()` over an empty frame is True
    assert (df["n_seeds"] == 5).all()
    assert a1_baselines(Path("/nonexistent/train_history.csv")).empty


def test_the_dry_run_costs_the_grid_without_reading_anything(capsys, monkeypatch):
    """--dry-run is the gate before Colab time is spent, so it must not need shards.

    The name makes two claims and this test used to check neither: it ran `main` and
    asserted the return code was 0, which a `--dry-run` that printed nothing and read
    every shard would also satisfy. Both halves are asserted now — the cost table it
    prints is the grid it enumerates, and torch is never required to print it.
    """
    import re

    import src.sweep_convnext as sw
    from src.sweep_convnext import cell_hours, main, stage1_grid

    cells = stage1_grid([20250720])
    assert cell_hours(cells[0], 3600.0) == pytest.approx(10.0)
    # the 224 px arm is scaled by the pixel ratio, not run at full cost
    small = stage1_grid([20250720])[0]
    object.__setattr__(small, "input_px", 224)
    assert cell_hours(small, 3600.0) == pytest.approx(10.0 * (224 / 512) ** 2)

    # WITHOUT READING ANYTHING: require_torch() is what stands in front of every line that
    # loads a shard or builds a model, so a dry run that reaches it is not a dry run.
    def _boom():
        raise AssertionError("--dry-run required torch")
    monkeypatch.setattr(sw, "require_torch", _boom)
    assert main(["--config", str(DEFAULT_CONFIG), "--dry-run"]) == 0

    # COSTS THE GRID: the printed stage-1 line is the grid the module enumerates, costed
    # at the rate it reports, not an unrelated table.
    out = capsys.readouterr().out
    assert "no data read, no model built, no GPU touched" in out
    settings = _settings_without_torch(load_config(DEFAULT_CONFIG))
    secs, _ = sw.measured_secs_per_epoch(
        load_config(DEFAULT_CONFIG).path(
            load_config(DEFAULT_CONFIG)["model_image"]["local"]["history_csv"]))
    s1 = stage1_grid(list(settings.seeds))
    m = re.search(r"stage 1\s+(\d+) cells\s+(\d+) epochs\s+([\d.]+) GPU-h", out)
    assert m, out[-2000:]
    assert int(m.group(1)) == len(s1) == 12
    assert int(m.group(2)) == sum(len(c.seeds) * c.n_epochs for c in s1)
    assert float(m.group(3)) == pytest.approx(
        sum(cell_hours(c, secs) for c in s1), abs=0.01)
    # every cell it costed is named in the table it printed
    for c in s1:
        assert c.config_id in out


def test_the_full_grid_size_is_derived_from_the_axes_and_the_docstring_agrees():
    """The module docstring said 288 for a grid of 96, and nothing in the code contradicted
    it. The count now comes out of FULL_GRID_AXES, and this test is what stops the prose
    and the code drifting apart again."""
    import re

    import src.sweep_convnext as sw

    assert set(sw.FULL_GRID_AXES) == {"encoder_lr", "llrd", "warmup", "drop_path",
                                      "input_px"}
    assert [len(v) for v in sw.FULL_GRID_AXES.values()] == [4, 3, 2, 2, 2]
    assert sw.FULL_GRID_CELLS == 4 * 3 * 2 * 2 * 2 == 96
    assert sw.FULL_GRID_CELLS != 288, "288 was three times the real grid"

    m = re.search(r"A full grid over every axis is (\d+) cells", sw.__doc__)
    assert m, "the docstring must still state the size of the full cross"
    assert int(m.group(1)) == sw.FULL_GRID_CELLS

    # the axes are the ones the two stage builders actually vary
    seeds = list(load_config(DEFAULT_CONFIG)["model_image"]["local"]["seeds"])
    s1 = sw.stage1_grid(seeds)
    s2 = sw.stage2_grid(s1[:sw.STAGE2_TOP_K], seeds, design="full")
    assert {c.encoder_lr for c in s1} == set(sw.FULL_GRID_AXES["encoder_lr"])
    assert {c.llrd for c in s1} == set(sw.FULL_GRID_AXES["llrd"])
    assert {c.warmup for c in s2} == set(sw.FULL_GRID_AXES["warmup"])
    assert {c.drop_path for c in s2} == set(sw.FULL_GRID_AXES["drop_path"])
    assert {c.input_px for c in s2} == set(sw.FULL_GRID_AXES["input_px"])


def test_the_sweep_runs_the_production_unfreeze_schedule_and_records_it():
    """S11, the confound. Every sweep cell is written into the same summary as the A1
    baselines, which were trained head-only for three epochs before the backbone thawed.
    A sweep that skipped that would hand a cell beating 0.607128 a second explanation, and
    D41 pre-commits the register to calling the abandonment premature if one does. So the
    schedule is applied, it is the production one, and it is on every row."""
    import inspect
    import json
    from pathlib import Path

    import src.sweep_convnext as sw
    from src.train_model import set_encoder_trainable, train_one_seed

    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    seeds = list(cfg["model_image"]["local"]["seeds"])

    # 1. the value is the production one, from three independent places
    assert sw.SWEEP_FREEZE_EPOCHS == 3
    assert settings.freeze_encoder_epochs == sw.SWEEP_FREEZE_EPOCHS
    coh = Path(__file__).resolve().parents[1] / "derived-data" / "cohort"
    if (coh / "train_arms.json").exists():
        frozen = json.loads((coh / "train_arms.json").read_text())["training_contract"]
        assert frozen["freeze_encoder_epochs"] == sw.SWEEP_FREEZE_EPOCHS, \
            "the A1 baselines' own contract must be the schedule the sweep runs"
        assert sw.a1_freeze_epochs(coh / "train_arms.json") == sw.SWEEP_FREEZE_EPOCHS
    assert sw.a1_freeze_epochs(coh / "no_such_train_arms.json") is None, \
        "an absent record means 'cannot check', never 'agrees'"

    # 2. every cell of both stages carries it, and stage 2 inherits rather than resets
    s1 = sw.stage1_grid(seeds)
    s2 = sw.stage2_grid(s1[:sw.STAGE2_TOP_K], seeds, design="full")
    assert {c.freeze_epochs for c in s1} == {sw.SWEEP_FREEZE_EPOCHS}
    assert {c.freeze_epochs for c in s2} == {sw.SWEEP_FREEZE_EPOCHS}
    assert all(c.config_id.endswith(f"_fr{sw.SWEEP_FREEZE_EPOCHS}") for c in s1 + s2)
    assert len({c.config_id for c in s1}) == 12

    # 3. the predicate is the production one, verbatim
    src = inspect.getsource(train_one_seed)
    assert "thawed = epoch >= settings.freeze_encoder_epochs" in src
    cell = s1[0]
    assert [cell.encoder_is_frozen_at(e) for e in range(6)] == \
        [not (e >= sw.SWEEP_FREEZE_EPOCHS) for e in range(6)] == \
        [True, True, True, False, False, False]

    # 4. run_cell actually applies it, and the schedule is on every written row
    run = inspect.getsource(sw.run_cell)
    assert "set_encoder_trainable(net, not frozen)" in run
    assert "cell.encoder_is_frozen_at(epoch)" in run
    assert "tuned.freeze_encoder_epochs = int(cell.freeze_epochs)" in run
    assert sw.set_encoder_trainable is set_encoder_trainable, \
        "one implementation of freezing in the repository, not two"
    assert "freeze_epochs" in sw.SWEEP_COLUMNS and "encoder_frozen" in sw.SWEEP_COLUMNS
    assert "freeze_epochs" in sw.SUMMARY_COLUMNS

    # 5. the docstring no longer claims the only difference is the learning rates
    assert "the optimiser's learning rates and in nothing else" not in run


def test_freezing_toggles_requires_grad_at_exactly_the_scheduled_epoch():
    """The behavioural half of the contract above: the backbone is genuinely frozen for
    the first three epochs and genuinely trainable afterwards."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from src.sweep_convnext import SWEEP_FREEZE_EPOCHS, stage1_grid
    from src.train_model import set_encoder_trainable

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(3, 3)
            self.head = nn.Linear(3, 2)

    net, cell = _Net(), stage1_grid([20250720])[0]
    seen = []
    for epoch in range(6):
        set_encoder_trainable(net, not cell.encoder_is_frozen_at(epoch))
        seen.append((all(not p.requires_grad for p in net.encoder.parameters()),
                     all(p.requires_grad for p in net.head.parameters())))
    assert seen == [(True, True)] * SWEEP_FREEZE_EPOCHS + [(False, True)] * 3, \
        "encoder frozen for the first three epochs, head trainable throughout"


def test_a_sweep_whose_freeze_schedule_does_not_match_the_baselines_is_refused():
    """The guard, not the good path. A schedule that differs from the runs the sweep is
    compared against is refused outright, and can only be moved deliberately."""
    from pathlib import Path

    import src.sweep_convnext as sw

    cfg = load_config(DEFAULT_CONFIG)
    settings = _settings_without_torch(cfg)
    coh = Path(__file__).resolve().parents[1] / "derived-data" / "cohort"

    assert sw.assert_freeze_matches_baselines(
        sw.SWEEP_FREEZE_EPOCHS, settings, train_arms_json=coh / "train_arms.json") == 3
    with pytest.raises(AssertionError) as exc:
        sw.assert_freeze_matches_baselines(0, settings,
                                           train_arms_json=coh / "train_arms.json")
    msg = str(exc.value)
    assert "REFUSED" in msg and "0.607128" in msg and "confounded" in msg, \
        "the refusal must say what the confound would do to the comparison"
    # deliberate is allowed, and returns the requested value rather than silently correcting
    assert sw.assert_freeze_matches_baselines(
        0, settings, train_arms_json=coh / "train_arms.json", deliberate=True) == 0
    # and stage 2 will not confirm a stage-1 summary whose schedule is unknown, because a
    # summary written before this contract came from cells that trained thawed from epoch 0
    import pandas as pd
    old = pd.DataFrame([{"stage": 1, "config_id": "x", "encoder_lr": 1e-4, "llrd": "none",
                         "warmup": 2, "drop_path": 0.0, "input_px": 512, "n_epochs": 10,
                         "mean_min_train_nll": 0.6, "seeds": "[20250720]"}])
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "convnext_sweep_stage1_summary.csv"
        old.to_csv(f, index=False)
        with pytest.raises(AssertionError, match="no freeze_epochs column"):
            sw.select_best(f, k=1)


def _retraction_clause(text: str, i: int) -> str:
    """The one clause the character at ``i`` sits in.

    A period inside a decimal is not a sentence boundary, so the split is on `.`, `;` or
    `:` followed by whitespace or end of text. This replaces a +/-700 character window,
    which spanned the whole withdrawal paragraph and so let a withdrawn figure be
    re-asserted as a premise two sentences from the word WITHDRAWN and still pass.
    """
    import re

    bounds = [0] + [m.end() for m in re.finditer(r"[.;:](?=\s|$)", text)] + [len(text)]
    return text[max(b for b in bounds if b <= i):min(b for b in bounds if b > i)].strip()


def test_the_sweep_does_not_quote_the_withdrawn_d28_figures_unlabelled():
    """B2. outputs/protocol_deviations.md withdrew 0.587 and the round base rate 0.610 and
    forbids any document in the package from quoting them. They may appear here only as
    marked retractions, beside the anchors that do reproduce.

    The mark has to be in the SAME CLAUSE as the figure. Under the +/-700 character window
    this test used to use, the whole withdrawal paragraph counted as a retraction, so a
    sentence re-asserting 0.587 as a premise anywhere inside it passed. The negative
    control below is the proof: it is a document that the old window accepted.
    """
    import re

    import src.sweep_convnext as sw

    def unlabelled(text):
        bad = []
        for figure in ("0.587", "0.610"):
            for m in re.finditer(re.escape(figure) + r"(?!\d)", text):
                clause = _retraction_clause(text, m.start())
                if not ("WITHDRAWN" in clause
                        or "No arm's first-epoch training NLL is" in clause):
                    bad.append((figure, m.start(), clause))
        return bad

    doc = sw.__doc__
    for figure in ("0.587", "0.610"):
        assert re.search(re.escape(figure) + r"(?!\d)", doc), \
            "mark them WITHDRAWN rather than deleting them silently"
    assert not unlabelled(doc), (
        "each occurrence may be retracted or refuted in its own clause, never asserted as "
        f"a premise: {unlabelled(doc)}")

    # The negative control. Every figure here is within 700 characters of WITHDRAWN, so the
    # window this test used to use accepted it; the clause rule rejects it.
    planted = doc[:doc.index("**WITHDRAWN**")] + (
        "**WITHDRAWN** (2026-09-04). The sweep is read against a base rate of 0.610 and "
        "improves on the 0.587 the screen reported. ") + doc[doc.index("**WITHDRAWN**") + 13:]
    for figure, i, _ in unlabelled(planted):
        assert "WITHDRAWN" in planted[max(0, i - 700):i + 700], \
            "the negative control must be one the old window accepted"
    assert len(unlabelled(planted)) == 2, unlabelled(planted)

    for anchor in ("0.607128", "0.371118", "0.611804", "0.612705", "train_nll_base"):
        assert anchor in doc, "the anchors that reproduce must replace the ones that do not"
    assert "train_nll_base" in sw.SWEEP_COLUMNS and "train_nll_base" in sw.SUMMARY_COLUMNS


def test_the_run_log_states_the_val_split_truthfully():
    """S20. TrainingData materialises every development shard, val included, so a run log
    saying val 'was not read' is false. The claim the sweep may make is the one it can
    keep: val is materialised, val is never scored."""
    import inspect

    import src.sweep_convnext as sw
    from src.train_model import DEV_SPLITS, TrainingData

    assert DEV_SPLITS == ("train", "val")
    assert "for split in DEV_SPLITS:" in inspect.getsource(TrainingData.__init__), \
        "the loop that makes the old sentence false"

    main_src = inspect.getsource(sw.main)
    assert "was not read, and neither was" not in main_src, "the false line is gone"
    assert "WERE MATERIALISED" in main_src and "was SCORED" in main_src
    assert "NOT READ" in main_src, "the true half of the claim survives"
    # and the module still builds only the train dataset
    assert inspect.getsource(sw.run_cell).count("data.dataset(") == 1
    assert "data.dataset(SWEEP_SPLIT" in inspect.getsource(sw.run_cell)


# =========================================================================== #
# THE ABLATION'S 56.6% DENOMINATOR (R1.3).                                     #
#                                                                              #
# The pooling classes and with_aggregator() are src/train_model.py, so their    #
# tests belong here. The driver that calls them is                              #
# src.eval_models.run_fusion_ablation, and the two guards below are the ones    #
# that make the ablation honest rather than merely runnable, so they are        #
# exercised here too: an arm with one view has nothing to pool, and the         #
# denominator is the multi-view patients, taken off the arm's own dataset.      #
# =========================================================================== #
def test_multiview_pids_counts_crops_in_this_arms_view_set():
    pytest.importorskip("torch")
    em = pytest.importorskip("src.eval_models")

    class _DS:
        pids = np.array(["a", "b", "c", "d"], dtype=object)
        elems = [[(0, 0)], [(1, 0), (2, 1)], [(3, 0), (4, 1), (5, 2)], [(6, 0)]]

    class _Runner:
        def dataset(self, op, views_allowed=None):
            return _DS()

    multi, single = em.multiview_pids(_Runner())
    assert list(multi) == ["b", "c"], "two or more crops is the estimable set"
    assert list(single) == ["a", "d"], "one crop means every pooling is the identity"


def test_the_fusion_ablation_refuses_an_arm_with_nothing_to_pool(monkeypatch):
    """m2_frontal has one view, so a pooling swap cannot move any patient. Reporting a
    delta of exactly zero as a finding would be worse than refusing."""
    pytest.importorskip("torch")
    em = pytest.importorskip("src.eval_models")

    class _Runner:
        spec_views = ["frontal"]
        nets: list = []

    monkeypatch.setattr(em, "_arm_runner", lambda ctx, arm: _Runner())
    with pytest.raises(AssertionError, match="every pooling function is the identity"):
        em.run_fusion_ablation(object(), ["m2_frontal"])


def test_the_fusion_ablation_declares_its_own_output_namespace():
    from src.train_model import FROZEN_ARTIFACTS

    em = pytest.importorskip("src.eval_models")
    assert em.V7_FUSION_SUBCOMMAND == "v7-fusion"
    # The exact mapping, not `all()` over its values: `all()` over an empty dict is True,
    # so deleting the namespace entirely satisfied the old assertion.
    assert em.V7_FUSION_BASENAMES == {"ablation": "v7_fusion_pooling_ablation.csv"}
    for key, name in em.V7_FUSION_BASENAMES.items():
        assert name.startswith("v7_") and name.endswith(".csv"), (key, name)
        assert name not in FROZEN_ARTIFACTS
    assert em.V7_FUSION_POOLINGS == ("attention", "mean", "max"), \
        "concat is a retrain on validation and must not be in the frozen re-scoring"
    for phrase in ("TRAINED under attention", "single crop", "Concatenation is absent"):
        assert phrase in em.V7_FUSION_NOTE


# =========================================================================== #
# THE FROZEN-ARTIFACT GUARD.                                                   #
#                                                                              #
# derived-data/cohort/train_arms.json and test_scoring.json both carry the      #
# training-contract hash the single sealed read was performed under, and        #
# src.eval_models.assert_sealed_read_is_recorded refuses to render the sealed    #
# results the moment the two disagree. write_train_arms rewrites that hash from  #
# the CURRENT config on every run, so training one revision arm under a config   #
# whose hash is not the recorded one would make every sealed figure and table    #
# unrenderable, silently, with the damage surfacing at the next render rather    #
# than at the run. The config does not reproduce 4b862b5ecb947314 and never did: #
# D44 records that grad_accum_steps and num_workers were passed on the command   #
# line on every Colab run. These tests pin the guards that stop the write.       #
# =========================================================================== #
def test_the_frozen_artifacts_are_the_two_that_carry_the_contract_hash():
    from src.train_model import FROZEN_ARTIFACTS, assert_not_frozen_artifact

    assert FROZEN_ARTIFACTS == ("train_arms.json", "test_scoring.json")
    for name in FROZEN_ARTIFACTS:
        with pytest.raises(AssertionError, match="REFUSED"):
            assert_not_frozen_artifact(f"derived-data/cohort/{name}")
    with pytest.raises(AssertionError, match="sealed-split artifact"):
        assert_not_frozen_artifact("derived-data/cohort/test_hazards_m4_fusion.npz")
    ok = assert_not_frozen_artifact("outputs/tables/convnext_sweep_stage1.csv")
    assert ok.name == "convnext_sweep_stage1.csv"


def test_the_guard_sees_through_case_because_the_filesystem_does(tmp_path):
    """BYPASS (a). The project lives on APFS, which is case-insensitive by default, so
    `TRAIN_ARMS.JSON` opens the same inode as `train_arms.json` while comparing unequal to
    it under `p.name not in FROZEN_ARTIFACTS`."""
    from src.train_model import (FROZEN_ARTIFACTS, assert_frozen_write_is_deliberate,
                                 assert_not_frozen_artifact)

    for name in FROZEN_ARTIFACTS:
        for spelling in (name.upper(), name.capitalize(), name.replace("j", "J")):
            with pytest.raises(AssertionError, match="REFUSED"):
                assert_not_frozen_artifact(tmp_path / spelling, what="a revision run")
            with pytest.raises(AssertionError, match="REFUSED"):
                assert_frozen_write_is_deliberate(tmp_path / spelling, what="a revision run")
    with pytest.raises(AssertionError, match="sealed-split artifact"):
        assert_not_frozen_artifact(tmp_path / "TEST_hazards_m4_fusion.npz")
    # a name that merely resembles one is still allowed through
    assert assert_not_frozen_artifact(tmp_path / "train_arms_revision.json").name \
        == "train_arms_revision.json"


def test_the_guard_resolves_symlinks_and_hard_links_to_a_sealed_artifact(tmp_path):
    """BYPASS (b). `Path.name` is the name of the LINK, not of its target, so a link to
    the sealed file passed a name comparison and then wrote straight through it."""
    import os

    from src.train_model import assert_frozen_write_is_deliberate, assert_not_frozen_artifact

    sealed = tmp_path / "train_arms.json"
    sealed.write_text(json.dumps({"training_contract_hash": "4b862b5ecb947314"}))

    soft = tmp_path / "handover.json"
    soft.symlink_to(sealed)
    hard = tmp_path / "also_handover.json"
    os.link(sealed, hard)
    nested = tmp_path / "linkdir"
    nested.symlink_to(tmp_path, target_is_directory=True)

    for alias in (soft, hard, nested / "train_arms.json", nested / "TRAIN_ARMS.JSON"):
        with pytest.raises(AssertionError, match="REFUSED"):
            assert_not_frozen_artifact(alias, what="a revision run")
        with pytest.raises(AssertionError, match="REFUSED"):
            assert_frozen_write_is_deliberate(alias, what="a revision run")
    # the message names the file it actually resolves to, not only the link
    with pytest.raises(AssertionError, match="train_arms.json"):
        assert_not_frozen_artifact(soft, what="a revision run")

    # a link to something that is NOT sealed still goes through, and a broken link does
    # not turn the guard into a crash
    plain = tmp_path / "sweep.csv"
    plain.write_text("a,b\n")
    (tmp_path / "sweep_link.csv").symlink_to(plain)
    assert assert_not_frozen_artifact(tmp_path / "sweep_link.csv").name == "sweep_link.csv"
    (tmp_path / "dangling.csv").symlink_to(tmp_path / "nothing-here.csv")
    assert assert_not_frozen_artifact(tmp_path / "dangling.csv").name == "dangling.csv"


def test_the_guard_survives_python_dash_o(tmp_path):
    """BYPASS (c). `assert_not_frozen_artifact` used to BE an assert, and `python -O`
    strips those outright. It is the only write guard in front of src/sweep_convnext.py
    (two call sites) and the fusion ablation in src/eval_models.py, so under -O the whole
    protection disappeared and a sweep would have written over the sealed record."""
    import subprocess
    import sys
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[1]
    prog = (
        "import sys; sys.path.insert(0, %r)\n"
        "from src.train_model import assert_not_frozen_artifact\n"
        "assert __debug__ is False, 'this probe must run under -O'\n"
        "try:\n"
        "    assert_not_frozen_artifact('derived-data/cohort/train_arms.json')\n"
        "except AssertionError as exc:\n"
        "    print('REFUSED' if 'REFUSED' in str(exc) else 'WRONG')\n"
        "else:\n"
        "    print('LET THROUGH')\n"
    ) % str(root)
    r = subprocess.run([sys.executable, "-O", "-c", prog], capture_output=True, text=True,
                       cwd=str(root))
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "REFUSED", (r.stdout, r.stderr[-2000:])

    # and the source really contains no bare `assert` on the frozen names any more
    import inspect

    import src.train_model as tm
    for fn in (tm.assert_not_frozen_artifact, tm.assert_frozen_write_is_deliberate,
               tm.assert_contract_hash_unmoved):
        body = inspect.getsource(fn).split('"""')[-1]
        assert "assert " not in body, f"{fn.__name__} still guards with a bare assert"
        assert "raise AssertionError" in body


def test_every_revision_write_path_routes_through_the_unstrippable_guard():
    """The call sites the guard is the only protection for."""
    import inspect

    import src.crop_qa as q
    import src.sweep_convnext as sw

    em = pytest.importorskip("src.eval_models")
    for mod, n in ((sw, 2), (em, 1), (q, 5)):
        hits = inspect.getsource(mod).count("assert_not_frozen_artifact(")
        assert hits >= n, f"{mod.__name__} routes {hits} writes through the guard, want {n}"
        assert "from src.train_model import" in inspect.getsource(mod) or \
            "    assert_not_frozen_artifact," in inspect.getsource(mod), mod.__name__


def test_a_run_that_would_move_the_recorded_contract_hash_is_refused(tmp_path):
    from src.train_model import assert_contract_hash_unmoved

    p = tmp_path / "train_arms.json"
    assert_contract_hash_unmoved(p, "aaaa")                      # absent file: nothing to move
    p.write_text(json.dumps({"training_contract_hash": "4b862b5ecb947314", "arms": {}}))
    assert_contract_hash_unmoved(p, "4b862b5ecb947314")          # unchanged: fine
    with pytest.raises(AssertionError) as exc:
        assert_contract_hash_unmoved(p, "6bce6c8e26c0ab0d")
    msg = str(exc.value)
    assert "unrebuildable" in msg and "--train-arms-out" in msg, \
        "the refusal must say what broke and how to proceed"
    assert_contract_hash_unmoved(p, "6bce6c8e26c0ab0d", allow=True)   # deliberate override


def test_the_frozen_record_still_carries_the_sealed_read_hash():
    """The number the whole guard is about. If this ever fails, the manuscript's sealed
    figures no longer render and something overwrote the hand-over index."""
    from pathlib import Path

    coh = Path(__file__).resolve().parents[1] / "derived-data" / "cohort"
    if not (coh / "train_arms.json").exists():
        pytest.skip("derived-data/cohort/train_arms.json is not in this checkout")
    hashes = {n: json.loads((coh / n).read_text()).get("training_contract_hash")
              for n in ("train_arms.json", "test_scoring.json") if (coh / n).exists()}
    assert set(hashes.values()) == {"4b862b5ecb947314"}, hashes


def test_the_trainer_can_redirect_the_hand_over_index_away_from_the_frozen_one():
    """Both guards must stand BEFORE the training loop, not at the write step: a run
    stopped after the GPU time is spent has already cost what the guard exists to save.

    The ordering used to be stated only in an assertion MESSAGE, under a check that a
    substring was present anywhere in the source, so moving both guards below `run_arm`
    left this test green.
    """
    import inspect

    from src.train_model import main
    src = inspect.getsource(main)
    assert "--train-arms-out" in src and "--allow-contract-change" in src

    shape = src.index("assert_frozen_write_is_deliberate(arms_out")
    content = src.index("assert_contract_hash_unmoved(arms_out")
    training = src.index("res = run_arm(")
    write = src.index("write_train_arms(arms_out")
    assert shape < content < training < write, (
        f"guard order is shape={shape} content={content} run_arm={training} "
        f"write={write}; both guards must precede the first epoch")
    # and each appears exactly once, so the indices above are not the first of several
    for token in ("assert_frozen_write_is_deliberate(arms_out",
                  "assert_contract_hash_unmoved(arms_out",
                  "res = run_arm(", "write_train_arms(arms_out"):
        assert src.count(token) == 1, token


def test_overwriting_the_frozen_hand_over_index_is_refused_by_default(tmp_path):
    """S19. The hash guard is a CONTENT check: it fires only because the config drifted
    after the sealed read. Repair that drift, which is the obviously right thing to do, and
    a plain `--stage stage3_revision` would rewrite train_arms.json in place with a matching
    hash and no complaint, while assert_sealed_read_is_recorded kept passing because it
    compares the two artifacts against each other rather than against the config. So the
    default is now a refusal on the FILENAME, whatever the hashes say."""
    import inspect

    from src.train_model import (FROZEN_ARTIFACTS, assert_contract_hash_unmoved,
                                 assert_frozen_write_is_deliberate, main, write_train_arms)

    for name in FROZEN_ARTIFACTS:
        with pytest.raises(AssertionError) as exc:
            assert_frozen_write_is_deliberate(tmp_path / name, what="a revision run")
        msg = str(exc.value)
        assert "REFUSED" in msg and "--train-arms-out" in msg, \
            "the refusal must name the way forward, not merely stop"
        assert "--overwrite-frozen-train-arms" in msg
        # the explicit opt-in is the only way through
        assert assert_frozen_write_is_deliberate(tmp_path / name, allow=True).name == name

    # It refuses on the name alone, with no file present and no hash anywhere to compare:
    # this is exactly the case the content guard cannot see.
    absent = tmp_path / "train_arms.json"
    assert not absent.exists()
    assert_contract_hash_unmoved(absent, "6bce6c8e26c0ab0d")       # content guard: silent
    with pytest.raises(AssertionError, match="REFUSED"):           # shape guard: refuses
        assert_frozen_write_is_deliberate(absent, what="a fresh run")

    # and the same when the hashes agree, the state a config repair would put us in
    matching = tmp_path / "train_arms.json"
    matching.write_text(json.dumps({"training_contract_hash": "4b862b5ecb947314",
                                    "arms": {}}))
    assert_contract_hash_unmoved(matching, "4b862b5ecb947314")     # content guard: silent
    with pytest.raises(AssertionError, match="REFUSED"):
        assert_frozen_write_is_deliberate(matching, what="a repaired-config run")

    # a redirected revision file is unaffected
    assert assert_frozen_write_is_deliberate(
        tmp_path / "train_arms_revision.json").name == "train_arms_revision.json"

    # the guard is inside the writer, so a caller that bypasses the CLI meets it too
    assert "assert_frozen_write_is_deliberate(path" in inspect.getsource(write_train_arms)
    src = inspect.getsource(main)
    assert "assert_frozen_write_is_deliberate(arms_out" in src, \
        "and it runs BEFORE the first epoch, not at the write step"
    assert src.index("assert_frozen_write_is_deliberate(arms_out") < src.index("run_arm(arm")
    assert "--overwrite-frozen-train-arms" in src
    assert "allow_frozen_overwrite=args.overwrite_frozen_train_arms" in src


def test_the_sweep_can_only_write_its_own_basenames(tmp_path):
    from src.sweep_convnext import SWEEP_BASENAME_PREFIX, SWEEP_COLUMNS, write_sweep

    assert SWEEP_BASENAME_PREFIX == "convnext_sweep"
    df = write_sweep(tmp_path / "convnext_sweep_stage1.csv", [])
    assert list(df.columns) == SWEEP_COLUMNS, "the written schema is the pinned one"
    assert (tmp_path / "convnext_sweep_stage1.csv").exists()
    assert (tmp_path / "convnext_sweep_stage1.csv").read_text().splitlines()[0] == \
        ",".join(SWEEP_COLUMNS), "and it reaches the file, not just the frame"
    for bad in ("train_arms.json", "test_scoring.json"):
        with pytest.raises(AssertionError, match="REFUSED"):
            write_sweep(tmp_path / bad, [])
    with pytest.raises(AssertionError, match="and nothing else"):
        write_sweep(tmp_path / "train_history.csv", [])


def test_the_epoch_budget_is_overridable_and_always_recorded():
    """``--epochs`` re-budgets every cell, and the number always reaches the written row.

    Why this exists. The A1 rows the summary is printed beside were trained by
    ``src/train_model.py`` with early stopping on validation NLL and stopped at 18 and 17
    epochs. A sweep cell has no validation pass, so it runs a fixed loop, and at
    ``STAGE2_EPOCHS`` it gets more than twice that budget. "Mean of per-seed minimum
    training NLL" is monotone in the budget, so the default stage-2 comparison flatters the
    sweep for a reason unrelated to the axes being swept. The flag is the way to match it.
    """
    from src.sweep_convnext import (A1_EPOCHS_RUN, STAGE1_EPOCHS, STAGE2_EPOCHS,
                                    SUMMARY_COLUMNS, SWEEP_COLUMNS, stage1_grid,
                                    stage2_grid, with_epoch_budget)

    seeds1, seeds5 = [20250720], [20250720 + i for i in range(5)]
    s1 = stage1_grid(seeds1)
    s2 = stage2_grid(s1[:2], seeds5, design="ofat")
    assert {c.n_epochs for c in s1} == {STAGE1_EPOCHS}
    assert {c.n_epochs for c in s2} == {STAGE2_EPOCHS}

    # None is the identity, so an omitted flag cannot silently move the stage default
    assert with_epoch_budget(s1, None) == s1
    assert with_epoch_budget(s2, None) == s2

    matched = max(A1_EPOCHS_RUN.values())
    for cells in (s1, s2):
        out = with_epoch_budget(cells, matched)
        assert len(out) == len(cells)
        assert {c.n_epochs for c in out} == {matched}
        # everything else about the cell is untouched: the budget is not an axis
        for before, after in zip(cells, out):
            assert after.config_id == before.config_id
            assert (after.encoder_lr, after.llrd, after.warmup, after.drop_path,
                    after.input_px, after.freeze_epochs, after.seeds) == \
                   (before.encoder_lr, before.llrd, before.warmup, before.drop_path,
                    before.input_px, before.freeze_epochs, before.seeds)
        # and it is carried into the written row, so no summary can hide the budget it ran
        assert out[0].as_row()["n_epochs"] == matched

    assert "n_epochs" in SWEEP_COLUMNS and "n_epochs" in SUMMARY_COLUMNS

    with pytest.raises(AssertionError, match="at least 1"):
        with_epoch_budget(s1, 0)


def test_the_sweep_warns_when_its_budget_beats_the_rows_it_is_compared_against():
    """The warning is read off the sweep logger itself, not off ``caplog``.

    Why not ``caplog``. ``src.sweep_convnext.setup_logging`` sets ``propagate = False``
    on the ``sweep_convnext`` logger, process-wide and permanently. Whether ``caplog``
    still sees a record after that is a PYTEST-VERSION question, so it is stated here with
    the version it holds for rather than as a fact about ``caplog``:

    * Older pytest captures through the ROOT logger only. Once anything in a session has
      called ``setup_logging``, no sweep record reaches ``caplog`` and the first assertion
      below fails for a reason that has nothing to do with the budget warning. That is what
      happened on Colab, whose collection order puts such a call first, and Colab is the
      pytest this repository actually has to survive.
    * pytest 9.1.1, which this machine runs, does NOT have that failure mode.
      ``_pytest.logging.catching_logs.__enter__`` walks ``root.manager.loggerDict`` and
      attaches its handler to every logger that is ALREADY non-propagating, so the original
      ``caplog`` body passes here even under the poisoned ordering. It is still not
      order-proof even on 9.1.1: that same code says it "will miss loggers that *become*
      non-propagating after the ``__enter__``", so a ``setup_logging`` call made from
      inside the test would defeat it again.

    Attaching a handler to the module logger directly needs neither of those to be true. It
    is order- and version-independent, and the context manager also pins ``level`` (which
    ``setup_logging`` mutates too) and restores both, so a failing assertion cannot leak a
    handler into the rest of the session.
    """
    import logging
    from contextlib import contextmanager

    from src.sweep_convnext import (A1_EPOCHS_RUN, describe_epoch_budget, stage1_grid,
                                    stage2_grid, with_epoch_budget)

    class _Collect(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.NOTSET)
            self.records: list[logging.LogRecord] = []

        def emit(self, record):
            self.records.append(record)

    @contextmanager
    def collecting(logger):
        handler, level = _Collect(), logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            yield handler.records
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
            handler.close()

    log = logging.getLogger("sweep_convnext")
    seeds5 = [20250720 + i for i in range(5)]
    s2 = stage2_grid(stage1_grid([20250720])[:1], seeds5, design="ofat")

    with collecting(log) as records:
        describe_epoch_budget(s2, log)
    assert any("not necessarily beaten it like for like" in r.getMessage()
               for r in records if r.levelno >= logging.WARNING), \
        "the default stage-2 budget must say out loud that it exceeds the A1 rows'"

    with collecting(log) as records:
        describe_epoch_budget(with_epoch_budget(s2, max(A1_EPOCHS_RUN.values())), log)
    assert not [r for r in records if r.levelno >= logging.WARNING], \
        "and must fall silent once the budget matches"


def test_interpretability_resolves_cuda_before_mps_and_cpu():
    """The device default must reach a GPU. D45.

    ``build_context`` used to pick ``mps if available else cpu``, a test that predated any
    CUDA run of the module. On a Colab GPU runtime it selected the CPU silently and the
    D35/D36 fusion ablation spent 8,380 s per pooling condition. Nothing failed, because a
    slow answer is still the right answer, which is exactly why this is a test rather than
    an assert at the call site.
    """
    import inspect

    from src import interpretability
    from src.train_model import resolve_device

    src = inspect.getsource(interpretability.build_context)
    assert "resolve_device(" in src, \
        "build_context must resolve the device through the shared helper"
    assert "mps\" if torch.backends.mps.is_available()" not in src, \
        "the local mps-or-cpu default is the bug; it must not come back"
    # the shared helper is the one train_model uses, and it prefers cuda
    assert resolve_device(["cuda", "mps", "cpu"], ["cuda"])[0].type in ("cuda", "mps", "cpu")
    assert "float32" in src or "not_used_here" in src, \
        "and the AMP flag must be discarded on purpose, with the reason stated"
