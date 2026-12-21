import json

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.data.gt import GtEvent
from edgewatch.eval.metrics import calibration, cutoff_curve, cv_cutoff, per_event, prf, wilson
from edgewatch.schemas import Box, Candidate, Event

S = Settings()  # unattended 30, window 60, iou 0.3
T, F = True, False


def test_prf_counts():
    r = prf([T, T, F, F], [T, F, T, F], ["a", "a", "b", "b"])
    assert (r["tp"], r["fp"], r["fn"], r["tn"], r["n_pos"], r["n"]) == (1, 1, 1, 1, 2, 4)
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5


def test_prf_zero_denominators_are_none():
    r = prf([F, F], [F, F], ["a", "b"])
    assert r["precision"] is None and r["recall"] is None and r["f1"] is None
    assert r["precision_ci"] is None and r["recall_ci"] is None and r["f1_ci"] is None
    r = prf([F, F], [T, F], ["a", "b"])  # nothing predicted, one positive missed
    assert r["precision"] is None and r["recall"] == 0.0 and r["f1"] == 0.0
    assert prf([], [], [])["f1"] is None


def test_wilson_ci_known_value():
    lo, hi = wilson(5, 10)
    assert round(lo, 3) == 0.237 and round(hi, 3) == 0.763
    assert wilson(0, 0) is None
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and lo < 1.0


def _scenes_data():
    rng = np.random.default_rng(1)
    n = 60
    labels = [bool(x) for x in rng.integers(0, 2, n)]
    preds = [bool(l) if rng.random() < 0.8 else not l for l in labels]
    scenes = [f"s{i // 4}" for i in range(n)]
    return preds, labels, scenes


def test_bootstrap_deterministic_with_seed():
    p, l, s = _scenes_data()
    a, b = prf(p, l, s), prf(p, l, s)
    assert a["f1_ci"] == b["f1_ci"]
    assert a["f1_ci"][0] <= a["f1"] <= a["f1_ci"][1]
    assert prf(p, l, s, seed=7)["f1_ci"] != a["f1_ci"]


def test_bootstrap_resamples_scenes_not_items():
    # one scene holds all the errors: scene-level resampling must give a wide CI
    p = [T] * 10 + [T] * 10
    l = [T] * 10 + [F] * 10
    s = ["good"] * 10 + ["bad"] * 10
    lo, hi = prf(p, l, s)["f1_ci"]
    assert lo < 0.7 and hi == 1.0  # a resample drawing only "good" has F1 == 1


def test_prf_length_mismatch_raises():
    with pytest.raises(ValueError):
        prf([T], [T, F], ["a"])


def cand(clip, t, box=Box(x=100, y=100, w=40, h=40), i=0):
    return Candidate(id=f"{clip}:{i}", clip_id=clip, t=t, box=box, frame_index=i)


def ev(clip, t, alert=True, box=Box(x=100, y=100, w=40, h=40), i=0):
    return Event(candidate=cand(clip, t, box, i), alert=alert, decided_by="edge")


def gt(clip, t0=10.0, scene=None, dataset="d", box=Box(x=100, y=100, w=40, h=40)):
    return GtEvent(dataset=dataset, clip_id=clip, scene_id=scene or f"sc_{clip}", event_t_s=t0, box=box)


def test_per_event_alert_matches_gt():
    r = per_event({("d", "c1"): [ev("c1", 45.0)]}, [gt("c1")], S)
    assert (r["tp"], r["fp"], r["fn"], r["duplicates"]) == (1, 0, 0, 0)
    assert r["tn"] is None and r["precision"] == 1.0 and r["recall"] == 1.0 and r["f1"] == 1.0
    assert r["n_pos"] == 1 and r["n_alerts"] == 1


def test_unmatched_alert_is_fp():
    far = Box(x=500, y=500, w=40, h=40)
    r = per_event({("d", "c1"): [ev("c1", 45.0, box=far)]}, [gt("c1")], S)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)
    assert r["precision"] == 0.0 and r["recall"] == 0.0 and r["f1"] == 0.0


def test_per_event_non_alerts_ignored_and_duplicates_not_fp():
    evs = [ev("c1", 45.0, i=0), ev("c1", 50.0, i=1), ev("c1", 46.0, alert=False, i=2)]
    r = per_event({("d", "c1"): evs}, [gt("c1")], S)
    assert (r["tp"], r["fp"], r["fn"], r["duplicates"], r["n_alerts"]) == (1, 0, 0, 1, 2)
    assert r["precision"] == 1.0


def test_per_event_is_keyed_by_dataset_and_clip():
    # same clip_id in another dataset must not match
    r = per_event({("other", "c1"): [ev("c1", 45.0)]}, [gt("c1", dataset="d")], S)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)


def test_per_event_no_alerts_precision_none():
    r = per_event({}, [gt("c1")], S)
    assert r["precision"] is None and r["recall"] == 0.0 and r["f1"] == 0.0 and r["n_alerts"] == 0


def test_per_event_ci_deterministic_and_json():
    gts = [gt(f"c{i}", scene=f"s{i}") for i in range(6)]
    evs = {("d", f"c{i}"): [ev(f"c{i}", 45.0)] for i in range(4)}
    evs[("d", "c5")] = [ev("c5", 45.0, box=Box(x=500, y=500, w=9, h=9))]
    a, b = per_event(evs, gts, S), per_event(evs, gts, S)
    assert a["f1_ci"] == b["f1_ci"] and a["f1_ci"] is not None


# --- cutoff curve -----------------------------------------------------------
CONF = [0.2, 0.5, 0.9, None]
EDGE = [F, T, T, F]
GPU = [T, T, F, T]
LAB = [T, T, F, T]


def test_cutoff_zero_never_escalates_cutoff_one_always():
    pts = cutoff_curve(CONF[:3], EDGE[:3], GPU[:3], LAB[:3])
    assert pts[0]["cutoff"] == 0.0 and pts[0]["escalation_rate"] == 0.0
    assert pts[-1]["cutoff"] == 1.0 and pts[-1]["escalation_rate"] == 1.0
    assert all(p["n"] == 3 for p in pts)
    # all-edge decisions at cutoff 0: preds == EDGE
    assert pts[0]["recall"] == 0.5 and pts[0]["precision"] == 0.5
    # all-GPU at cutoff 1: preds == GPU == labels -> perfect
    assert pts[-1]["f1"] == 1.0


def test_none_confidence_counts_as_escalated():
    pts = cutoff_curve(CONF, EDGE, GPU, LAB)
    assert pts[0]["escalation_rate"] == 0.25  # only the None one at cutoff 0
    assert pts[-1]["escalation_rate"] == 1.0
    by = {p["cutoff"]: p for p in pts}
    assert by[0.2]["escalation_rate"] == 0.25  # conf == cutoff keeps the edge verdict (>=)
    assert by[0.25]["escalation_rate"] == 0.5


# --- cv cutoff ---------------------------------------------------------------
def _rows(flip_fold=None):
    rows = []
    for fold in range(3):
        for j in range(8):
            label = j % 2 == 0
            high = j >= 4
            conf = 0.9 if high else 0.3
            edge_pred = label if high else (not label)  # edge right only when confident
            lab = label
            if fold == flip_fold:
                lab = not lab
            rows.append(dict(fold=fold, scene_id=f"s{fold}_{j // 2}", edge_conf=conf,
                             edge_pred=edge_pred, gpu_pred=label, label=lab))
    return rows


def test_cv_cutoff_picks_lowest_best_cutoff():
    r = cv_cutoff(_rows())
    # best F1 needs conf 0.3 escalated, 0.9 kept: lowest such cutoff is 0.35
    assert r["per_fold_cutoffs"] == {0: 0.35, 1: 0.35, 2: 0.35}
    assert r["median_cutoff"] == 0.35
    assert r["f1"] == 1.0 and r["n"] == 24
    assert r["escalation_rate"] == 0.5


def test_cv_cutoff_never_uses_heldout_fold():
    base = cv_cutoff(_rows())
    flipped = cv_cutoff(_rows(flip_fold=1))
    assert flipped["per_fold_cutoffs"][1] == base["per_fold_cutoffs"][1]
    # the flipped labels are visible to the other folds' choices (they sit in their training side)
    assert flipped["per_fold_cutoffs"] != base["per_fold_cutoffs"]


def test_cv_cutoff_undefined_f1_counts_as_worst():
    # training folds have no positives at all -> F1 undefined everywhere -> lowest cutoff, no crash
    rows = [dict(fold=f, scene_id=f"s{f}", edge_conf=0.5, edge_pred=False, gpu_pred=False, label=False)
            for f in range(2)]
    r = cv_cutoff(rows)
    assert r["per_fold_cutoffs"] == {0: 0.0, 1: 0.0} and r["f1"] is None


def test_cv_cutoff_skips_empty_fold_indices():
    rows = [r for r in _rows() if r["fold"] != 1]  # folds 0 and 2 only
    r = cv_cutoff(rows)
    assert set(r["per_fold_cutoffs"]) == {0, 2} and r["cv"] == "ok"
    assert r["n"] == len(rows)


def test_cv_cutoff_undefined_with_fewer_than_two_folds():
    rows = [r for r in _rows() if r["fold"] == 2]
    r = cv_cutoff(rows)
    assert r["cv"] == "undefined (fewer than 2 folds)"
    for k in ("precision", "recall", "f1", "precision_ci", "recall_ci", "f1_ci", "escalation_rate",
              "per_fold_cutoffs", "median_cutoff"):
        assert r[k] is None, k
    assert cv_cutoff([])["cv"] == "undefined (fewer than 2 folds)"


# --- calibration -------------------------------------------------------------
def test_ece_perfect_calibration_zero():
    conf = [1.0, 1.0, 0.5, 0.5]
    correct = [T, T, T, F]
    r = calibration(conf, correct)
    assert r["ece"] == 0.0 and r["n"] == 4 and r["n_missing"] == 0


def test_calibration_bins_and_missing():
    r = calibration([0.05, 0.95, 1.0, None, 0.0], [T, F, T, T, F])
    assert r["n_missing"] == 1 and r["n"] == 4
    bins = r["bins"]
    assert len(bins) == 10 and bins[0]["lo"] == 0.0 and bins[-1]["hi"] == 1.0
    assert bins[0]["n"] == 2 and bins[0]["accuracy"] == 0.5 and bins[0]["mean_conf"] == 0.025
    assert bins[9]["n"] == 2 and bins[9]["accuracy"] == 0.5  # 1.0 lands in last bin
    assert bins[4]["n"] == 0 and bins[4]["accuracy"] is None and bins[4]["mean_conf"] is None
    exp = (2 * abs(0.5 - 0.025) + 2 * abs(0.5 - 0.975)) / 4
    assert r["ece"] == pytest.approx(exp)


def test_calibration_all_missing_and_range():
    assert calibration([None], [T])["ece"] is None
    with pytest.raises(ValueError):
        calibration([1.5], [T])


# --- JSON ---------------------------------------------------------------------
def test_outputs_are_strict_json():
    p, l, s = _scenes_data()
    outs = [
        prf(p, l, s),
        prf([F], [F], ["a"]),
        per_event({("d", "c1"): [ev("c1", 45.0)]}, [gt("c1")], S),
        {"curve": cutoff_curve(CONF, EDGE, GPU, LAB)},
        cv_cutoff(_rows()),
        calibration([0.1, 0.9, None], [T, F, T]),
        calibration([], []),
    ]
    for o in outs:
        json.dumps(o, allow_nan=False)
        txt = json.dumps(o, allow_nan=False)
        assert "numpy" not in txt
