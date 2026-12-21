"""Every published number comes from here. Zero denominators give ``None``, never 0.

All returned dicts hold plain floats, ints, ``None`` and lists (strict-JSON safe).
"""
from __future__ import annotations

import math

import numpy as np

from edgewatch.config import Settings
from edgewatch.data.candidates import label as match_label
from edgewatch.data.gt import GtEvent
from edgewatch.schemas import Event

Z = 1.96
N_BOOT = 1000
DEFAULT_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
CV_UNDEFINED = "undefined (fewer than 2 folds)"


def _ratio(num: int, den: int) -> float | None:
    return num / den if den > 0 else None


def _f1(tp: int, fp: int, fn: int) -> float | None:
    """F1 = 2tp / (2tp + fp + fn); undefined only when that denominator is 0."""
    return _ratio(2 * tp, 2 * tp + fp + fn)


def wilson(k: int, n: int, z: float = Z) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _bootstrap_f1(scene_counts: dict[str, tuple[int, int, int]], seed: int, n_boot: int = N_BOOT) -> list[float] | None:
    """Percentile (2.5/97.5) bootstrap of F1 over scenes; undefined resamples are skipped."""
    if not scene_counts:
        return None
    arr = np.array([scene_counts[k] for k in sorted(scene_counts)], dtype=np.int64)  # (scenes, tp/fp/fn)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    tp, fp, fn = arr[idx].sum(axis=1).T
    den = 2 * tp + fp + fn
    ok = den > 0
    if not ok.any():
        return None
    f1 = 2 * tp[ok] / den[ok]
    lo, hi = np.percentile(f1, [2.5, 97.5])
    return [float(lo), float(hi)]


def _summary(tp: int, fp: int, fn: int, tn: int | None, scene_counts, seed: int) -> dict:
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _f1(tp, fp, fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pos": tp + fn,
        "precision_ci": wilson(tp, tp + fp),
        "recall_ci": wilson(tp, tp + fn),
        "f1_ci": _bootstrap_f1(scene_counts, seed),
    }


def prf(preds: list[bool], labels: list[bool], scene_ids: list[str], seed: int = 0) -> dict:
    if not (len(preds) == len(labels) == len(scene_ids)):
        raise ValueError("preds, labels and scene_ids must have the same length")
    counts: dict[str, list[int]] = {}
    tp = fp = fn = tn = 0
    for p, l, s in zip(preds, labels, scene_ids):
        c = counts.setdefault(s, [0, 0, 0])
        if p and l:
            tp += 1; c[0] += 1
        elif p:
            fp += 1; c[1] += 1
        elif l:
            fn += 1; c[2] += 1
        else:
            tn += 1
    out = _summary(tp, fp, fn, tn, {k: tuple(v) for k, v in counts.items()}, seed)
    out["n"] = len(preds)
    return out


def per_event(
    events_by_clip: dict[tuple[str, str], list[Event]], gt: list[GtEvent], settings: Settings, seed: int = 0
) -> dict:
    """End-to-end alert metrics keyed by (dataset, clip_id).

    A GT event is a TP if some alert on its clip matches it under ``label``. An alert matching
    no GT event is an FP; one matching only already-detected GT events is a duplicate (not an FP).
    """
    scene_of: dict[tuple[str, str], str] = {}
    gt_by_clip: dict[tuple[str, str], list[GtEvent]] = {}
    for g in gt:
        scene_of[(g.dataset, g.clip_id)] = g.scene_id
        gt_by_clip.setdefault((g.dataset, g.clip_id), []).append(g)

    counts: dict[str, list[int]] = {}

    def bump(scene: str, i: int) -> None:
        counts.setdefault(scene, [0, 0, 0])[i] += 1

    tp = fp = fn = dup = n_alerts = 0
    for key in sorted(set(gt_by_clip) | set(events_by_clip)):
        clip_gt = gt_by_clip.get(key, [])
        # a clip with no GT row has no scene; it is its own scene for the bootstrap
        scene = scene_of.get(key, f"{key[0]}/{key[1]}")
        alerts = sorted((e for e in events_by_clip.get(key, []) if e.alert), key=lambda e: e.candidate.t)
        n_alerts += len(alerts)
        detected = [False] * len(clip_gt)
        for e in alerts:
            hits = [i for i, g in enumerate(clip_gt) if match_label(e.candidate, [g], settings)]
            if not hits:
                fp += 1; bump(scene, 1)
            elif all(detected[i] for i in hits):
                dup += 1
            for i in hits:
                detected[i] = True
        for g, d in zip(clip_gt, detected):
            if d:
                tp += 1; bump(g.scene_id, 0)
            else:
                fn += 1; bump(g.scene_id, 2)
    out = _summary(tp, fp, fn, None, {k: tuple(v) for k, v in counts.items()}, seed)
    out["duplicates"] = dup
    out["n_alerts"] = n_alerts
    return out


def _decide(conf, edge_pred: bool, gpu_pred: bool, cutoff: float) -> tuple[bool, bool]:
    """Same rule as ``cascade.decide``: returns (prediction, escalated)."""
    if conf is not None and conf >= cutoff:
        return edge_pred, False
    return gpu_pred, True


def _counts(preds: list[bool], labels: list[bool]) -> tuple[int, int, int]:
    tp = sum(p and l for p, l in zip(preds, labels))
    fp = sum(p and not l for p, l in zip(preds, labels))
    fn = sum(l and not p for p, l in zip(preds, labels))
    return tp, fp, fn


def cutoff_curve(edge_conf, edge_pred, gpu_pred, labels, grid=DEFAULT_GRID) -> list[dict]:
    n = len(labels)
    out = []
    for c in grid:
        c = float(c)
        res = [_decide(cf, e, g, c) for cf, e, g in zip(edge_conf, edge_pred, gpu_pred)]
        preds = [r[0] for r in res]
        tp, fp, fn = _counts(preds, labels)
        out.append({
            "cutoff": c,
            "escalation_rate": _ratio(sum(r[1] for r in res), n),
            "f1": _f1(tp, fp, fn),
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "n": n,
        })
    return out


def cv_cutoff(rows: list[dict], seed: int = 0, grid=DEFAULT_GRID) -> dict:
    """Leave-one-fold-out cutoff choice: maximise F1 on the other folds, apply to the held-out fold.

    Fold indices with no rows are skipped. With fewer than 2 non-empty folds there is nothing to
    hold out against: every CV field is None and ``cv`` says why.
    """
    folds = sorted({r["fold"] for r in rows})
    if len(folds) < 2:
        out = {k: None for k in _summary(0, 0, 0, None, {}, seed)}
        return out | {"n": len(rows), "escalation_rate": None, "per_fold_cutoffs": None, "median_cutoff": None,
                      "cv": CV_UNDEFINED}
    cutoffs: dict[int, float] = {}
    preds: list[bool] = []
    labels: list[bool] = []
    scenes: list[str] = []
    escalated = 0
    for k in folds:
        train = [r for r in rows if r["fold"] != k]
        curve = cutoff_curve(
            [r["edge_conf"] for r in train], [r["edge_pred"] for r in train],
            [r["gpu_pred"] for r in train], [r["label"] for r in train], grid,
        )
        best, best_f1 = None, -1.0  # undefined F1 counts as worst; strict > keeps the lowest cutoff on ties
        for pt in curve:
            f = -1.0 if pt["f1"] is None else pt["f1"]
            if best is None or f > best_f1:
                best, best_f1 = pt["cutoff"], f
        cutoffs[k] = best
        for r in rows:
            if r["fold"] == k:
                p, esc = _decide(r["edge_conf"], r["edge_pred"], r["gpu_pred"], best)
                preds.append(p); labels.append(bool(r["label"])); scenes.append(r["scene_id"])
                escalated += esc
    out = prf(preds, labels, scenes, seed)
    out["escalation_rate"] = _ratio(escalated, len(preds))
    out["per_fold_cutoffs"] = cutoffs
    out["median_cutoff"] = float(np.median(list(cutoffs.values()))) if cutoffs else None
    out["cv"] = "ok"
    return out


def calibration(conf, correct, bins: int = 10) -> dict:
    if len(conf) != len(correct):
        raise ValueError("conf and correct must have the same length")
    pairs = [(float(c), bool(k)) for c, k in zip(conf, correct) if c is not None]
    n_missing = len(conf) - len(pairs)
    if any(not 0.0 <= c <= 1.0 for c, _ in pairs):
        raise ValueError("confidences must lie in [0, 1]")
    members: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, k in pairs:
        members[min(int(c * bins), bins - 1)].append((c, k))  # 1.0 lands in the last bin
    n = len(pairs)
    out_bins = []
    ece = 0.0
    for b, m in enumerate(members):
        mean_conf = sum(c for c, _ in m) / len(m) if m else None
        acc = sum(k for _, k in m) / len(m) if m else None
        if m:
            ece += len(m) / n * abs(acc - mean_conf)
        out_bins.append({"lo": b / bins, "hi": (b + 1) / bins, "n": len(m), "mean_conf": mean_conf, "accuracy": acc})
    return {"bins": out_bins, "ece": ece if n else None, "n": n, "n_missing": n_missing}
