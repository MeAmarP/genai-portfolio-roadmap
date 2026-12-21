"""Publish every run artefact as Markdown + strict JSON. Nothing is printed that a real run did not produce.

A latency / RSS / power number counts as Pi only if the client host is aarch64 AND the server is local
(``host`` records the client machine, so a remote server cannot be attributed to it).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from edgewatch.config import Settings
from edgewatch.data.folds import names_match_fold
from edgewatch.data.gt import GtEvent, load_gt
from edgewatch.eval.metrics import (
    _counts, _decide, calibration, cutoff_curve, cv_cutoff, per_event, prf, wilson,
)
from edgewatch.schemas import Box, Candidate, Event

NOT_RUN = "not yet run"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}
DERIVED_NOTE = "derived from per-candidate predictions"
NO_VERIFIED = "no fold-verified runs"
BASE_PREFIX = ("ft-", "base-")  # fine-tuned label ft-500m is compared with base label base-500m
DEFAULT_EDGE = {"label": "ft-500m", "quant": "Q4_K_M", "input": "crop", "tiled": False}
DEFAULT_GPU = {"label": "gpu-7b"}
SPLIT_KEYS = ("prompt_ms", "predicted_ms")  # llama-server timings: encode (prompt + image) vs decode


# ---------- small helpers ----------

def bucket(host: dict | None, base_url: str | None) -> str:
    """'pi' | 'laptop' | 'unattributed' for one measurement."""
    if urlparse(base_url or "").hostname not in LOCAL_HOSTS:
        return "unattributed"
    return "pi" if (host or {}).get("machine") == "aarch64" else "laptop"


def Skips_lines(counts: dict) -> list[str]:
    return [f"{n} {kind.replace('_', ' ')} skipped in {src}"
            for src, d in sorted(counts.items()) for kind, n in sorted(d.items())]


class Skips:
    """Counts of input the report could not use, per source, so bad data is never dropped silently."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = {}

    def add(self, source: str, kind: str) -> None:
        d = self.counts.setdefault(source, {})
        d[kind] = d.get(kind, 0) + 1



def _read_json(path: Path, skips: Skips, source: str):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        skips.add(source, "unreadable_json_files")
        return None


def _read_jsonl(path: Path, skips: Skips, source: str) -> list[dict]:
    out = []
    if not path.exists():
        return out
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        skips.add(source, "unreadable_json_files")
        return out
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            skips.add(source, "malformed_lines")
            continue
        if isinstance(row, dict):
            out.append(row)
        else:
            skips.add(source, "malformed_lines")
    return out


def _clean(o):
    """Strict-JSON safe copy: NaN/inf -> None, numpy -> python, private ('_') keys dropped."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def cell(value, ci, n, pos) -> dict:
    return {"status": "ok", "value": value, "ci": ci, "n": n, "pos": pos}


def fmt_cell(c: dict | None) -> str:
    if not c or c.get("status") == "not yet run":
        return NOT_RUN
    if c["status"] != "ok":
        return c["text"]
    tail = f"(n={c['n']}, pos={c['pos']})"
    if c["value"] is None:
        return f"undefined {tail}"
    ci = "[CI undefined]" if c["ci"] is None else f"[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]"
    return f"{c['value']:.2f} {ci} {tail}"


def _num(x, nd=1) -> str:
    if x is None:
        return NOT_RUN
    return x if isinstance(x, str) else f"{x:.{nd}f}"


def _metric_cells(m: dict, n: int) -> dict:
    pos = m["n_pos"]
    return {
        "precision": cell(m["precision"], m["precision_ci"], n, pos),
        "recall": cell(m["recall"], m["recall_ci"], n, pos),
        "f1": cell(m["f1"], m["f1_ci"], n, pos),
    }


def _name(g: dict) -> str:
    return f"{g['label']} {g['quant']} {g['input']} {'tiled' if g['tiled'] else 'single'}"


# ---------- per-candidate ----------

CONFIG_KEYS = ("name", "model_label", "quant", "input", "tiled")


def _load_evals(runs: Path, skips: Skips) -> list[dict]:
    out = []
    for cfg_path in sorted((runs / "eval").glob("*/config.json")):
        cfg = _read_json(cfg_path, skips, "eval config.json")
        if cfg is None:
            continue
        if not isinstance(cfg, dict) or any(k not in cfg for k in CONFIG_KEYS):
            skips.add("eval config.json", "configs_missing_keys")
            continue
        out.append({"cfg": cfg, "dir": cfg_path.parent,
                    "preds": _read_jsonl(cfg_path.parent / "preds.jsonl", skips, "eval preds.jsonl")})
    return out


def _group_evals(evals: list[dict]) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for e in evals:
        c = e["cfg"]
        key = (c["model_label"], c["quant"], c["input"], bool(c["tiled"]), c.get("trained_fold") is not None)
        g = groups.setdefault(key, {"label": key[0], "quant": key[1], "input": key[2], "tiled": key[3],
                                    "finetuned": key[4], "_evals": []})
        g["_evals"].append(e)
    return [groups[k] for k in sorted(groups)]


def _score_group(g: dict, cands: dict[str, dict], n_folds: int) -> None:
    evals = g["_evals"]
    g["configs"] = sorted(e["cfg"]["name"] for e in evals)
    g["n_errors"] = 0
    g["skipped_model_check"] = False
    g["status"] = "ok"
    usable = evals
    if g["finetuned"]:
        usable = [e for e in evals if e["cfg"].get("model_check") in ("passed", "skipped")]
        folds = {e["cfg"]["trained_fold"] for e in usable}
        g["folds_total"], g["folds_covered"] = n_folds, len(folds & set(range(n_folds)))
        g["skipped_model_check"] = any(e["cfg"].get("model_check") == "skipped" for e in usable)
        if g["folds_covered"] < n_folds:
            g["status"] = "incomplete"
            text = f"incomplete (folds {g['folds_covered']}/{n_folds})"
            g.update(n=None, n_errors=None, metrics=None,
                     **{k: {"status": "incomplete", "text": text} for k in ("precision", "recall", "f1")})
            g["_preds"] = {}
            return
    preds: dict[str, tuple[bool, float | None]] = {}
    errored: set[str] = set()
    for e in sorted(usable, key=lambda e: e["cfg"]["name"]):
        tf = e["cfg"].get("trained_fold")
        for r in e["preds"]:
            if "id" not in r:
                continue
            if r["id"] not in cands or (tf is not None and r.get("fold") != tf):
                continue
            if r.get("error") is not None or not r.get("verdict"):
                errored.add(r["id"])
            else:
                preds[r["id"]] = (bool(r["verdict"]["abandoned"]), r.get("confidence"))
    g["n_errors"] = len(errored - set(preds))
    g["_preds"] = preds
    ids = sorted(preds)
    m = prf([preds[i][0] for i in ids], [bool(cands[i]["label"]) for i in ids], [cands[i]["scene_id"] for i in ids])
    g["n"], g["metrics"] = len(ids), m
    g.update(_metric_cells(m, len(ids)))


# ---------- latency ----------

def _lat_stats(vals: list[float]) -> dict | None:
    if not vals:
        return None
    return {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)), "n": len(vals)}


def _eval_latency(groups: list[dict]) -> dict:
    rows = []
    for g in groups:
        by: dict[str, list[float]] = {"pi": [], "laptop": [], "unattributed": []}
        for e in g["_evals"]:
            for r in e["preds"]:
                if r.get("error") is None and r.get("latency_ms") is not None:
                    by[bucket(r.get("host"), e["cfg"].get("base_url"))].append(float(r["latency_ms"]))
        rows.append({"name": _name(g), "label": g["label"], "pi": _lat_stats(by["pi"]), "laptop": _lat_stats(by["laptop"]),
                     "unattributed": {"n": len(by["unattributed"])} if by["unattributed"] else None})
    return {"rows": rows}


def _load_bench(runs: Path, skips: Skips) -> dict:
    """Label/quant come only from explicit keys in the bench JSON; there is no inference."""
    rows, unattr = [], []
    for p in sorted((runs / "bench").glob("*.json")):
        b = _read_json(p, skips, "bench json")
        if b is None:
            continue
        if not isinstance(b, dict):
            skips.add("bench json", "unreadable_json_files")
            continue
        lat = b.get("latency_ms") or {}
        m = {"p50": lat.get("p50", b.get("p50")), "p95": lat.get("p95", b.get("p95")), "n": b.get("n"),
             "rss_mb": b.get("peak_rss_mb"), "power_w": b.get("power_w", "not measured")}
        if m["rss_mb"] is None:
            m["rss_mb"] = "not measured"
        where = bucket(b.get("host"), b.get("base_url"))
        row = {"file": p.name, "model": b.get("model"), "label": b.get("model_label") or "unlabelled",
               "labelled": bool(b.get("model_label") and b.get("quant")), "quant": b.get("quant"),
               "host": b.get("host"), "base_url": b.get("base_url"), "bucket": where, "date": _mtime(p),
               "server_timings": b.get("server_timings") if isinstance(b.get("server_timings"), dict) else {},
               "pi": m if where == "pi" else None, "laptop": m if where == "laptop" else None}
        rows.append(row)
        if where == "unattributed":
            unattr.append({"file": p.name, "model": b.get("model"), "base_url": b.get("base_url"), **m})
    return {"rows": rows, "unattributed": unattr}


def _mtime(p: Path) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(p.stat().st_mtime).date().isoformat()


# ---------- cascade ----------

def _pick(groups: list[dict], want: dict) -> dict | None:
    cand = [g for g in groups if g["status"] == "ok" and all(g.get(k) == v if k != "label" else g["label"] == v
                                                            for k, v in want.items())]
    cand.sort(key=lambda g: (g["input"] != "crop", g["tiled"], g["quant"]))
    return cand[0] if cand else None


def _cascade(groups, cands, edge_want, gpu_want) -> dict:
    edge, gpu = _pick(groups, edge_want), _pick(groups, gpu_want)
    out = {"edge_row": edge and _name(edge), "gpu_row": gpu and _name(gpu), "status": NOT_RUN,
           "requested_edge": edge_want["label"], "requested_gpu": gpu_want["label"]}
    if not edge or not gpu:
        return out
    ids = sorted(set(edge["_preds"]) & set(gpu["_preds"]))
    if not ids:
        return out
    rows = [{"fold": cands[i]["fold"], "scene_id": cands[i]["scene_id"], "edge_conf": edge["_preds"][i][1],
             "edge_pred": edge["_preds"][i][0], "gpu_pred": gpu["_preds"][i][0], "label": bool(cands[i]["label"])}
            for i in ids]
    cv = cv_cutoff(rows)
    if cv["cv"] == "ok":
        cv["cells"] = _metric_cells(cv, cv["n"])
    else:
        cv["cells"] = {k: {"status": "undefined", "text": cv["cv"]} for k in ("precision", "recall", "f1")}
    labels = [r["label"] for r in rows]
    curve = cutoff_curve([r["edge_conf"] for r in rows], [r["edge_pred"] for r in rows],
                         [r["gpu_pred"] for r in rows], labels)
    for pt in curve:  # counts for the Wilson CIs: same decision rule as the sweep
        dec = [_decide(r["edge_conf"], r["edge_pred"], r["gpu_pred"], pt["cutoff"]) for r in rows]
        tp, fp, fn = _counts([d[0] for d in dec], labels)
        n_esc = sum(d[1] for d in dec)
        pt.update(tp=tp, fp=fp, fn=fn, n_escalated=n_esc, precision_ci=wilson(tp, tp + fp),
                  recall_ci=wilson(tp, tp + fn), escalation_rate_ci=wilson(n_esc, len(rows)))
    out.update(
        status="ok", n=len(ids), cv=cv,
        curve=curve,
        calibration=calibration([r["edge_conf"] for r in rows], [r["edge_pred"] == r["label"] for r in rows]),
    )
    return out


# ---------- watcher recall ----------

def _watcher_recall(recall: dict | None) -> dict:
    if not recall:
        return {"status": NOT_RUN, "datasets": {}}
    return {"status": "ok", "datasets": {k: v | {"recall_ci": wilson(v["matched"], v["n"])} for k, v in recall.items()}}


# ---------- per-event ----------

def _cand_obj(row: dict) -> Candidate:
    return Candidate(id=row["id"], clip_id=row["clip_id"], t=row["t"], box=Box(**row["box"]),
                     frame_index=row.get("frame_index", 0))


def _derived_events(groups, cands, gt, dataset_of) -> list[dict]:
    out = []
    for g in groups:
        base = {"name": _name(g), "note": DERIVED_NOTE}
        if g["status"] != "ok" or any(i not in g["_preds"] for i in cands):
            out.append(base | {"status": "incomplete", "text": f"incomplete (predictions for {len(g['_preds'])}/{len(cands)} candidates)"})
            continue
        by_clip: dict[tuple[str, str], list[Event]] = {}
        for i, r in cands.items():
            key = (dataset_of.get(r["clip_id"], "unknown"), r["clip_id"])
            by_clip.setdefault(key, []).append(
                Event(candidate=_cand_obj(r), alert=g["_preds"][i][0], decided_by="edge"))
        m = per_event(by_clip, gt, Settings())
        out.append(base | {"status": "ok", "n_alerts": m["n_alerts"], "duplicates": m["duplicates"],
                           **_metric_cells(m, len({(g_.dataset, g_.clip_id) for g_ in gt}))})
    return out


def _alert_latency(mode: str, used: list[tuple[str, list[Event]]]) -> list[dict]:
    """p50/p95 of `timings.total_ms` over alerts, by `decided_by` and by where the run was measured."""
    vals: dict[tuple[str, str], list[float]] = {}
    for where, evs in used:
        for e in evs:
            ms = e.timings.get("total_ms")
            if e.alert and ms is not None:
                vals.setdefault((e.decided_by, where), []).append(float(ms))
    return [{"mode": mode, "decided_by": k[0], "bucket": k[1], **_lat_stats(v)} for k, v in sorted(vals.items())]


def _fold_verified(meta: dict, k: int | None) -> bool:
    """The run's edge server served the model that held out the clip's fold k."""
    if k is None:
        return False
    served = meta.get("served_models")
    return names_match_fold(served if isinstance(served, list) else None, k) or (
        meta.get("model_check") == "passed" and meta.get("trained_fold") == k)


def _e2e(runs: Path, gt: list[GtEvent], dataset_of: dict[str, str], fold_of: dict[str, int],
         skips: Skips) -> tuple[list[dict], list[dict]]:
    """Only fold-verified runs feed the headline metrics and latency; the others are listed and counted."""
    per_mode: dict[str, dict[tuple, tuple]] = {"cascade": {}, "edge-only": {}, "unknown mode": {}}
    run_rows: dict[str, list[dict]] = {"cascade": [], "edge-only": [], "unknown mode": []}
    for rj in sorted((runs / "e2e").glob("*/run.json")):
        meta = _read_json(rj, skips, "e2e run.json")
        if meta is None:
            continue
        if not isinstance(meta, dict) or "clip_id" not in meta:
            skips.add("e2e run.json", "runs_missing_clip_id")
            continue
        evs = []
        for r in _read_jsonl(rj.parent / "events.jsonl", skips, "e2e events.jsonl"):
            try:
                evs.append(Event.model_validate(r))
            except ValueError:
                skips.add("e2e events.jsonl", "invalid_events")
        if meta.get("no_gpu") or ("gpu" in meta and meta["gpu"] is None):
            mode = "edge-only"
        elif isinstance(meta.get("gpu"), dict):
            mode = "cascade"
        else:
            mode = "unknown mode"
        key = (dataset_of.get(meta["clip_id"], "unknown"), meta["clip_id"])
        alerts = [e for e in evs if e.alert]
        edge_url = meta["edge"].get("base_url") if isinstance(meta.get("edge"), dict) else None
        fold = fold_of.get(meta["clip_id"])
        settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
        row = {"run": rj.parent.name, "mode": mode, "clip_id": meta["clip_id"], "date": meta.get("date"), "host": meta.get("host"),
               "bucket": bucket(meta.get("host"), edge_url), "fold": fold, "cutoff": settings.get("cutoff"),
               "fold_verified": _fold_verified(meta, fold),
               "n_events": len(evs), "n_alerts": len(alerts),
               "unverified": sum(e.decided_by == "unverified" for e in alerts),
               "overflow": sum(e.decided_by == "overflow" for e in alerts), "superseded": False}
        run_rows[mode].append(row)
        if not row["fold_verified"]:
            continue
        prev = per_mode[mode].get(key)
        if prev is None or (meta.get("date") or "", rj.parent.name) > prev[0]:
            if prev is not None:
                prev[2]["superseded"] = True
            per_mode[mode][key] = ((meta.get("date") or "", rj.parent.name), evs, row)
        else:
            row["superseded"] = True
    out, latency = [], []
    for mode, used in per_mode.items():
        latency += _alert_latency(mode, [(v[2]["bucket"], v[1]) for v in used.values()])
        if not run_rows[mode]:
            if mode != "unknown mode":
                out.append({"mode": mode, "status": NOT_RUN})
            continue
        n_unv = sum(not r["fold_verified"] for r in run_rows[mode])
        if not used:
            out.append({"mode": mode, "status": NO_VERIFIED, "runs": run_rows[mode], "n_fold_unverified": n_unv})
            continue
        events_by_clip = {k: v[1] for k, v in used.items()}
        scoped = [g for g in gt if (g.dataset, g.clip_id) in events_by_clip]  # only clips that were actually run
        m = per_event(events_by_clip, scoped, Settings())
        counted = [r for r in run_rows[mode] if r["fold_verified"] and not r["superseded"]]
        out.append({"mode": mode, "status": "ok", "runs": run_rows[mode], "n_fold_unverified": n_unv,
                    "n_alerts": m["n_alerts"], "duplicates": m["duplicates"],
                    "unverified": sum(r["unverified"] for r in counted), "overflow": sum(r["overflow"] for r in counted),
                    **_metric_cells(m, len(events_by_clip))})
    return out, latency


# ---------- ablations ----------

def _ablations(groups: list[dict]) -> list[dict]:
    by_key = {(g["label"], g["quant"], g["input"], g["tiled"], g["finetuned"]): g for g in groups}

    def delta(a: dict, b: dict, title: str) -> dict:
        fa, fb = a.get("f1"), b.get("f1")
        d = None
        if a["status"] == "ok" and b["status"] == "ok" and a["metrics"]["f1"] is not None and b["metrics"]["f1"] is not None:
            d = a["metrics"]["f1"] - b["metrics"]["f1"]
        return {"group": title, "a": _name(a), "b": _name(b), "a_f1": fa, "b_f1": fb, "delta_f1": d}

    specs = [
        ("crop vs full", lambda: [(by_key[k], by_key[k[:2] + ("full",) + k[3:]], f"{k[0]} {k[1]} {'tiled' if k[3] else 'single'}")
                                  for k in sorted(by_key) if k[2] == "crop" and k[:2] + ("full",) + k[3:] in by_key]),
        ("single vs tiled", lambda: [(by_key[k], by_key[k[:3] + (True,) + k[4:]], f"{k[0]} {k[1]} {k[2]}")
                                     for k in sorted(by_key) if not k[3] and k[:3] + (True,) + k[4:] in by_key]),
        ("base vs fine-tuned 500M", lambda: [
            (by_key[(k[0].replace(BASE_PREFIX[0], BASE_PREFIX[1], 1),) + k[1:4] + (False,)], by_key[k],
             f"{k[0]} {k[1]} {k[2]} {'tiled' if k[3] else 'single'}")
            for k in sorted(by_key) if k[4] and k[0].startswith(BASE_PREFIX[0])
            and (k[0].replace(BASE_PREFIX[0], BASE_PREFIX[1], 1),) + k[1:4] + (False,) in by_key]),
        ("Q4_K_M vs Q8_0", lambda: [(by_key[k], by_key[(k[0], "Q8_0") + k[2:]], f"{k[0]} {k[2]} {'tiled' if k[3] else 'single'}")
                                    for k in sorted(by_key) if k[1] == "Q4_K_M" and (k[0], "Q8_0") + k[2:] in by_key]),
    ]
    out = []
    for name, pairs in specs:
        ps = [delta(a, b, t) for a, b, t in pairs()]
        msg = NOT_RUN
        if not ps and name.startswith("base vs") and any(g["finetuned"] for g in groups):
            msg = "no base/ft pair found (naming convention ft-X ↔ base-X)"
        out.append({"ablation": name, "status": "ok" if ps else msg, "pairs": ps})
    return out


# ---------- plot ----------

def _plot(groups, bench, out_png: Path) -> dict | None:
    """x only from a bench carrying explicit model_label+quant (Pi rule), joined to (label, quant, crop, single)."""
    p50: dict[tuple[str, str], tuple[int, float]] = {}
    for r in bench["rows"]:
        if r["pi"] and r["labelled"] and r["pi"]["p50"] is not None:
            k = (r["label"], r["quant"])
            if k not in p50 or (r["pi"]["n"] or 0) > p50[k][0]:
                p50[k] = (r["pi"]["n"] or 0, r["pi"]["p50"])
    pts = [{"label": g["label"], "name": _name(g), "x_pi_p50_ms": p50[(g["label"], g["quant"])][1], "y_f1": g["metrics"]["f1"]}
           for g in groups if g["status"] == "ok" and g["input"] == "crop" and not g["tiled"]
           and (g["label"], g["quant"]) in p50 and g["metrics"]["f1"] is not None]
    if out_png.exists():
        out_png.unlink()  # never leave a stale figure next to a report that says "not yet run"
    if not pts:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([p["x_pi_p50_ms"] for p in pts], [p["y_f1"] for p in pts])
    for p in pts:
        ax.annotate(p["name"], (p["x_pi_p50_ms"], p["y_f1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Pi p50 latency (ms, bench, aarch64 + local server)")
    ax.set_ylabel("per-candidate F1")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return {"file": out_png.name, "points": pts}


# ---------- build ----------

def build_report(runs_dir, out_md, out_json, data_dir="data/work", cascade_edge: str = DEFAULT_EDGE["label"],
                 cascade_gpu: str = DEFAULT_GPU["label"]) -> dict:
    runs, data = Path(runs_dir), Path(data_dir)
    out_md, out_json = Path(out_md), Path(out_json)
    skips = Skips()
    gt = load_gt(data / "gt.csv") if (data / "gt.csv").exists() else []
    dataset_of = {g.clip_id: g.dataset for g in gt}
    folds = _read_json(data / "folds.json", skips, "folds.json")
    folds = folds if isinstance(folds, dict) else {}
    fold_of = {g.clip_id: folds[g.scene_id] for g in gt if isinstance(folds.get(g.scene_id), int)}
    cand_rows = _read_jsonl(data / "candidates" / "candidates.jsonl", skips, "candidates.jsonl")
    cands = {r["id"]: r for r in cand_rows}
    n_folds = max((r["fold"] for r in cand_rows), default=-1) + 1
    recall = (_read_json(data / "candidates" / "watcher_recall.json", skips, "watcher_recall.json")
              or _read_json(data / "watcher_recall.json", skips, "watcher_recall.json"))

    groups = _group_evals(_load_evals(runs, skips)) if cands else []  # no candidates: nothing can be scored
    for g in groups:
        _score_group(g, cands, n_folds)
    bench = _load_bench(runs, skips)

    edge_want = dict(DEFAULT_EDGE, label=cascade_edge)
    gpu_want = dict(DEFAULT_GPU, label=cascade_gpu)
    e2e, e2e_latency = _e2e(runs, gt, dataset_of, fold_of, skips)
    rep = {
        "caveat": {"n_gt_events": len(gt), "n_scenes": len({g.scene_id for g in gt}), "n_candidates": len(cands)},
        "per_candidate": {"rows": groups if (groups and cands) else [], "status": "ok" if (groups and cands) else NOT_RUN},
        "watcher_recall": _watcher_recall(recall),
        "per_event": {"e2e": e2e, "e2e_latency": e2e_latency,
                      "derived": _derived_events(groups, cands, gt, dataset_of) if groups and gt and cands else []},
        "cascade": _cascade(groups, cands, edge_want, gpu_want),
        "bench": bench,
        "eval_latency": _eval_latency(groups),
        "ablations": _ablations(groups),
    }
    rep["skipped_input"] = skips.counts
    rep["plot"] = _plot(groups, bench, out_md.parent / "quality_vs_speed.png")
    rep["sources"] = _sources(runs, groups, bench, rep["per_event"]["e2e"])
    rep = _clean(rep)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    out_md.write_text(render_md(rep), encoding="utf-8")
    return rep


def _sources(runs: Path, groups, bench, e2e) -> dict:
    hosts, dates = {}, set()
    def add(h):
        if h:
            hosts[(h.get("machine"), h.get("node"), h.get("cpu"))] = h
    for g in groups:
        for e in g["_evals"]:
            if (e["dir"] / "preds.jsonl").exists():
                dates.add(f"eval {_mtime(e['dir'] / 'preds.jsonl')} (file modified)")
            for r in e["preds"]:
                add(r.get("host"))
    for r in bench["rows"]:
        add(r["host"])
        dates.add(f"bench {r['date']} (file modified)")
    for m in e2e:
        for r in m.get("runs", []):
            add(r["host"])
            if r["date"]:
                dates.add(f"e2e {r['date']}")
    return {"hosts": sorted(hosts.values(), key=lambda h: str(h)), "dates": sorted(d for d in dates if d)}


# ---------- markdown ----------

def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def _timing(v) -> str:
    return "not recorded" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{v:.1f}"


def _lat_cell(s: dict | None) -> str:
    return NOT_RUN if not s else f"p50 {s['p50']:.1f} / p95 {s['p95']:.1f} ms (n={s['n']})"


def render_md(rep: dict) -> str:
    c, src = rep["caveat"], rep["sources"]
    L = ["# Edge VLM abandoned-object monitor: report", "",
         f"> **Caveat: small test set: {c['n_gt_events']} GT events across {c['n_scenes']} scenes** "
         f"({c['n_candidates']} labelled candidates). Intervals are wide; every figure shows its n and a 95% CI.",
         f"> Run dates: {'; '.join(src['dates']) or NOT_RUN}.",
         "> Hosts seen: " + ("; ".join(f"{h['machine']} / {h['node']} / {h['cpu']}" for h in src["hosts"]) or NOT_RUN) + ".",
         *[f"> **Data problem: {x}.**" for x in Skips_lines(rep["skipped_input"])],
         "> Pi columns hold only measurements from an aarch64 client talking to a local server; anything else is "
         "labelled laptop or unattributed (remote server).", ""]
    L += ["## Per-candidate accuracy", ""]
    pc = rep["per_candidate"]["rows"]
    if not pc:
        L += [NOT_RUN, ""]
    else:
        rows = [[_name(g), fmt_cell(g["precision"]), fmt_cell(g["recall"]), fmt_cell(g["f1"]),
                 "-" if g["n_errors"] is None else str(g["n_errors"])] for g in pc]
        L += _table(["config", "precision", "recall", "F1", "n_errors"], rows)
        if any(g.get("skipped_model_check") for g in pc):
            L += ["Footnote: for at least one fine-tuned row a fold's model check was skipped (`--skip-model-check`): "
                  "the served model's fold was not verified.", ""]
        L += ["Error rows are excluded from the metrics and counted in `n_errors`.", ""]
    L += ["## Per-event end-to-end accuracy", ""]
    rows = []
    for m in rep["per_event"]["e2e"]:
        if m["status"] != "ok":
            rows.append([m["mode"], m["status"], m["status"], m["status"], "-", "-", "-"])
        else:
            rows.append([m["mode"], fmt_cell(m["precision"]), fmt_cell(m["recall"]), fmt_cell(m["f1"]),
                         str(m["n_alerts"]), str(m["unverified"]), str(m["overflow"])])
    for d in rep["per_event"]["derived"]:
        if d["status"] != "ok":
            rows.append([f"{d['name']} ({d['note']})", d["text"], d["text"], d["text"], "-", "-", "-"])
        else:
            rows.append([f"{d['name']} ({d['note']})", fmt_cell(d["precision"]), fmt_cell(d["recall"]), fmt_cell(d["f1"]),
                         str(d["n_alerts"]), "-", "-"])
    L += _table(["mode", "precision", "recall", "F1", "alerts", "unverified", "overflow"], rows)
    def note(r):
        return "fold unverified" if not r["fold_verified"] else "superseded" if r["superseded"] else ""

    run_rows = [[r["run"], m["mode"], r["clip_id"], "-" if r["fold"] is None else str(r["fold"]), str(r["date"] or "-"),
                 "-" if r["cutoff"] is None else f"{r['cutoff']:.2f}", str(r["n_alerts"]), str(r["unverified"]),
                 str(r["overflow"]), note(r)]
                for m in rep["per_event"]["e2e"] for r in m.get("runs", [])]
    if run_rows:
        L += ["### Per run", ""] + _table(["run", "mode", "clip", "fold", "date", "cutoff", "alerts", "unverified", "overflow",
                                           "note"], run_rows)
    n_unv = sum(m.get("n_fold_unverified", 0) for m in rep["per_event"]["e2e"])
    if n_unv:
        L += [f"Footnote: {n_unv} e2e runs are excluded from the headline as \"fold unverified\": the served model names "
              "did not contain `fold_<k>` for the clip's fold k, and the run's fold check (`--trained-fold k`) did not pass.", ""]
    L += ["Event cells: n is clips scored, pos is GT events. GPU-only has no e2e mode, so its row is derived.", ""]
    L += ["### Alert latency end to end (with and without escalation)", "",
          "`timings.total_ms` of each alert: from the watcher handing the candidate over to the final decision "
          "(queue wait included). Where: the run's host and edge server, by the Pi rule.", ""]
    lat = rep["per_event"]["e2e_latency"]
    if not lat:
        L += [NOT_RUN, ""]
    else:
        L += _table(["mode", "decided_by", "where", "latency"],
                    [[r["mode"], r["decided_by"], r["bucket"], _lat_cell(r)] for r in lat])
    L += ["## Watcher recall", ""]
    wr = rep["watcher_recall"]
    if wr["status"] != "ok":
        L += [NOT_RUN, ""]
    else:
        def rc(v):
            if v.get("recall") is None:
                return "undefined"
            ci = v.get("recall_ci")
            return f"{v['recall']:.2f} " + ("[CI undefined]" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]")

        L += _table(["dataset", "recall (95% Wilson CI)", "matched", "n"],
                    [[k, rc(v), str(v["matched"]), str(v["n"])] for k, v in sorted(wr["datasets"].items())])
    L += ["## Cutoff curve and cascade", ""]
    ca = rep["cascade"]
    if ca["status"] != "ok":
        L += [f"Edge row `{ca['edge_row'] or ca['requested_edge']}` + GPU row `{ca['gpu_row'] or ca['requested_gpu']}`: {NOT_RUN}", ""]
    else:
        cv = ca["cv"]
        L += [f"Cascade of `{ca['edge_row']}` and `{ca['gpu_row']}` on {ca['n']} candidates present in both.", ""]
        if cv["cv"] != "ok":
            L += [f"CV-chosen cutoff: {cv['cv']}.", ""]
        else:
            L += [f"CV-chosen cutoff (leave-one-fold-out): per fold {cv['per_fold_cutoffs']}, median {_num(cv['median_cutoff'], 2)}; "
                  f"escalation rate {_num(cv['escalation_rate'], 2)}.", ""]
        L += _table(["precision", "recall", "F1"], [[fmt_cell(cv["cells"][k]) for k in ("precision", "recall", "f1")]])
        L += ["Pooled sweep; the CV-chosen cutoff is reported separately.", ""]

        def ci_cell(p, k):
            v, ci = p[k], p[k + "_ci"]
            if v is None:
                return "undefined"
            return f"{v:.2f} " + ("[CI undefined]" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]")

        L += _table(["cutoff", "n", "escalation rate", "F1 (CI: see CV row)", "precision", "recall"],
                    [[f"{p['cutoff']:.2f}", str(p["n"]), ci_cell(p, "escalation_rate"),
                      "undefined" if p["f1"] is None else f"{p['f1']:.2f}", ci_cell(p, "precision"), ci_cell(p, "recall")]
                     for p in ca["curve"]])
        cal = ca["calibration"]
        L += ["### Calibration of edge confidence", "",
              f"ECE {_num(cal['ece'], 3) if cal['ece'] is not None else 'undefined'} (n={cal['n']}, {cal['n_missing']} without confidence)", ""]
        L += _table(["bin", "n", "mean confidence", "accuracy"],
                    [[f"{b['lo']:.1f}-{b['hi']:.1f}", str(b["n"]), "-" if b["n"] == 0 else f"{b['mean_conf']:.2f}",
                      "-" if b["n"] == 0 else f"{b['accuracy']:.2f}"] for b in cal["bins"]])
    L += ["## Pi latency, RAM and power (bench)", ""]
    br = rep["bench"]["rows"]
    if not br:
        L += [NOT_RUN, ""]
    else:
        def side(m, k):
            return NOT_RUN if m is None else _num(m[k], 1)
        L += _table(["bench", "label / quant", "Pi p50 ms", "Pi p95 ms", "Pi RSS MB", "Pi power W",
                     "laptop p50 ms", "laptop p95 ms", "laptop RSS MB", "laptop power W",
                     "server prompt_ms (median)", "server predicted_ms (median)", "n"],
                    [[r["file"], f"{r['label']} {r['quant'] or ''}".strip() if r["labelled"] else f"unlabelled ({r['model']})", side(r["pi"], "p50"), side(r["pi"], "p95"), side(r["pi"], "rss_mb"),
                      side(r["pi"], "power_w"), side(r["laptop"], "p50"), side(r["laptop"], "p95"),
                      side(r["laptop"], "rss_mb"), side(r["laptop"], "power_w"),
                      *[_timing(r["server_timings"].get(k)) for k in SPLIT_KEYS],
                      str((r["pi"] or r["laptop"] or {}).get("n", "-"))] for r in br])
        L += ["Server split from llama-server `timings`: `prompt_ms` is prompt + image encode, "
              "`predicted_ms` is decode (median over the bench requests).", ""]
        if rep["bench"]["unattributed"]:
            L += ["**unattributed (remote server)**: the client host cannot be attributed to the server, so these are never Pi numbers.", ""]
            L += _table(["bench", "model", "base_url", "p50 ms", "p95 ms", "RSS MB", "power W"],
                        [[u["file"], str(u["model"]), str(u["base_url"]), _num(u["p50"]), _num(u["p95"]), _num(u["rss_mb"]),
                          _num(u["power_w"])] for u in rep["bench"]["unattributed"]])
    L += ["### Latency seen during evaluation (per candidate row; tiled rows repeat their request's latency)", ""]
    el = rep["eval_latency"]["rows"]
    if not el:
        L += [NOT_RUN, ""]
    else:
        L += _table(["config", "Pi", "laptop", "unattributed (remote server)"],
                    [[r["name"], _lat_cell(r["pi"]), _lat_cell(r["laptop"]),
                      "-" if not r["unattributed"] else f"{r['unattributed']['n']} rows"] for r in el])
    L += ["## Ablation deltas (ΔF1 = first − second)", ""]
    for ab in rep["ablations"]:
        if ab["status"] != "ok":
            L += [f"- **{ab['ablation']}**: {ab['status']}"]
            continue
        L += [f"- **{ab['ablation']}**"]
        for p in ab["pairs"]:
            d = "undefined/incomplete" if p["delta_f1"] is None else f"{p['delta_f1']:+.2f}"
            L += [f"  - {p['group']}: ΔF1 {d}; {p['a']}: {fmt_cell(p['a_f1'])}; {p['b']}: {fmt_cell(p['b_f1'])}"]
    L += ["", "## Quality vs speed", ""]
    if rep["plot"] is None:
        L += [f"`quality_vs_speed.png`: {NOT_RUN} (needs a Pi bench and a per-candidate F1 for the same model label).", ""]
    else:
        L += [f"![quality vs speed]({rep['plot']['file']})", "",
              "x is the Pi p50 bench latency for the same model label and quantisation (crop, single rows only); "
              "y is per-candidate F1.", ""]
    return "\n".join(L)
