import json
import re
from pathlib import Path

import pytest

from edgewatch.cli import main
from edgewatch.data.gt import GtEvent, write_gt
from edgewatch.eval.report import build_report
from edgewatch.schemas import Box

PI = {"machine": "aarch64", "node": "pi", "cpu": "Cortex-A76"}
X86 = {"machine": "x86_64", "node": "laptop", "cpu": "Ryzen"}
LOCAL = "http://localhost:8080/v1"
REMOTE = "http://laptop.local:8081/v1"


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def make_data(data: Path, n_folds: int = 2) -> list[dict]:
    """2 clips per fold; 2 candidates per clip (first matches GT, second is a negative)."""
    gt, rows = [], []
    for f in range(n_folds):
        clip = f"c{f}"
        gt.append(GtEvent(dataset="abodaX", clip_id=clip, scene_id=f"s{f}", event_t_s=40.0, box=Box(x=10, y=10, w=20, h=20)))
        for j, (t, lab) in enumerate([(40.0, True), (5.0, False)]):
            rows.append({"id": f"{clip}:{j}", "clip_id": clip, "t": t, "box": {"x": 10, "y": 10, "w": 20, "h": 20},
                         "frame_index": j, "label": lab, "scene_id": f"s{f}", "fold": f,
                         "crop_path": "x.png", "full_path": "y.png"})
    data.mkdir(parents=True, exist_ok=True)
    write_gt(data / "gt.csv", gt)
    (data / "candidates").mkdir(exist_ok=True)
    (data / "candidates" / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write_json(data / "candidates" / "watcher_recall.json", {"abodaX": {"recall": 1.0, "matched": n_folds, "n": n_folds}})
    return rows


def add_eval(runs: Path, name: str, rows: list[dict], *, label="base-500m", quant="Q4_K_M", input="crop", tiled=False,
             base_url=LOCAL, host=PI, trained_fold=None, model_check=None, error_ids=(), fold=None, preds=None):
    cfg = {"name": name, "model_label": label, "quant": quant, "input": input, "tiled": tiled, "fold": fold,
           "trained_fold": trained_fold, "model": "edge", "base_url": base_url, "served_models": None,
           "model_check": model_check}
    write_json(runs / "eval" / name / "config.json", cfg)
    out = []
    for r in rows:
        if fold is not None and r["fold"] != fold:
            continue
        err = r["id"] in error_ids
        pred = r["label"] if preds is None else preds[r["id"]]
        out.append({"id": r["id"], "config": cfg, "fold": r["fold"], "trained_fold": trained_fold,
                    "verdict": None if err else {"abandoned": pred, "description": "d", "confidence": 0.9, "model": "m",
                                                 "latency_ms": 1.0, "server_timings": None},
                    "confidence": None if err else 0.9, "latency_ms": 100.0, "n_cells": 1, "server_timings": None,
                    "host": host, "error": "boom" if err else None})
    (runs / "eval" / name / "preds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")


def add_bench(runs: Path, name: str, *, host=PI, base_url=LOCAL, p50=250.0, power="not measured", model="edge", **extra):
    write_json(runs / "bench" / f"{name}.json", {
        "host": host, "model": model, "base_url": base_url, "n": 20, "warmup": 1,
        "latency_ms": {"p50": p50, "p95": p50 * 2}, "server_timings": {}, "peak_rss_mb": 900.0, "power_w": power} | extra)


def run_report(tmp_path, **kw):
    runs, data = tmp_path / "runs", tmp_path / "data"
    runs.mkdir(exist_ok=True)
    md, js = runs / "report.md", runs / "report.json"
    build_report(runs, md, js, data_dir=data, **kw)
    return md.read_text(encoding="utf-8"), json.loads(js.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))


def test_missing_runs_say_not_yet_run(tmp_path):
    make_data(tmp_path / "data")
    md, rep = run_report(tmp_path)
    assert md.count("not yet run") >= 6
    assert "small test set: 2 GT events across 2 scenes" in md
    assert not (tmp_path / "runs" / "quality_vs_speed.png").exists()
    assert rep["plot"] is None


def test_x86_bench_never_in_pi_column(tmp_path):
    make_data(tmp_path / "data")
    add_bench(tmp_path / "runs", "lap", host=X86, p50=123.0)
    md, rep = run_report(tmp_path)
    row = rep["bench"]["rows"][0]
    assert row["pi"] is None and row["laptop"]["p50"] == 123.0
    assert "123.0" in md and not (tmp_path / "runs" / "quality_vs_speed.png").exists()


def test_remote_base_url_never_in_pi_cell(tmp_path):
    make_data(tmp_path / "data")
    add_bench(tmp_path / "runs", "remote", host=PI, base_url=REMOTE, p50=77.0)
    md, rep = run_report(tmp_path)
    assert rep["bench"]["rows"][0]["pi"] is None
    assert rep["bench"]["unattributed"][0]["p50"] == 77.0
    assert "unattributed (remote server)" in md


def test_pi_bench_local_goes_to_pi(tmp_path):
    make_data(tmp_path / "data")
    add_bench(tmp_path / "runs", "pi", p50=250.0)
    _, rep = run_report(tmp_path)
    assert rep["bench"]["rows"][0]["pi"]["p50"] == 250.0


def test_power_not_measured_rendered(tmp_path):
    make_data(tmp_path / "data")
    add_bench(tmp_path / "runs", "pi")
    md, _ = run_report(tmp_path)
    assert "not measured" in md


def test_counts_and_ci_present_for_every_accuracy_cell(tmp_path):
    rows = make_data(tmp_path / "data")
    add_eval(tmp_path / "runs", "base", rows, preds={r["id"]: r["id"].endswith(":0") or r["clip_id"] == "c1" for r in rows})
    md, rep = run_report(tmp_path)
    section = md.split("## Per-candidate accuracy")[1].split("\n## ")[0]
    cells = [c for c in section.split("|") if "(n=" in c or "undefined" in c or "not yet run" in c]
    assert cells
    for c in cells:
        assert re.search(r"\d\.\d\d \[\d\.\d\d, \d\.\d\d\] \(n=\d+, pos=\d+\)", c) or "undefined" in c, c
    assert "(n=4, pos=2)" in section


def test_error_row_excluded_and_counted(tmp_path):
    rows = make_data(tmp_path / "data")
    add_eval(tmp_path / "runs", "base", rows, error_ids={"c0:1"})
    _, rep = run_report(tmp_path)
    g = rep["per_candidate"]["rows"][0]
    assert g["n_errors"] == 1 and g["n"] == 3


def test_pooled_finetuned_incomplete_folds(tmp_path):
    rows = make_data(tmp_path / "data")
    add_eval(tmp_path / "runs", "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    md, rep = run_report(tmp_path)
    g = rep["per_candidate"]["rows"][0]
    assert g["status"] == "incomplete" and g["f1"]["text"] == "incomplete (folds 1/2)"
    assert "incomplete (folds 1/2)" in md


def test_pooled_finetuned_complete_with_skipped_footnote(tmp_path):
    rows = make_data(tmp_path / "data")
    add_eval(tmp_path / "runs", "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    add_eval(tmp_path / "runs", "ft1", rows, label="ft-500m", trained_fold=1, fold=1, model_check="skipped")
    md, rep = run_report(tmp_path)
    g = rep["per_candidate"]["rows"][0]
    assert g["status"] == "ok" and g["n"] == 4 and g["skipped_model_check"]
    assert "model check was skipped" in md


def test_derived_per_event_row_is_labelled(tmp_path):
    rows = make_data(tmp_path / "data")
    add_eval(tmp_path / "runs", "base", rows)
    md, rep = run_report(tmp_path)
    d = rep["per_event"]["derived"][0]
    assert d["note"] == "derived from per-candidate predictions"
    assert d["f1"]["value"] == 1.0
    assert "derived from per-candidate predictions" in md


def test_e2e_groups_and_unverified_counts(tmp_path):
    make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    cand = {"id": "c0:0", "clip_id": "c0", "t": 40.0, "box": {"x": 10, "y": 10, "w": 20, "h": 20}, "frame_index": 0}
    ev = {"candidate": cand, "edge": None, "gpu": None, "alert": True, "decided_by": "unverified", "timings": {}}
    (runs / "e2e" / "a").mkdir(parents=True)
    (runs / "e2e" / "a" / "events.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
    write_json(runs / "e2e" / "a" / "run.json", {"clip_id": "c0", "gpu": {"model": "g", "base_url": REMOTE}, "host": PI,
                                                  "edge": {"model": "e", "base_url": LOCAL}, "date": "2026-12-01T10:00:00+00:00"})
    (runs / "e2e" / "b").mkdir(parents=True)
    (runs / "e2e" / "b" / "events.jsonl").write_text("", encoding="utf-8")
    write_json(runs / "e2e" / "b" / "run.json", {"clip_id": "c1", "gpu": None, "host": PI, "date": "2026-12-02T10:00:00+00:00"})
    _, rep = run_report(tmp_path)
    modes = {m["mode"]: m for m in rep["per_event"]["e2e"]}
    assert modes["cascade"]["unverified"] == 1 and modes["cascade"]["recall"]["value"] == 1.0
    assert modes["edge-only"]["recall"]["value"] == 0.0


def test_ablation_and_cascade_and_plot(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    add_eval(runs, "ft1", rows, label="ft-500m", trained_fold=1, fold=1, model_check="passed")
    add_eval(runs, "gpu", rows, label="gpu-7b", base_url=REMOTE, host=X86)
    add_eval(runs, "full", rows, label="ft-500m", input="full", trained_fold=0, fold=0, model_check="passed")
    add_bench(runs, "ft-500m", model="edge", p50=300.0)
    md, rep = run_report(tmp_path)
    assert rep["cascade"]["status"] == "ok" and rep["cascade"]["cv"]["n"] == 4
    assert rep["cascade"]["calibration"]["ece"] is not None
    assert (runs / "quality_vs_speed.png").exists()
    assert rep["plot"]["points"][0]["x_pi_p50_ms"] == 300.0
    crop_vs_full = rep["ablations"][0]
    assert crop_vs_full["pairs"][0]["delta_f1"] is None  # full is incomplete
    # gpu latency was served remotely: never a Pi number
    gpu_lat = [r for r in rep["eval_latency"]["rows"] if r["label"] == "gpu-7b"][0]
    assert gpu_lat["pi"] is None and gpu_lat["unattributed"]["n"] == 4


def test_cli_report(tmp_path):
    make_data(tmp_path / "data")
    (tmp_path / "runs").mkdir()
    rc = main(["report", "--runs", str(tmp_path / "runs"), "--data", str(tmp_path / "data"),
               "--out", str(tmp_path / "runs" / "report.md")])
    assert rc == 0 and (tmp_path / "runs" / "report.json").exists()
