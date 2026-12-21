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
    write_json(data / "folds.json", {f"s{f}": f for f in range(n_folds)})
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


def served(k):
    return {"served_models": [f"models/fold_{k}/gguf/model-Q4_K_M.gguf"]}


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
                                                  "edge": {"model": "e", "base_url": LOCAL}, "date": "2026-12-01T10:00:00+00:00",
                                                  **served(0)})
    (runs / "e2e" / "b").mkdir(parents=True)
    (runs / "e2e" / "b" / "events.jsonl").write_text("", encoding="utf-8")
    write_json(runs / "e2e" / "b" / "run.json", {"clip_id": "c1", "gpu": None, "host": PI, "date": "2026-12-02T10:00:00+00:00",
                                                  "trained_fold": 1, "model_check": "passed", "served_models": ["edge"]})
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
    add_bench(runs, "b1", model="edge", p50=300.0, model_label="ft-500m", quant="Q4_K_M")
    md, rep = run_report(tmp_path)
    assert rep["cascade"]["status"] == "ok" and rep["cascade"]["cv"]["n"] == 4
    assert rep["cascade"]["calibration"]["ece"] is not None
    assert (runs / "quality_vs_speed.png").exists()
    assert rep["plot"]["points"][0]["x_pi_p50_ms"] == 300.0
    assert [p["name"] for p in rep["plot"]["points"]] == ["ft-500m Q4_K_M crop single"]
    assert "same model label and quantisation" in md and "does not record the quantisation" not in md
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


def test_unlabelled_or_mislabelled_bench_not_plotted(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "base", rows, label="base-500m")
    add_bench(runs, "base-500m", model="edge")  # file stem and served model match, but no explicit keys
    add_bench(runs, "other", model="edge", model_label="gpu-7b", quant="Q4_K_M")  # label has no eval row
    md, rep = run_report(tmp_path)
    assert rep["plot"] is None and not (runs / "quality_vs_speed.png").exists()
    assert {r["label"] for r in rep["bench"]["rows"]} == {"unlabelled", "gpu-7b"}
    assert "unlabelled" in md


def test_q8_tiled_full_points_get_no_x_from_q4_crop_bench(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "q4", rows, label="base-500m", quant="Q4_K_M")
    add_eval(runs, "q8", rows, label="base-500m", quant="Q8_0")
    add_eval(runs, "tiled", rows, label="base-500m", tiled=True)
    add_eval(runs, "full", rows, label="base-500m", input="full")
    add_bench(runs, "b", model_label="base-500m", quant="Q4_K_M")
    _, rep = run_report(tmp_path)
    assert [p["name"] for p in rep["plot"]["points"]] == ["base-500m Q4_K_M crop single"]


def test_curve_has_n_and_cis_and_label(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    add_eval(runs, "ft1", rows, label="ft-500m", trained_fold=1, fold=1, model_check="passed")
    add_eval(runs, "gpu", rows, label="gpu-7b")
    md, rep = run_report(tmp_path)
    pt = rep["cascade"]["curve"][0]
    assert pt["n"] == 4 and len(pt["precision_ci"]) == 2 and len(pt["recall_ci"]) == 2
    assert pt["escalation_rate"] == 0.0 and pt["escalation_rate_ci"][0] == 0.0 and pt["escalation_rate_ci"][1] > 0
    last = rep["cascade"]["curve"][-1]  # cutoff 1.0: edge conf 0.9 < 1.0, everything escalates
    assert last["escalation_rate"] == 1.0 and last["escalation_rate_ci"][1] == 1.0
    assert "Pooled sweep; the CV-chosen cutoff is reported separately." in md
    assert "F1 (CI: see CV row)" in md
    assert "1.00 [0.51, 1.00]" in md  # escalation rate 4/4 with its Wilson CI


def test_bad_input_is_counted_and_shown(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "base", rows)
    with (runs / "eval" / "base" / "preds.jsonl").open("a") as f:
        f.write("{torn\n")
    write_json(runs / "eval" / "nokeys" / "config.json", {"name": "nokeys"})
    (runs / "bench").mkdir()
    (runs / "bench" / "bad.json").write_text("{nope", encoding="utf-8")
    (runs / "e2e" / "a").mkdir(parents=True)
    (runs / "e2e" / "a" / "events.jsonl").write_text('{"alert": true}\n', encoding="utf-8")
    write_json(runs / "e2e" / "a" / "run.json", {"clip_id": "c0", "gpu": None})
    md, rep = run_report(tmp_path)
    s = rep["skipped_input"]
    assert s["eval preds.jsonl"]["malformed_lines"] == 1
    assert s["eval config.json"]["configs_missing_keys"] == 1
    assert s["bench json"]["unreadable_json_files"] == 1
    assert s["e2e events.jsonl"]["invalid_events"] == 1
    assert "1 malformed lines skipped in eval preds.jsonl" in md


def test_per_run_table_in_markdown(tmp_path):
    make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    cand = {"id": "c0:0", "clip_id": "c0", "t": 40.0, "box": {"x": 10, "y": 10, "w": 20, "h": 20}, "frame_index": 0}
    ev = {"candidate": cand, "alert": True, "decided_by": "overflow", "timings": {}}
    (runs / "e2e" / "a").mkdir(parents=True)
    (runs / "e2e" / "a" / "events.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
    write_json(runs / "e2e" / "a" / "run.json", {"clip_id": "c0", "gpu": None, "date": "2026-12-01",
                                                  "settings": {"cutoff": 0.35}, **served(0)})
    write_json(runs / "e2e" / "u" / "run.json", {"clip_id": "c1", "date": "2026-12-02", **served(1)})  # no gpu key
    (runs / "e2e" / "u" / "events.jsonl").write_text("", encoding="utf-8")
    md, rep = run_report(tmp_path)
    assert "| a | edge-only | c0 | 0 | 2026-12-01 | 0.35 | 1 | 0 | 1 |  |" in md
    assert "| u | unknown mode | c1 | 1 | 2026-12-02 | - |" in md


def test_missing_candidates_is_not_yet_run_and_requested_labels_shown(tmp_path):
    runs = tmp_path / "runs"
    (tmp_path / "data").mkdir()
    add_eval(runs, "base", [])
    md, rep = run_report(tmp_path, cascade_edge="my-edge", cascade_gpu="my-gpu")
    assert rep["per_candidate"]["status"] == "not yet run"
    assert "my-edge" in md and "my-gpu" in md


def test_unpaired_ft_says_no_pair(tmp_path):
    rows = make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    add_eval(runs, "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    add_eval(runs, "ft1", rows, label="ft-500m", trained_fold=1, fold=1, model_check="passed")
    md, _ = run_report(tmp_path)
    assert "no base/ft pair found (naming convention ft-X ↔ base-X)" in md


def test_cascade_cv_undefined_with_one_fold(tmp_path):
    rows = make_data(tmp_path / "data", n_folds=1)
    runs = tmp_path / "runs"
    add_eval(runs, "ft0", rows, label="ft-500m", trained_fold=0, fold=0, model_check="passed")
    add_eval(runs, "gpu", rows, label="gpu-7b")
    md, rep = run_report(tmp_path)
    assert rep["cascade"]["status"] == "ok" and rep["cascade"]["cv"]["cv"] == "undefined (fewer than 2 folds)"
    assert rep["cascade"]["cv"]["f1"] is None
    assert "CV-chosen cutoff: undefined (fewer than 2 folds)" in md


def test_watcher_recall_has_wilson_ci(tmp_path):
    make_data(tmp_path / "data")
    write_json(tmp_path / "data" / "candidates" / "watcher_recall.json", {"abodaX": {"recall": 0.5, "matched": 5, "n": 10}})
    md, rep = run_report(tmp_path)
    d = rep["watcher_recall"]["datasets"]["abodaX"]
    assert [round(x, 3) for x in d["recall_ci"]] == [0.237, 0.763]
    assert "| abodaX | 0.50 [0.24, 0.76] | 5 | 10 |" in md


def test_e2e_alert_latency_by_decided_by_and_bucket(tmp_path):
    make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    cand = {"id": "c0:0", "clip_id": "c0", "t": 40.0, "box": {"x": 10, "y": 10, "w": 20, "h": 20}, "frame_index": 0}
    evs = [{"candidate": cand, "alert": True, "decided_by": "edge", "timings": {"total_ms": ms}} for ms in (100.0, 200.0, 300.0)]
    evs += [{"candidate": cand, "alert": True, "decided_by": "escalated", "timings": {"total_ms": 900.0}},
            {"candidate": cand, "alert": False, "decided_by": "edge", "timings": {"total_ms": 5.0}},  # not an alert
            {"candidate": cand, "alert": True, "decided_by": "edge", "timings": {}}]  # no total_ms
    (runs / "e2e" / "a").mkdir(parents=True)
    (runs / "e2e" / "a" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    write_json(runs / "e2e" / "a" / "run.json", {"clip_id": "c0", "gpu": {"model": "g", "base_url": REMOTE}, "host": PI,
                                                  "edge": {"model": "e", "base_url": LOCAL}, "date": "2026-12-01", **served(0)})
    md, rep = run_report(tmp_path)
    lat = {(r["mode"], r["decided_by"], r["bucket"]): r for r in rep["per_event"]["e2e_latency"]}
    assert lat[("cascade", "edge", "pi")]["n"] == 3 and lat[("cascade", "edge", "pi")]["p50"] == 200.0
    assert lat[("cascade", "escalated", "pi")]["p95"] == 900.0
    assert "| cascade | escalated | pi | p50 900.0 / p95 900.0 ms (n=1) |" in md


def test_bench_table_has_server_timing_split(tmp_path):
    make_data(tmp_path / "data")
    add_bench(tmp_path / "runs", "pi", server_timings={"prompt_ms": 610.0, "predicted_ms": 140.5, "prompt_n": 900})
    md, rep = run_report(tmp_path)
    row = rep["bench"]["rows"][0]
    assert row["server_timings"]["prompt_ms"] == 610.0
    assert "server prompt_ms (median)" in md and "| 610.0 | 140.5 |" in md


def _e2e_run(runs, name, clip, meta, alert=True):
    cand = {"id": f"{clip}:0", "clip_id": clip, "t": 40.0, "box": {"x": 10, "y": 10, "w": 20, "h": 20}, "frame_index": 0}
    ev = {"candidate": cand, "alert": alert, "decided_by": "edge", "timings": {"total_ms": 50.0}}
    (runs / "e2e" / name).mkdir(parents=True)
    (runs / "e2e" / name / "events.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
    write_json(runs / "e2e" / name / "run.json", {"clip_id": clip, "gpu": {"model": "g", "base_url": REMOTE},
                                                   "date": "2026-12-01"} | meta)


def test_e2e_fold_unverified_runs_excluded_from_headline(tmp_path):
    make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    _e2e_run(runs, "good", "c0", served(0))  # c0 is scene s0 -> fold 0
    _e2e_run(runs, "wrong", "c1", served(0))  # c1 is fold 1, but fold 0's model was served
    _e2e_run(runs, "skipped", "c1", {"trained_fold": 1, "model_check": "skipped", "served_models": ["edge"]}, alert=False)
    _e2e_run(runs, "nolist", "c1", {"served_models": None})
    md, rep = run_report(tmp_path)
    m = {x["mode"]: x for x in rep["per_event"]["e2e"]}["cascade"]
    assert m["n_fold_unverified"] == 3
    assert m["recall"]["n"] == 1 and m["recall"]["pos"] == 1  # only clip c0 is scored
    rows = {r["run"]: r for r in m["runs"]}
    assert rows["good"]["fold_verified"] and not rows["wrong"]["fold_verified"]
    assert "| wrong | cascade | c1 | 1 | 2026-12-01 | - | 1 | 0 | 0 | fold unverified |" in md
    assert "3 e2e runs are excluded from the headline" in md
    assert [r["n"] for r in rep["per_event"]["e2e_latency"]] == [1]  # latency from verified runs only


def test_e2e_only_unverified_runs_gives_no_headline(tmp_path):
    make_data(tmp_path / "data")
    runs = tmp_path / "runs"
    _e2e_run(runs, "x", "c0", {"gpu": None, **served(1)})
    md, rep = run_report(tmp_path)
    m = {x["mode"]: x for x in rep["per_event"]["e2e"]}["edge-only"]
    assert m["status"] == "no fold-verified runs" and m["n_fold_unverified"] == 1
    assert "| x | edge-only | c0 | 0 |" in md
