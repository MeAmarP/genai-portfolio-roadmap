import json
from pathlib import Path

import pytest

from edgewatch.cli import main
from edgewatch.replay import CLIP_KEYS, EVENT_KEYS, NOT_RUN, build_replay, excerpt_window, ffmpeg_cmd

LIC = """datasets:
  - {name: pets2006, url: "http://open.example/d", redistribution: allowed}
  - {name: aboda, url: "http://closed.example/d", redistribution: forbidden}
  - {name: cdnet_iom, url: "http://vague.example/d", redistribution: unknown}
"""
PROBE = {"w": 1280, "h": 720, "fps": 25.0, "fps_assumed": False}


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"mp4")


def ev(clip, t, by="edge", crop=None):
    verdict = {"abandoned": True, "description": "bag", "confidence": 0.9, "model": "m", "latency_ms": 5.0}
    return {"candidate": {"id": f"{clip}:{t}", "clip_id": clip, "t": t, "box": {"x": 1, "y": 2, "w": 3, "h": 4}, "frame_index": 0},
            "edge": verdict, "gpu": None, "alert": True, "decided_by": by, "timings": {"edge_ms": 5.0}, "crop_path": crop}


@pytest.fixture
def world(tmp_path):
    lic = tmp_path / "LICENSES.yaml"
    lic.write_text(LIC)
    raw = tmp_path / "raw"
    for ds, clip in (("pets2006", "a"), ("aboda", "b"), ("cdnet_iom", "c")):
        (raw / ds).mkdir(parents=True)
    crop = tmp_path / "crop.png"
    crop.write_bytes(b"png")
    e2e = tmp_path / "e2e"
    for clip, evs in {"a": [ev("a", 30.0, crop=str(crop)), ev("a", 50.0, "escalated")],
                      "b": [ev("b", 12.0, crop=str(crop))], "c": [ev("c", 8.0)], "d": [ev("d", 8.0)]}.items():
        d = e2e / f"run-{clip}"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"clip_id": clip, "date": "2026-01-01"}))
        (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    for ds, clip in (("pets2006", "a"),):
        (raw / ds / f"{clip}.avi").write_bytes(b"x")
    index = {"a": "pets2006", "b": "aboda", "c": "cdnet_iom"}  # d: not in the index
    return dict(e2e=e2e, lic=lic, raw=raw, index=index, out=tmp_path / "site")


def run(w, runner=None, **kw):
    runner = runner or FakeRunner()
    s = build_replay(w["e2e"], w["lic"], w["index"], w["out"], raw_dir=w["raw"], runner=runner,
                     prober=lambda src: PROBE, **kw)
    return s, runner, json.loads((w["out"] / "data" / "clips.json").read_text())


def test_forbidden_dataset_has_no_video(world):
    summary, runner, clips = run(world)
    by = {c["id"]: c for c in clips}
    assert by["b"]["video"] is None and by["b"]["events"][0]["crop"] is None
    assert len(runner.calls) == 1 and "a.avi" in runner.calls[0][runner.calls[0].index("-i") + 1]
    assert not (world["out"] / "media" / "b.mp4").exists()
    assert not (world["out"] / "media" / "crops" / "b").exists()
    assert summary["n_events"] == 5  # forbidden events still counted
    assert summary["n_clips_with_video"] == 1


def test_unknown_licence_treated_forbidden(world):
    _, runner, clips = run(world)
    by = {c["id"]: c for c in clips}
    assert by["c"]["video"] is None  # redistribution: unknown
    assert by["d"]["video"] is None and by["d"]["dataset"] == "unknown"  # not in the register at all
    assert by["d"]["citation"] == "unknown — unknown source"
    assert all("c.avi" not in " ".join(c) and "d." not in " ".join(c) for c in runner.calls)


def test_clips_json_schema(world):
    _, _, clips = run(world)
    for c in clips:
        assert set(c) == set(CLIP_KEYS)
        for e in c["events"]:
            assert set(e) == set(EVENT_KEYS)
    a = next(c for c in clips if c["id"] == "a")
    assert a["video"] == "media/a.mp4" and a["dataset"] == "pets2006"
    assert a["citation"] == "pets2006 — http://open.example/d"
    assert (a["frame_w"], a["frame_h"], a["video_offset_s"]) == (1280, 720, 20.0)
    assert a["events"][0]["crop"] == "media/crops/a/000.png" and (world["out"] / a["events"][0]["crop"]).read_bytes() == b"png"
    assert a["events"][0]["t"] == 30.0  # source time, not excerpt time
    assert a["events"][1]["crop"] is None  # crop_path was None
    assert (world["out"] / "media" / "a.mp4").exists()


def test_cascade_run_beats_newer_edge_only_run(world):
    for name, date, gpu, t in (("run-a-cascade", "2026-01-02", {"model": "gpu", "base_url": "x"}, 77.0),
                               ("run-a-edgeonly", "2026-03-01", None, 11.0)):
        d = world["e2e"] / name
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"clip_id": "a", "date": date, "gpu": gpu}))
        (d / "events.jsonl").write_text(json.dumps(ev("a", t)) + "\n")
    _, _, clips = run(world)
    a = next(c for c in clips if c["id"] == "a")
    assert [e["t"] for e in a["events"]] == [77.0]


def test_excerpt_window_bounds():
    assert excerpt_window([30.0, 50.0]) == (20.0, 60.0)
    assert excerpt_window([4.0]) == (0.0, 14.0)  # clamped at the start


def test_ffmpeg_args_video_and_sequence(tmp_path):
    cmd, off = ffmpeg_cmd("pets2006", "/r/x.avi", 20.0, 60.0, 25.0, tmp_path / "o.mp4")
    assert cmd[cmd.index("-ss") + 1] == "20.000" and cmd[cmd.index("-to") + 1] == "60.000" and off == 20.0
    assert cmd.index("-ss") < cmd.index("-i")
    cmd, off = ffmpeg_cmd("cdnet_iom", "/r/in%06d.jpg", 20.0, 60.0, 30.0, tmp_path / "o.mp4")
    assert cmd[cmd.index("-framerate") + 1] == "30" and cmd[cmd.index("-start_number") + 1] == "601" and off == 20.0
    for c in (cmd,):
        assert "-an" in c and "scale=640:-2" in c and "libx264" in c and "yuv420p" in c and "+faststart" in c


def test_summary_not_yet_run_without_report_and_video_url(world):
    s, _, _ = run(world)
    for k in ("cascade_per_event_f1", "escalation_rate", "pi_p50_latency_ms", "hosts", "small_test_set"):
        assert s[k] == NOT_RUN
    assert s["video_url"] is None and s["generated_at"]
    assert json.loads((world["out"] / "data" / "summary.json").read_text()) == s


def test_summary_from_report(world):
    f1 = {"status": "ok", "value": 0.5, "ci": [0.2, 0.8], "n": 4, "pos": 3}
    report = {"per_event": {"e2e": [{"mode": "edge-only", "status": "ok", "f1": {"value": 0.1}},
                                    {"mode": "cascade", "status": "ok", "f1": f1}]},
              "cascade": {"status": "ok", "requested_edge": "ft-500m", "cv": {"escalation_rate": 0.25}},
              "bench": {"rows": [{"label": "ft-500m", "quant": "Q4_K_M", "pi": None, "laptop": {"p50": 9}},
                                 {"label": "ft-500m", "quant": "Q4_K_M", "pi": {"p50": 812.0}, "laptop": None}]},
              "sources": {"hosts": [{"machine": "aarch64", "node": "pi", "cpu": "A76"}]},
              "caveat": {"n_gt_events": 7, "n_scenes": 3, "n_candidates": 40}}
    s, _, _ = run(world, report=report, video_url="http://v")
    assert s["cascade_per_event_f1"] == f1 and s["escalation_rate"] == 0.25 and s["pi_p50_latency_ms"] == 812.0
    assert s["hosts"][0]["machine"] == "aarch64" and s["small_test_set"]["n_gt_events"] == 7
    assert s["video_url"] == "http://v"


def test_cli_replay(world, tmp_path, capsys):
    out = tmp_path / "cli-site"
    # no gt file, no report: no clip has a known dataset, so every clip is forbidden and ffmpeg never runs
    assert main(["replay", "--e2e", str(world["e2e"]), "--report", str(tmp_path / "none.json"),
                 "--gt", str(tmp_path / "none.csv"), "--out", str(out), "--video-url", "http://v"]) == 0
    assert json.loads((out / "data" / "summary.json").read_text())["video_url"] == "http://v"
    assert "0 with footage" in capsys.readouterr().out


def test_stale_media_purged_before_build(world):
    stale = world["out"] / "media" / "x.mp4"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    (world["out"] / "media" / "crops" / "b").mkdir(parents=True)
    (world["out"] / "media" / "crops" / "b" / "000.png").write_bytes(b"old")
    world["index"]["x"] = "aboda"  # x is now a forbidden dataset
    d = world["e2e"] / "run-x"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"clip_id": "x", "date": "2026-01-01"}))
    (d / "events.jsonl").write_text(json.dumps(ev("x", 5.0)) + "\n")
    _, _, clips = run(world)
    assert not stale.exists()
    assert not (world["out"] / "media" / "crops" / "b").exists()
    assert next(c for c in clips if c["id"] == "x")["video"] is None
    assert (world["out"] / "media" / "a.mp4").exists()  # allowed footage is rebuilt


def test_crops_withheld_for_unknown_and_unindexed_clips(world, tmp_path):
    crop = tmp_path / "real_crop.png"
    crop.write_bytes(b"png")
    for clip in ("c", "d"):  # c: licence unknown; d: not in the clips index
        (world["e2e"] / f"run-{clip}" / "events.jsonl").write_text(json.dumps(ev(clip, 8.0, crop=str(crop))) + "\n")
    _, runner, clips = run(world)
    by = {c["id"]: c for c in clips}
    for clip in ("c", "d"):
        assert by[clip]["events"][0]["crop"] is None and by[clip]["video"] is None
        assert not (world["out"] / "media" / "crops" / clip).exists()
    assert len(runner.calls) == 1  # only the allowed clip a


def test_summary_pi_latency_matches_label_and_quant(world):
    report = {"cascade": {"status": "ok", "requested_edge": "ft-500m", "cv": {}},
              "bench": {"rows": [{"label": "ft-500m", "quant": "Q8_0", "pi": {"p50": 999.0}},
                                 {"label": "ft-500m", "quant": "Q4_K_M", "pi": {"p50": 812.0}}]}}
    s, _, _ = run(world, report=report)
    assert s["pi_p50_latency_ms"] == 812.0
