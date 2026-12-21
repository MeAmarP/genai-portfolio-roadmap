import json
import time

import cv2
import numpy as np
import pytest

from edgewatch import cli, hostinfo
from edgewatch.config import Settings
from edgewatch.eventlog import read_events
from edgewatch.pipeline import run_source
from edgewatch.schemas import Verdict

FPS = 10
W, H = 160, 120


def _make_video(path, seconds=14, drop_at=2.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert vw.isOpened()
    rng = np.random.default_rng(0)
    base = (rng.integers(60, 100, (H, W, 1)) * np.ones((1, 1, 3))).astype(np.uint8)
    for i in range(int(seconds * FPS)):
        f = base.copy()
        if i / FPS >= drop_at:
            f[50:90, 60:100] = (20, 200, 240)
        vw.write(f)
    vw.release()


class NoPersons:
    delay = 0.0

    def detect(self, frame):
        time.sleep(self.delay)
        return []


class Collect:
    def __init__(self):
        self.cands = []

    def submit(self, cand, frame):
        self.cands.append(cand)


@pytest.mark.parametrize("delay", [0.0, 0.05])
def test_times_are_video_time(tmp_path, delay):
    p = tmp_path / "v.avi"
    _make_video(p)
    s = Settings(unattended_s=3.0, static_s=5.0)
    det = NoPersons()
    det.delay = delay
    w = Collect()
    run_source(str(p), "clip", s, det, w, person_every_n=1)
    assert len(w.cands) == 1
    c = w.cands[0]
    # t is video time: it matches the frame's position in the file, whatever the processing speed
    assert abs(c.t - c.frame_index / FPS) <= 0.15
    # drop at 2 s + ~1 s for the fast background model to absorb the object + static_s + unattended_s
    assert 2 + 5 + 3 <= c.t <= 2 + 5 + 3 + 1.5


class FakeVlm:
    def __init__(self, tier, client=None, timeout_s=None):
        self.tier, self.timeout_s = tier, timeout_s

    def verify(self, image, n_cells=1, hint=None):
        return [Verdict(abandoned=True, description="bag", confidence=0.99, model="edge", latency_ms=1.0)] * n_cells


def test_run_json_records_settings_and_host(tmp_path, monkeypatch):
    p = tmp_path / "v.avi"
    _make_video(p)
    monkeypatch.setattr(cli, "VlmClient", FakeVlm)
    monkeypatch.setattr(cli, "OnnxPersonDetector", lambda path: NoPersons())
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: cls(unattended_s=3.0, api_key="sk-secret-123")))
    out = tmp_path / "runs" / "a"
    rc = cli.main(["run", "--source", str(p), "--clip-id", "clip", "--log", str(out / "events.jsonl"),
                   "--crops-dir", str(out / "crops"), "--full-frame", "--no-tile"])
    assert rc == 0
    meta = json.loads((out / "run.json").read_text())
    assert meta["full_frame"] is True and meta["tiled"] is False
    assert meta["settings"]["cutoff"] == 0.8 and "api_key" not in meta["settings"]
    assert "sk-secret-123" not in json.dumps(meta)
    assert meta["edge"] == {"model": "edge", "base_url": "http://localhost:8080/v1"}
    assert meta["gpu"]["model"] == "gpu"
    assert set(meta["host"]) == {"machine", "node", "cpu"} and meta["host"]["machine"]
    assert meta["source"] == str(p) and meta["clip_id"] == "clip" and meta["date"]
    evs = read_events(out / "events.jsonl")
    assert len(evs) == 1 and evs[0].crop_path.endswith("clip_0.png")


X86 = """processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 141
model name\t: 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz
"""
PI5 = """processor\t: 0
BogoMIPS\t: 108.00
CPU part\t: 0xd0b
Hardware\t: BCM2712
Model\t\t: Raspberry Pi 5 Model B Rev 1.0
"""


def test_parse_cpuinfo():
    assert hostinfo.parse_cpuinfo(X86) == "11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz"
    assert hostinfo.parse_cpuinfo(PI5) == "Raspberry Pi 5 Model B Rev 1.0"
    assert hostinfo.parse_cpuinfo("Hardware\t: BCM2712\n") == "BCM2712"
    assert hostinfo.parse_cpuinfo("model\t: 141\n") is None
