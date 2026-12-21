import time

import numpy as np

from edgewatch.config import Settings
from edgewatch.eventlog import EventLog, read_events
from edgewatch.schemas import Box, Candidate, Verdict
from edgewatch.worker import VerifierWorker


def _v(conf=0.95, abandoned=True, model="edge"):
    return Verdict(abandoned=abandoned, description="bag", confidence=conf, model=model, latency_ms=1.0)


class FakeVlm:
    def __init__(self, conf=0.95, fail=False):
        self.calls = []
        self.conf, self.fail = conf, fail

    def verify(self, image, n_cells=1, hint=None):
        self.calls.append((image.size, n_cells, hint))
        if self.fail:
            raise RuntimeError("down")
        return [_v(self.conf if not isinstance(self.conf, list) else self.conf[i]) for i in range(n_cells)]


def _cand(i):
    return Candidate(id=f"clip:{i}", clip_id="clip", t=float(i), box=Box(x=40, y=40, w=20, h=20), frame_index=i)


FRAME = np.full((120, 160, 3), 90, np.uint8)


def _make(tmp_path, edge, gpu=None, **kw):
    settings = Settings(**kw.pop("settings", {}))
    log = EventLog(tmp_path / "e.jsonl")
    return VerifierWorker(edge, gpu, settings, log, **kw), log


def test_batches_pending_into_one_tiled_call(tmp_path):
    edge = FakeVlm()
    w, _ = _make(tmp_path, edge)
    for i in range(3):
        w.submit(_cand(i), FRAME)
    w.start()
    w.close()
    assert [c[1] for c in edge.calls] == [3]
    evs = read_events(tmp_path / "e.jsonl")
    assert len(evs) == 3
    assert all(e.decided_by == "edge" and e.alert for e in evs)
    assert set(evs[0].timings) == {"crop_ms", "edge_ms", "network_ms", "total_ms"}


def test_no_tile_flag_calls_per_candidate(tmp_path):
    edge = FakeVlm()
    w, _ = _make(tmp_path, edge, tiled=False)
    for i in range(3):
        w.submit(_cand(i), FRAME)
    w.start()
    w.close()
    assert [c[1] for c in edge.calls] == [1, 1, 1]
    assert len(read_events(tmp_path / "e.jsonl")) == 3


def test_full_queue_emits_overflow_event(tmp_path):
    w, _ = _make(tmp_path, FakeVlm(), settings={"queue_max": 1})
    w.submit(_cand(0), FRAME)
    t0 = time.perf_counter()
    w.submit(_cand(1), FRAME)
    assert time.perf_counter() - t0 < 0.05
    evs = read_events(tmp_path / "e.jsonl")
    assert len(evs) == 1
    assert evs[0].decided_by == "overflow" and evs[0].alert and evs[0].edge is None
    assert evs[0].candidate.id == "clip:1"


def test_edge_failure_gives_unverified_alerts_and_worker_survives(tmp_path):
    edge = FakeVlm(fail=True)
    w, _ = _make(tmp_path, edge)
    for i in range(2):
        w.submit(_cand(i), FRAME)
    w.start()
    w.submit(_cand(5), FRAME)
    w.close()
    evs = read_events(tmp_path / "e.jsonl")
    assert len(evs) == 3
    assert all(e.decided_by == "unverified" and e.alert and e.edge is None and e.gpu is None for e in evs)


def test_each_candidate_uses_its_own_tiled_verdict_and_single_crop_escalation(tmp_path):
    edge = FakeVlm(conf=[0.95, 0.2])
    gpu = FakeVlm(conf=0.99)
    w, _ = _make(tmp_path, edge, gpu)
    w.submit(_cand(0), FRAME)
    w.submit(_cand(1), FRAME)
    w.start()
    w.close()
    evs = {e.candidate.id: e for e in read_events(tmp_path / "e.jsonl")}
    assert evs["clip:0"].decided_by == "edge"
    assert evs["clip:1"].decided_by == "escalated"
    assert len(gpu.calls) == 1
    size, n_cells, hint = gpu.calls[0]
    assert n_cells == 1 and size == (512, 512) and hint.confidence == 0.2


def test_crops_saved_and_full_frame_mode(tmp_path):
    edge = FakeVlm()
    w, _ = _make(tmp_path, edge, crops_dir=tmp_path / "crops", full_frame_mode=True)
    w.submit(_cand(0), FRAME)
    w.start()
    w.close()
    ev = read_events(tmp_path / "e.jsonl")[0]
    assert ev.crop_path == str(tmp_path / "crops" / "clip_0.png")
    from PIL import Image

    with Image.open(ev.crop_path) as im:
        assert im.size == (512, 384)  # full frame, longest side 512


def test_close_without_drain_logs_pending_as_unverified(tmp_path):
    w, _ = _make(tmp_path, FakeVlm())
    w.start()
    w._stopping = True  # simulate stop requested while a backlog exists
    w.submit(_cand(0), FRAME)
    w.close(drain=False)
    evs = read_events(tmp_path / "e.jsonl")
    assert len(evs) == 1 and evs[0].decided_by == "unverified" and evs[0].alert


def test_failure_partway_logs_each_candidate_exactly_once(tmp_path):
    edge = FakeVlm()
    w, log = _make(tmp_path, edge)
    real, state = log.append, {"n": 0}

    def flaky(ev):
        state["n"] += 1
        if state["n"] == 2:
            raise OSError("disk hiccup")
        real(ev)

    log.append = flaky
    for i in range(3):
        w.submit(_cand(i), FRAME)
    w.start()
    w.close()
    evs = read_events(tmp_path / "e.jsonl")
    assert sorted(e.candidate.id for e in evs) == ["clip:0", "clip:1", "clip:2"]
    by = {e.candidate.id: e.decided_by for e in evs}
    assert by["clip:0"] == "edge" and by["clip:1"] == "unverified" and by["clip:2"] == "unverified"
