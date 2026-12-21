from edgewatch.eventlog import EventLog, read_events
from edgewatch.schemas import Box, Candidate, Event, Verdict


def _event(i: int) -> Event:
    cand = Candidate(id=f"c{i}", clip_id="clip", t=float(i), box=Box(x=1, y=2, w=3, h=4), frame_index=i)
    v = Verdict(abandoned=True, description="bag", confidence=0.9, model="edge", latency_ms=12.5, server_timings=None)
    return Event(candidate=cand, edge=v, gpu=None, alert=True, decided_by="edge", timings={"total": 1.0}, crop_path=None)


def test_eventlog_roundtrip(tmp_path):
    p = tmp_path / "e.jsonl"
    log = EventLog(p)
    evs = [_event(1), _event(2)]
    for e in evs:
        log.append(e)
    assert read_events(p) == evs


def test_read_skips_truncated_last_line(tmp_path):
    p = tmp_path / "e.jsonl"
    log = EventLog(p)
    log.append(_event(1))
    with open(p, "a") as f:
        f.write('{"candidate": {"id": "c2", "clip')
    assert read_events(p) == [_event(1)]


def test_reopen_after_truncated_tail_does_not_merge_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    EventLog(p).append(_event(1))
    with open(p, "a") as f:
        f.write('{"candidate": {"id": "c2", "clip')
    log = EventLog(p)  # reopen after a "crash"
    log.append(_event(3))
    assert read_events(p) == [_event(1), _event(3)]


def test_concurrent_appends_keep_lines_intact(tmp_path, monkeypatch):
    import builtins
    import threading
    import time

    real_open = builtins.open

    class SplitWriter:
        """Writes each line in two halves with a yield between them, forcing interleaving."""

        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

        def write(self, data):
            mid = len(data) // 2
            self.f.write(data[:mid])
            self.f.flush()
            time.sleep(0.001)
            self.f.write(data[mid:])

        def flush(self):
            self.f.flush()

    def fake_open(path, mode="r", *a, **kw):
        f = real_open(path, mode, *a, **kw)
        return SplitWriter(f) if str(path).endswith("e.jsonl") and "a" in mode else f

    p = tmp_path / "e.jsonl"
    log = EventLog(p)
    monkeypatch.setattr("edgewatch.eventlog.open", fake_open, raising=False)

    def work(k):
        for _ in range(10):
            log.append(_event(k))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(read_events(p)) == 80
