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


def test_concurrent_appends_keep_lines_intact(tmp_path):
    import threading

    p = tmp_path / "e.jsonl"
    log = EventLog(p)
    big = _event(0)
    big.edge.description = "x" * 20000

    def work(k):
        for _ in range(25):
            log.append(big if k % 2 else _event(k))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(read_events(p)) == 200
