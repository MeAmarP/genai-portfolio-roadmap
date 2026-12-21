from edgewatch.schemas import Box
from edgewatch.watcher.tracker import UnattendedTracker

DT = 0.2
BOX = Box(x=100, y=100, w=40, h=40)
NEAR = Box(x=150, y=100, w=30, h=80)  # centre ~65 px from BOX centre, radius 3*40=120
FAR = Box(x=600, y=400, w=30, h=80)


def _tracker():
    return UnattendedTracker("clip", unattended_s=30.0, owner_radius_scale=3.0, match_iou=0.3)


def _feed(tr, until, statics, persons_at=lambda t: []):
    out = []
    for i in range(int(round(until / DT)) + 1):
        t = i * DT
        for c in tr.update(t, i, statics(t), persons_at(t)):
            out.append(c)
    return out


def test_fires_after_unattended_s():
    tr = _tracker()
    out = _feed(tr, 29.8, lambda t: [BOX])
    assert out == []
    cands = tr.update(30.0, 150, [BOX], [])
    assert len(cands) == 1
    assert cands[0].box == BOX
    assert cands[0].t == 30.0
    assert cands[0].frame_index == 150
    assert cands[0].clip_id == "clip"
    assert cands[0].id == "clip:0"


def test_owner_nearby_resets_clock():
    tr = _tracker()
    out = _feed(tr, 80, lambda t: [BOX], lambda t: [NEAR] if t <= 20.0 else [])
    assert len(out) == 1
    assert out[0].t >= 50.0 - 1e-6
    assert out[0].t < 50.0 + 1e-6 + DT


def test_person_far_away_does_not_reset():
    tr = _tracker()
    out = _feed(tr, 40, lambda t: [BOX], lambda t: [FAR])
    assert len(out) == 1
    assert 30.0 - 1e-6 <= out[0].t < 30.0 + DT + 1e-6


def test_fires_once_per_object():
    tr = _tracker()
    out = _feed(tr, 120, lambda t: [BOX])
    assert len(out) == 1


def test_two_objects_two_candidates():
    other = Box(x=400, y=300, w=50, h=50)
    tr = _tracker()
    out = _feed(tr, 40, lambda t: [BOX, other])
    assert len(out) == 2
    assert {c.box.x for c in out} == {100, 400}
    assert len({c.id for c in out}) == 2


def test_track_dropped_after_2s_unmatched_restarts_clock():
    tr = _tracker()
    _feed(tr, 20, lambda t: [BOX])
    # gone for 3 s, then back: a fresh track with a fresh clock
    for i in range(101, 116):
        tr.update(i * DT, i, [], [])
    out = []
    for i in range(116, 116 + 160):
        out += tr.update(i * DT, i, [BOX], [])
    assert len(out) == 1
    assert out[0].t >= 116 * DT + 30.0 - 1e-6
