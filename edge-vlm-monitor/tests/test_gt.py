from pathlib import Path

import shutil

import pytest
import yaml

from edgewatch.data import adapters
from edgewatch.data.gt import GtEvent, load_gt, write_gt
from edgewatch.data.licenses import DEFAULT_PATH, redistribution_allowed
from edgewatch.schemas import Box

FIX = Path(__file__).parent / "fixtures"


def test_pets2006_adapter_parses_fixture():
    ev = adapters.convert("pets2006", FIX)
    assert ev == [GtEvent(dataset="pets2006", clip_id="S1-T1-C", scene_id="pets2006_S1",
                          event_t_s=52.0, box=Box(x=190, y=295, w=40, h=30))]


def test_aboda_adapter_parses_fixture():
    ev = adapters.convert("aboda", FIX, fps=30.0)
    assert ev == [GtEvent(dataset="aboda", clip_id="video3", scene_id="aboda_video3",
                          event_t_s=25.0, box=Box(x=100, y=200, w=30, h=20), time_basis="assumed_fps")]


def test_aboda_missing_fps_errors():
    with pytest.raises(ValueError, match="fps"):
        adapters.convert("aboda", FIX)


def test_aboda_fps_override_changes_time():
    assert adapters.convert("aboda", FIX, fps=15.0)[0].event_t_s == 50.0


def test_aboda_scene_mapping(tmp_path):
    shutil.copytree(FIX / "aboda", tmp_path / "raw" / "aboda")
    (tmp_path / "aboda_scenes.yaml").write_text("video3: hall\n")
    ev = adapters.convert("aboda", tmp_path / "raw", fps=30.0)
    assert ev[0].scene_id == "aboda_hall"


def test_pets_emits_all_abandoned_objects(tmp_path):
    d = tmp_path / "pets2006"
    d.mkdir()
    obj = '<object id="{i}"><box xc="50" yc="60" w="10" h="10"/><attribute name="class">{c}</attribute><attribute name="state">Abandoned</attribute></object>'
    (d / "S2-T3-C.xml").write_text(
        '<dataset fps="25"><frame number="50"><objectlist>'
        + obj.format(i=1, c="Luggage") + obj.format(i=2, c="Luggage") + obj.format(i=3, c="Person")
        + "</objectlist></frame></dataset>")
    ev = adapters.convert("pets2006", tmp_path)
    assert [e.event_t_s for e in ev] == [2.0, 2.0] and len(ev) == 2


def test_pets_without_fps_is_assumed(tmp_path):
    d = tmp_path / "pets2006"
    d.mkdir()
    shutil.copy(FIX / "pets2006" / "S1-T1-C.xml", d)
    p = d / "S1-T1-C.xml"
    p.write_text(p.read_text().replace(' fps="25"', ""))
    assert adapters.convert("pets2006", tmp_path)[0].time_basis == "assumed_fps"


def test_zero_events_is_an_error(tmp_path):
    d = tmp_path / "pets2006"
    d.mkdir()
    (d / "S1-T1-C.xml").write_text('<dataset fps="25"><frame number="1"><objectlist/></frame></dataset>')
    with pytest.raises(ValueError, match="no abandoned"):
        adapters.convert("pets2006", tmp_path)
    (tmp_path / "cdnet_iom").mkdir()
    with pytest.raises(ValueError, match="zero events"):
        adapters.convert("cdnet_iom", tmp_path)


def test_cdnet_allowlist_excludes_other_videos(tmp_path):
    root = tmp_path / "cdnet_iom"
    shutil.copytree(FIX / "cdnet_iom", root)
    shutil.copytree(root / "abandonedBox", root / "sofa")
    assert [e.clip_id for e in adapters.convert("cdnet_iom", tmp_path)] == ["abandonedBox"]
    assert [e.clip_id for e in adapters.convert("cdnet_iom", tmp_path, cdnet_videos=["sofa"])] == ["sofa"]


def test_time_basis_column_roundtrip(tmp_path):
    ev = adapters.convert("cdnet_iom", FIX)
    write_gt(tmp_path / "gt.csv", ev)
    assert (tmp_path / "gt.csv").read_text().splitlines()[0].endswith(",w,h,time_basis")
    assert load_gt(tmp_path / "gt.csv")[0].time_basis == "assumed_fps"
    old = tmp_path / "old.csv"
    old.write_text("dataset,clip_id,scene_id,event_t_s,x,y,w,h\nd,c,s,1.0,1,2,3,4\n")
    assert load_gt(old)[0].time_basis == "measured"


def test_cdnet_iom_adapter_parses_fixture():
    ev = adapters.convert("cdnet_iom", FIX)
    # frames 4 and 5 are empty at the object, so the stable run starts at frame 6
    assert ev == [GtEvent(dataset="cdnet_iom", clip_id="abandonedBox", scene_id="cdnet_iom_abandonedBox",
                          event_t_s=5 / 30.0, box=Box(x=20, y=10, w=15, h=10), time_basis="assumed_fps")]


def test_avss2007_not_implemented(tmp_path):
    (tmp_path / "avss2007").mkdir()
    with pytest.raises(NotImplementedError, match="Home Office"):
        adapters.convert("avss2007", tmp_path)


def test_gt_csv_roundtrip(tmp_path):
    ev = adapters.convert("pets2006", FIX)
    write_gt(tmp_path / "gt.csv", ev)
    assert (tmp_path / "gt.csv").read_text().splitlines()[0] == "dataset,clip_id,scene_id,event_t_s,x,y,w,h,time_basis"
    assert load_gt(tmp_path / "gt.csv") == ev


def test_unknown_licence_is_forbidden(tmp_path):
    p = tmp_path / "L.yaml"
    p.write_text(yaml.safe_dump({"datasets": [
        {"name": "a", "redistribution": "allowed"}, {"name": "b", "redistribution": "unknown"},
        {"name": "c", "redistribution": "forbidden"}]}))
    assert redistribution_allowed("a", p)
    assert not redistribution_allowed("b", p)
    assert not redistribution_allowed("c", p)
    assert not redistribution_allowed("missing", p)


def test_committed_register_is_complete():
    doc = yaml.safe_load(DEFAULT_PATH.read_text())
    names = {e["name"] for e in doc["datasets"]}
    assert names == {"pets2006", "aboda", "cdnet_iom", "avss2007"}
    assert all(str(e["checked_on"]) == "2026-12-21" for e in doc["datasets"])
    assert not redistribution_allowed("pets2006")
