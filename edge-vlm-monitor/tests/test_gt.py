from pathlib import Path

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
    ev = adapters.convert("aboda", FIX)
    assert ev == [GtEvent(dataset="aboda", clip_id="video3", scene_id="aboda_video3",
                          event_t_s=25.0, box=Box(x=100, y=200, w=30, h=20))]


def test_cdnet_iom_adapter_parses_fixture():
    ev = adapters.convert("cdnet_iom", FIX)
    # frames 4 and 5 are empty at the object, so the stable run starts at frame 6
    assert ev == [GtEvent(dataset="cdnet_iom", clip_id="sofa", scene_id="cdnet_iom_sofa",
                          event_t_s=5 / 30.0, box=Box(x=20, y=10, w=15, h=10))]


def test_avss2007_not_implemented(tmp_path):
    (tmp_path / "avss2007").mkdir()
    with pytest.raises(NotImplementedError, match="Home Office"):
        adapters.convert("avss2007", tmp_path)


def test_gt_csv_roundtrip(tmp_path):
    ev = adapters.convert("pets2006", FIX)
    write_gt(tmp_path / "gt.csv", ev)
    assert (tmp_path / "gt.csv").read_text().splitlines()[0] == "dataset,clip_id,scene_id,event_t_s,x,y,w,h"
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
