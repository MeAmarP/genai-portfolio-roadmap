import json

import cv2
import numpy as np
import pytest

from edgewatch import cli
from edgewatch.config import Settings
from edgewatch.data.candidates import extract, label, run_candidates
from edgewatch.data.clips import clip_source
from edgewatch.data.gt import GtEvent, write_gt
from edgewatch.schemas import Box, Candidate

S = Settings()  # unattended 30, window 60, iou 0.3
GT = GtEvent(dataset="aboda", clip_id="c1", scene_id="aboda_c1", event_t_s=10.0, box=Box(x=100, y=100, w=40, h=40))


def cand(clip="c1", t=45.0, box=Box(x=102, y=98, w=40, h=40)):
    return Candidate(id=f"{clip}:0", clip_id=clip, t=t, box=box, frame_index=1)


def test_label_positive_on_overlap_and_time():
    assert label(cand(), [GT], S)
    assert label(cand(t=10.0 + 30 + 60), [GT], S)  # window edge
    assert label(cand(box=Box(x=115, y=115, w=4, h=4)), [GT], S)  # tiny box, centre inside GT


def test_label_negative_before_event():
    assert not label(cand(t=9.9), [GT], S)
    assert not label(cand(t=100.1), [GT], S)


def test_label_negative_other_clip():
    assert not label(cand(clip="c2"), [GT], S)


def test_label_negative_far_box():
    assert not label(cand(box=Box(x=300, y=300, w=40, h=40)), [GT], S)


FPS, W, H = 10, 160, 120


def _video(path, seconds=14, drop_at=2.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    rng = np.random.default_rng(0)
    base = (rng.integers(60, 100, (H, W, 1)) * np.ones((1, 1, 3))).astype(np.uint8)
    for i in range(seconds * FPS):
        f = base.copy()
        if i / FPS >= drop_at:
            f[50:90, 60:100] = (20, 200, 240)
        vw.write(f)
    vw.release()


class NoPersons:
    def detect(self, frame):
        return []


def test_clip_source_video_and_missing(tmp_path):
    (tmp_path / "aboda").mkdir()
    (tmp_path / "aboda" / "video1.avi").write_bytes(b"x")
    assert clip_source("aboda", "video1", tmp_path).endswith("video1.avi")
    (tmp_path / "pets2006" / "sub").mkdir(parents=True)
    (tmp_path / "pets2006" / "sub" / "S1-T1-C.mpg").write_bytes(b"x")
    assert clip_source("pets2006", "S1-T1-C", tmp_path).endswith("S1-T1-C.mpg")
    with pytest.raises(FileNotFoundError, match="video9"):
        clip_source("aboda", "video9", tmp_path)
    with pytest.raises(FileNotFoundError):
        clip_source("cdnet_iom", "abandonedBox", tmp_path)


def test_clip_source_cdnet_sequence_is_readable(tmp_path):
    d = tmp_path / "cdnet_iom" / "intermittentObjectMotion" / "abandonedBox" / "input"
    d.mkdir(parents=True)
    for n in range(1, 4):
        cv2.imwrite(str(d / f"in{n:06d}.jpg"), np.full((H, W, 3), 80, np.uint8))
    src = clip_source("cdnet_iom", "abandonedBox", tmp_path)
    assert src.endswith("input/in%06d.jpg")
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    assert ok and frame.shape[:2] == (H, W)


def test_extract_and_cli_pipeline(tmp_path):
    raw = tmp_path / "raw"
    (raw / "aboda").mkdir(parents=True)
    _video(raw / "aboda" / "video1.avi")
    s = Settings(unattended_s=3.0, static_s=5.0, event_window_s=10.0)
    items = extract(raw / "aboda" / "video1.avi", "video1", s, NoPersons())
    assert len(items) == 1 and items[0][1].shape == (H, W, 3)
    gt = [
        GtEvent(dataset="aboda", clip_id="video1", scene_id="aboda_video1", event_t_s=2.0, box=Box(x=60, y=50, w=40, h=40)),
        GtEvent(dataset="aboda", clip_id="video1", scene_id="aboda_video1", event_t_s=2.0, box=Box(x=0, y=0, w=10, h=10)),
    ]
    out = tmp_path / "out"
    recall = run_candidates(gt, {"aboda_video1": 0}, raw, out, s, NoPersons())
    assert recall == {"aboda": {"recall": 0.5, "matched": 1, "n": 2}}
    assert json.loads((out / "watcher_recall.json").read_text()) == recall
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["label"] is True and rows[0]["fold"] == 0
    assert rows[0]["scene_id"] == "aboda_video1"
    assert (out / rows[0]["crop_path"]).exists() and (out / rows[0]["full_path"]).exists()
    assert rows[0]["crop_path"] == "crops/video1_0.png"


def test_cli_candidates_command(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "aboda").mkdir(parents=True)
    _video(raw / "aboda" / "video1.avi")
    gt = tmp_path / "gt.csv"
    write_gt(gt, [GtEvent(dataset="aboda", clip_id="video1", scene_id="aboda_video1", event_t_s=2.0, box=Box(x=60, y=50, w=40, h=40))])
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"aboda_video1": 0}))
    monkeypatch.setattr(cli, "OnnxPersonDetector", lambda path: NoPersons())
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: Settings(unattended_s=3.0, event_window_s=10.0)))
    rc = cli.main(["candidates", "--gt", str(gt), "--folds", str(folds), "--raw", str(raw), "--out", str(tmp_path / "o")])
    assert rc == 0
    assert (tmp_path / "o" / "candidates.jsonl").exists()
