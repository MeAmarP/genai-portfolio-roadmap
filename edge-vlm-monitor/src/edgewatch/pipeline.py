"""Frame loop: static regions + persons -> unattended candidates -> worker."""
from __future__ import annotations

import time

import cv2

from edgewatch.config import Settings
from edgewatch.watcher.background import StaticRegionDetector
from edgewatch.watcher.persons import PersonDetector
from edgewatch.watcher.tracker import UnattendedTracker


def run_source(
    source: str | int,
    clip_id: str,
    settings: Settings,
    detector: PersonDetector,
    worker,
    person_every_n: int = 3,
) -> None:
    """Process a file or camera until it ends. Times are video time (monotonic for cameras)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source {source!r}")
    live = isinstance(source, int)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 30.0
    static = StaticRegionDetector(fps=fps, static_s=settings.static_s)
    tracker = UnattendedTracker(clip_id, settings.unattended_s, settings.owner_radius_scale, settings.match_iou)
    start = time.monotonic()
    persons: list = []
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if live:
                t = time.monotonic() - start
            else:
                msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = msec / 1000 if msec > 0 else idx / fps
            boxes = static.update(frame)
            if idx % person_every_n == 0:
                persons = detector.detect(frame)
            for cand in tracker.update(t, idx, boxes, persons):
                worker.submit(cand, frame)
            idx += 1
    finally:
        cap.release()
