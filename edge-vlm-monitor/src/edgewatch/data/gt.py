"""Normalised ground truth: one row per abandonment event (`data/work/gt.csv`)."""
from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel

from edgewatch.schemas import Box

COLUMNS = ["dataset", "clip_id", "scene_id", "event_t_s", "x", "y", "w", "h", "time_basis"]


class GtEvent(BaseModel):
    dataset: str
    clip_id: str
    scene_id: str
    event_t_s: float
    box: Box
    time_basis: str = "measured"  # measured | assumed_fps


def write_gt(path: str | Path, events: list[GtEvent]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for e in events:
            w.writerow([e.dataset, e.clip_id, e.scene_id, e.event_t_s, e.box.x, e.box.y, e.box.w, e.box.h, e.time_basis])


def load_gt(path: str | Path) -> list[GtEvent]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [
            GtEvent(
                dataset=r["dataset"], clip_id=r["clip_id"], scene_id=r["scene_id"],
                event_t_s=float(r["event_t_s"]),
                box=Box(x=int(r["x"]), y=int(r["y"]), w=int(r["w"]), h=int(r["h"])),
                time_basis=r.get("time_basis") or "measured",
            )
            for r in csv.DictReader(f)
        ]
