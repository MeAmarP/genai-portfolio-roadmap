"""Turns static regions into abandoned-object candidates (video time)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from edgewatch.schemas import Box, Candidate

DROP_AFTER_S = 2.0


@dataclass
class _Track:
    no: int
    box: Box
    clock_start: float
    last_seen: float
    fired: bool = False


class UnattendedTracker:
    def __init__(self, clip_id: str, unattended_s: float, owner_radius_scale: float, match_iou: float):
        self.clip_id = clip_id
        self.unattended_s = unattended_s
        self.owner_radius_scale = owner_radius_scale
        self.match_iou = match_iou
        self._tracks: list[_Track] = []
        self._next_no = 0

    def update(self, t: float, frame_index: int, static_boxes: list[Box], persons: list[Box]) -> list[Candidate]:
        # Drop tracks that have gone unmatched too long.
        self._tracks = [k for k in self._tracks if t - k.last_seen <= DROP_AFTER_S]

        matched: set[int] = set()
        for box in static_boxes:
            best, best_iou = None, self.match_iou
            for k in self._tracks:
                if k.no in matched:
                    continue
                iou = k.box.iou(box)
                if iou >= best_iou:
                    best, best_iou = k, iou
            if best is None:
                best = _Track(self._next_no, box, clock_start=t, last_seen=t)
                self._next_no += 1
                self._tracks.append(best)
            best.box = box
            best.last_seen = t
            matched.add(best.no)

        out: list[Candidate] = []
        for k in self._tracks:
            if k.no not in matched:
                continue
            radius = self.owner_radius_scale * k.box.max_side()
            cx, cy = k.box.center()
            if any(math.hypot(px - cx, py - cy) <= radius for px, py in (p.center() for p in persons)):
                k.clock_start = t
            if not k.fired and t - k.clock_start >= self.unattended_s:
                k.fired = True
                out.append(Candidate(id=f"{self.clip_id}:{k.no}", clip_id=self.clip_id, t=t,
                                     box=k.box, frame_index=frame_index))
        return out
