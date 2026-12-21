"""Shared data models. All times are video time in seconds."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Box(BaseModel):
    x: int
    y: int
    w: int
    h: int

    def iou(self, other: Box) -> float:
        ix = max(0, min(self.x + self.w, other.x + other.w) - max(self.x, other.x))
        iy = max(0, min(self.y + self.h, other.y + other.h) - max(self.y, other.y))
        inter = ix * iy
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0

    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    def max_side(self) -> int:
        return max(self.w, self.h)


class Candidate(BaseModel):
    id: str
    clip_id: str
    t: float
    box: Box
    frame_index: int


class Verdict(BaseModel):
    abandoned: bool
    description: str
    confidence: float | None
    model: str
    latency_ms: float
    server_timings: dict | None = None


class Event(BaseModel):
    candidate: Candidate
    edge: Verdict | None = None
    gpu: Verdict | None = None
    alert: bool
    decided_by: Literal["edge", "escalated", "unverified", "overflow"]
    timings: dict[str, float] = {}
    crop_path: str | None = None
