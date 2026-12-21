"""Dual-background static-region detector (Porikli-style)."""
from __future__ import annotations

import cv2
import numpy as np

from edgewatch.schemas import Box

_DECAY = 4


class StaticRegionDetector:
    """Finds regions that stay foreground in a slow model but are absorbed by a fast one.

    When ``long_lr`` is None it is derived as ``0.1 / (hold_s * fps)``: MOG2
    absorbs a static object after roughly 0.1/lr frames, so a static object keeps
    being reported for about ``hold_s`` seconds. An explicit ``long_lr`` overrides.
    """

    def __init__(
        self,
        fps: float,
        static_s: float,
        long_lr: float | None = None,
        short_lr: float = 0.01,
        min_area: int = 400,
        hold_s: float = 300.0,
    ):
        self.threshold = static_s * fps
        self.long_lr = long_lr if long_lr is not None else 0.1 / (hold_s * fps)
        self.short_lr = short_lr
        self.min_area = min_area
        self._long = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self._short = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self._evidence: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def update(self, frame: np.ndarray) -> list[Box]:
        fg_long = self._long.apply(frame, learningRate=self.long_lr) > 0
        fg_short = self._short.apply(frame, learningRate=self.short_lr) > 0
        static = fg_long & ~fg_short
        if self._evidence is None:
            self._evidence = np.zeros(static.shape, np.uint16)
        ev = self._evidence.astype(np.int32)
        ev = np.where(static, ev + 1, np.maximum(ev - _DECAY, 0))
        self._evidence = ev.astype(np.uint16)

        mask = (self._evidence >= self.threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area >= self.min_area:
                boxes.append(Box(x=x, y=y, w=w, h=h))
        return boxes
