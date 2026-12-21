"""Person detection with YOLOX-Nano (ONNX).

Model: YOLOX-Nano, https://github.com/Megvii-BaseDetection/YOLOX (Megvii), Apache-2.0.
Preprocessing follows the YOLOX ONNX demo: BGR, 0-255 float32 (no normalisation),
letterbox to 416x416 with pad value 114, CHW. Output is (1, 3549, 85) of raw
grid predictions (x, y, log w, log h, obj, 80 class scores) at strides 8/16/32.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from edgewatch.schemas import Box

INPUT = 416
STRIDES = (8, 16, 32)
PAD_VALUE = 114
NMS_IOU = 0.45


class PersonDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Box]: ...


def _grids(size: int = INPUT) -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = size // s
        gx, gy = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((gx, gy), axis=-1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


class OnnxPersonDetector:
    def __init__(self, model_path: str, conf: float = 0.4):
        self.conf = conf
        self._sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self._grid, self._stride = _grids()

    def detect(self, frame: np.ndarray) -> list[Box]:
        h, w = frame.shape[:2]
        ratio = min(INPUT / h, INPUT / w)
        nh, nw = int(h * ratio), int(w * ratio)
        canvas = np.full((INPUT, INPUT, 3), PAD_VALUE, np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)

        pred = self._sess.run(None, {self._input: blob})[0][0]
        xy = (pred[:, :2] + self._grid) * self._stride
        wh = np.exp(pred[:, 2:4]) * self._stride
        scores = pred[:, 4] * pred[:, 5]  # objectness * COCO class 0 (person)
        keep = scores >= self.conf
        if not keep.any():
            return []
        xy, wh, scores = xy[keep], wh[keep], scores[keep]
        tl = (xy - wh / 2) / ratio
        rects = np.concatenate([tl, wh / ratio], axis=1)
        idx = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), self.conf, NMS_IOU)
        boxes = []
        for i in np.array(idx).reshape(-1):
            x, y, bw, bh = rects[i]
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            if x1 > x0 and y1 > y0:
                boxes.append(Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0))
        return boxes
