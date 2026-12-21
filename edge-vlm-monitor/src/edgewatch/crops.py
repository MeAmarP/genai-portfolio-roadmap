"""Image inputs for the VLM: context crops, full frames and tiled grids."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from edgewatch.schemas import Box


def _to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def context_crop(frame: np.ndarray, box: Box, margin: float, size: int) -> Image.Image:
    """Square crop centred on box, side max(w,h)*(1+2*margin), black-padded."""
    side = max(1, round(box.max_side() * (1 + 2 * margin)))
    cx, cy = box.center()
    x0 = round(cx - side / 2)
    y0 = round(cy - side / 2)
    h, w = frame.shape[:2]
    canvas = np.zeros((side, side, 3), dtype=frame.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return _to_pil(canvas).resize((size, size), Image.BILINEAR)


def full_frame(frame: np.ndarray, size: int) -> Image.Image:
    """Resize so the longest side is `size` (ablation baseline)."""
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    return _to_pil(frame).resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR
    )


def tile(images: list[Image.Image], tile_px: int) -> Image.Image:
    """1 image as is; 2-4 in a numbered 2x2 grid of tile_px//2 cells."""
    if not 1 <= len(images) <= 4:
        raise ValueError(f"tile takes 1 to 4 images, got {len(images)}")
    if len(images) == 1:
        return images[0]
    cell = tile_px // 2
    grid = Image.new("RGB", (tile_px, tile_px), (0, 0, 0))
    draw = ImageDraw.Draw(grid)
    for i, img in enumerate(images):
        ox, oy = (i % 2) * cell, (i // 2) * cell
        grid.paste(img.convert("RGB").resize((cell, cell), Image.BILINEAR), (ox, oy))
        draw.text((ox + 6, oy + 4), str(i + 1), fill=(255, 255, 0))
    return grid
