import numpy as np

from edgewatch.schemas import Box
from edgewatch.watcher.background import StaticRegionDetector

H, W = 240, 320
FPS = 10.0
STATIC_S = 5.0
STATIC_FRAMES = int(STATIC_S * FPS)  # 50 frames of static evidence needed
# Measured on these frames: the short model (lr=0.01) absorbs a dropped object
# in <25 frames, and the long model (lr=0.0005) absorbs it too at ~215 frames.
# Static evidence only accrues in between, so stays are sized as
# ABSORB_FRAMES (30) + the static frames needed, well inside the long window.
ABSORB_FRAMES = 30
EMPTY_FRAMES = 100


def _frame(rng, square=None):
    f = (rng.normal(128, 3, (H, W))).clip(0, 255).astype(np.uint8)
    f = np.stack([f] * 3, axis=-1)
    if square is not None:
        x, y = square
        f[y : y + 30, x : x + 30] = 20
    return f


def _run(square_positions):
    rng = np.random.default_rng(0)
    det = StaticRegionDetector(fps=FPS, static_s=STATIC_S)
    out = []
    for _ in range(EMPTY_FRAMES):
        out = det.update(_frame(rng))
    for pos in square_positions:
        out = det.update(_frame(rng, pos))
    return out


def test_object_dropped_becomes_static():
    # stay = absorption (30) + static_s*fps (50) + 20 margin = 100 frames
    out = _run([(150, 100)] * (ABSORB_FRAMES + STATIC_FRAMES + 20))
    assert len(out) == 1
    assert out[0].iou(Box(x=150, y=100, w=30, h=30)) >= 0.5


def test_moving_object_never_static():
    pos = [(5 + 5 * i % 250, 100) for i in range(ABSORB_FRAMES + STATIC_FRAMES + 20)]
    assert _run(pos) == []


def test_short_stay_not_static():
    # Stay is shorter than absorption + static_s*fps/2 frames, so the evidence
    # (which only starts once the short model absorbs the object) is < threshold.
    out = _run([(150, 100)] * (ABSORB_FRAMES + STATIC_FRAMES // 2))
    assert out == []


def test_static_object_held_past_unattended_window():
    # default hold_s (300 s): still reported at ABSORB + 50 + 600 frames
    # (= 68 s of video at 10 fps, past the 30 s unattended window).
    out = _run([(150, 100)] * (ABSORB_FRAMES + STATIC_FRAMES + 600))
    assert len(out) == 1
    assert out[0].iou(Box(x=150, y=100, w=30, h=30)) >= 0.5
