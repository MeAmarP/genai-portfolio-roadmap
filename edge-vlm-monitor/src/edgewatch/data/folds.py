"""Scene-grouped cross-validation folds."""
from __future__ import annotations

import random


def make_folds(scene_ids: list[str], k: int, seed: int) -> dict[str, int]:
    """Map each distinct scene to a fold in 0..k-1; fold sizes differ by at most 1."""
    scenes = sorted(set(scene_ids))
    if k <= 0 or k > len(scenes):
        raise ValueError(f"k={k} must be in 1..{len(scenes)} (number of scenes)")
    random.Random(seed).shuffle(scenes)
    return {s: i % k for i, s in enumerate(scenes)}
