"""Run the watcher over dataset clips and label each candidate against ground truth."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from edgewatch.config import Settings
from edgewatch.crops import context_crop, full_frame
from edgewatch.data.clips import clip_source
from edgewatch.data.gt import GtEvent
from edgewatch.pipeline import run_source
from edgewatch.schemas import Candidate


def _matches(candidate: Candidate, e: GtEvent, settings: Settings) -> bool:
    if candidate.clip_id != e.clip_id:
        return False
    # pre-event tolerance of unattended_s: the GT event time and the watcher's clock need not agree
    lo = e.event_t_s - settings.unattended_s
    if not lo <= candidate.t <= e.event_t_s + settings.unattended_s + settings.event_window_s:
        return False
    cx, cy = candidate.box.center()
    inside = e.box.x <= cx <= e.box.x + e.box.w and e.box.y <= cy <= e.box.y + e.box.h
    return inside or candidate.box.iou(e.box) >= settings.match_iou


def label(candidate: Candidate, gt: list[GtEvent], settings: Settings) -> bool:
    """The single matching rule (also used for per-event metrics)."""
    return any(_matches(candidate, e, settings) for e in gt)


class _Collector:
    def __init__(self) -> None:
        self.items: list[tuple[Candidate, np.ndarray]] = []

    def submit(self, candidate: Candidate, frame: np.ndarray) -> None:
        self.items.append((candidate, frame.copy()))


def extract(clip_path, clip_id: str, settings: Settings, detector) -> list[tuple[Candidate, np.ndarray]]:
    """Watcher only (no VLM): every candidate with the frame it fired on."""
    collector = _Collector()
    run_source(str(clip_path), clip_id, settings, detector, collector)
    return collector.items


def watcher_recall(gt: list[GtEvent], cands_by_clip: dict[tuple[str, str], list[Candidate]], settings: Settings) -> dict:
    """Per dataset: share of GT events matched by a candidate on the same (dataset, clip_id)."""
    out: dict[str, dict] = {}
    for dataset in sorted({e.dataset for e in gt}):
        events = [e for e in gt if e.dataset == dataset]
        matched = sum(
            any(_matches(c, e, settings) for c in cands_by_clip.get((e.dataset, e.clip_id), [])) for e in events
        )
        out[dataset] = {"recall": matched / len(events) if events else None, "matched": matched, "n": len(events)}
    return out


def run_candidates(
    gt: list[GtEvent], folds: dict[str, int], raw: Path, out: Path, settings: Settings, detector
) -> dict:
    """Write candidates.jsonl, crop/full PNGs and watcher_recall.json under `out`."""
    owners: dict[str, str] = {}
    for e in gt:
        if owners.setdefault(e.clip_id, e.dataset) != e.dataset:
            raise ValueError(
                f"clip_id {e.clip_id!r} appears under datasets {owners[e.clip_id]!r} and {e.dataset!r}; "
                "candidate ids and PNG names would collide"
            )
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "full").mkdir(parents=True, exist_ok=True)
    clips = sorted({(e.dataset, e.clip_id, e.scene_id) for e in gt})
    by_clip: dict[tuple[str, str], list[Candidate]] = {}
    with (out / "candidates.jsonl").open("w", encoding="utf-8") as f:
        for dataset, clip_id, scene_id in clips:
            clip_gt = [e for e in gt if e.dataset == dataset and e.clip_id == clip_id]
            for cand, frame in extract(clip_source(dataset, clip_id, raw), clip_id, settings, detector):
                name = cand.id.replace(":", "_") + ".png"
                context_crop(frame, cand.box, settings.crop_margin, settings.tile_px).save(out / "crops" / name)
                full_frame(frame, settings.tile_px).save(out / "full" / name)
                row = cand.model_dump() | {
                    "label": label(cand, clip_gt, settings), "scene_id": scene_id, "fold": folds[scene_id],
                    "crop_path": f"crops/{name}", "full_path": f"full/{name}",
                }
                f.write(json.dumps(row) + "\n")
                by_clip.setdefault((dataset, clip_id), []).append(cand)
    recall = watcher_recall(gt, by_clip, settings)
    (out / "watcher_recall.json").write_text(json.dumps(recall, indent=2), encoding="utf-8")
    return recall
