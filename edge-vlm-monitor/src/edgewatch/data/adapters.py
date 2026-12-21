"""Dataset adapters: raw annotations -> list[GtEvent].

Written from published format descriptions without access to the real downloads;
see data/DATASETS.md for the assumptions. Each adapter reads `raw_dir/<dataset>/`
and raises rather than return silently empty or guessed ground truth.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

from edgewatch.data.gt import GtEvent
from edgewatch.schemas import Box

DATASETS = ("pets2006", "aboda", "cdnet_iom", "avss2007")
PETS_FPS = 25.0
CDNET_FPS = 30.0  # CDnet publishes no frame rate; assumed
CDNET_ALLOWLIST = ["abandonedBox"]  # videos in intermittentObjectMotion where an object is left behind
CDNET_MOVING = 255
CDNET_MIN_FILL = 0.5
MEASURED, ASSUMED = "measured", "assumed_fps"


def _pets2006(root: Path) -> list[GtEvent]:
    # Source: https://www.cvg.reading.ac.uk/PETS2006/data.html (XML ground truth per scenario)
    out: list[GtEvent] = []
    for xml in sorted(root.glob("*.xml")):
        clip_id = xml.stem
        scenario = clip_id.split("-")[0]
        tree = ET.parse(xml).getroot()
        fps_attr = tree.get("fps")
        fps = float(fps_attr) if fps_attr else PETS_FPS
        basis = MEASURED if fps_attr else ASSUMED
        seen: set[str] = set()
        for frame in sorted(tree.iter("frame"), key=lambda f: int(f.get("number"))):
            for obj in frame.iter("object"):
                oid = obj.get("id")
                if oid in seen:
                    continue
                state = obj.find("attribute[@name='state']")
                if state is None or (state.text or "").strip().lower() != "abandoned":
                    continue
                cls = obj.find("attribute[@name='class']")
                if cls is not None and (cls.text or "").strip().lower() != "luggage":
                    continue
                seen.add(oid)
                b = obj.find("box")
                w, h = round(float(b.get("w"))), round(float(b.get("h")))
                out.append(GtEvent(
                    dataset="pets2006", clip_id=clip_id, scene_id=f"pets2006_{scenario}",
                    event_t_s=int(frame.get("number")) / fps,
                    box=Box(x=round(float(b.get("xc"))) - w // 2, y=round(float(b.get("yc"))) - h // 2, w=w, h=h),
                    time_basis=basis,
                ))
        if not seen:
            raise ValueError(f"{xml}: no abandoned luggage object found (is the assumed state/class schema wrong?)")
    return out


def _aboda_fps(txt: Path, fps: float | None) -> tuple[float, str]:
    if fps is not None:
        return fps, ASSUMED
    for f in txt.parent.iterdir():
        if f.stem == txt.stem and f.suffix.lower() == ".avi":
            cap = cv2.VideoCapture(str(f))
            measured = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if measured and measured > 0:
                return float(measured), MEASURED
    raise ValueError(f"{txt.stem}: no readable .avi with a frame rate next to {txt}; pass an explicit fps (--fps)")


def _aboda(root: Path, fps: float | None, scenes_file: Path | None) -> list[GtEvent]:
    # Source: https://github.com/kevinlin311tw/ABODA (videoN.avi; annotation layout unpublished, assumed)
    scenes: dict[str, str] = {}
    if scenes_file is not None and scenes_file.exists():
        scenes = yaml.safe_load(scenes_file.read_text(encoding="utf-8")) or {}
    out: list[GtEvent] = []
    for txt in sorted(root.glob("video*.txt"), key=lambda p: int(re.sub(r"\D", "", p.stem))):
        vfps, basis = _aboda_fps(txt, fps)
        before = len(out)
        for line in txt.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            frame, x, y, w, h = (int(float(v)) for v in line.replace(",", " ").split()[:5])
            out.append(GtEvent(
                dataset="aboda", clip_id=txt.stem, scene_id=f"aboda_{scenes.get(txt.stem, txt.stem)}",
                event_t_s=frame / vfps, box=Box(x=x, y=y, w=w, h=h), time_basis=basis,
            ))
        if len(out) == before:
            raise ValueError(f"{txt}: no annotation lines found")
    return out


def _cdnet_event(video: Path) -> GtEvent | None:
    # Source: http://changedetection.net (per-frame groundtruth/gtNNNNNN.png, temporalROI.txt "first last")
    first, last = (int(v) for v in (video / "temporalROI.txt").read_text().split()[:2])
    masks = {}
    for n in range(first, last + 1):
        p = video / "groundtruth" / f"gt{n:06d}.png"
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
        if img is not None:
            masks[n] = img == CDNET_MOVING
    if not masks:
        return None
    last_n = max(masks)
    count, _, stats, _ = cv2.connectedComponentsWithStats(masks[last_n].astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(stats[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    start = last_n
    for n in range(last_n, first - 1, -1):
        if n not in masks or masks[n][y:y + h, x:x + w].mean() < CDNET_MIN_FILL:
            break
        start = n
    return GtEvent(
        dataset="cdnet_iom", clip_id=video.name, scene_id=f"cdnet_iom_{video.name}",
        event_t_s=(start - 1) / CDNET_FPS, box=Box(x=x, y=y, w=w, h=h), time_basis=ASSUMED,
    )


def _cdnet_iom(root: Path, videos: list[str]) -> list[GtEvent]:
    out = []
    for roi in sorted(root.glob("**/temporalROI.txt")):
        if roi.parent.name in videos:
            e = _cdnet_event(roi.parent)
            if e is not None:
                out.append(e)
    return out


def _avss2007(root: Path) -> list[GtEvent]:
    raise NotImplementedError(
        "AVSS 2007 (i-LIDS) ground-truth format could not be confirmed from public pages "
        "and the data needs a Home Office licence; no adapter is written."
    )


def convert(
    dataset: str, raw_dir: Path, *, fps: float | None = None,
    cdnet_videos: list[str] | None = None, aboda_scenes: Path | None = None,
) -> list[GtEvent]:
    """`fps` applies to ABODA only (explicit override); `aboda_scenes` defaults to
    `<raw_dir>/../aboda_scenes.yaml` (video -> location); empty results raise ValueError."""
    raw_dir = Path(raw_dir)
    root = raw_dir / dataset
    if dataset == "pets2006":
        events = _pets2006(root)
    elif dataset == "aboda":
        events = _aboda(root, fps, aboda_scenes or raw_dir.parent / "aboda_scenes.yaml")
    elif dataset == "cdnet_iom":
        events = _cdnet_iom(root, CDNET_ALLOWLIST if cdnet_videos is None else cdnet_videos)
    elif dataset == "avss2007":
        events = _avss2007(root)
    else:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    if not events:
        raise ValueError(f"{dataset}: {root} yielded zero events; refusing to emit empty ground truth")
    return events
