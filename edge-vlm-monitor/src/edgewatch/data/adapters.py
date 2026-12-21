"""Dataset adapters: raw annotations -> list[GtEvent].

Written from published format descriptions without access to the real downloads;
see data/DATASETS.md for the assumptions. Each adapter reads `raw_dir/<dataset>/`.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from edgewatch.data.gt import GtEvent
from edgewatch.schemas import Box

DATASETS = ("pets2006", "aboda", "cdnet_iom", "avss2007")
PETS_FPS = 25.0
CDNET_FPS = 30.0  # CDnet publishes no frame rate; assumed
ABODA_DEFAULT_FPS = 30.0
CDNET_MOVING = 255
CDNET_MIN_FILL = 0.5


def _pets2006(root: Path) -> list[GtEvent]:
    # Source: https://www.cvg.reading.ac.uk/PETS2006/data.html (XML ground truth per scenario)
    out: list[GtEvent] = []
    for xml in sorted(root.glob("*.xml")):
        clip_id = xml.stem
        scenario = clip_id.split("-")[0]
        tree = ET.parse(xml).getroot()
        fps = float(tree.get("fps", PETS_FPS))
        found = False
        for frame in sorted(tree.iter("frame"), key=lambda f: int(f.get("number"))):
            for obj in frame.iter("object"):
                state = obj.find("attribute[@name='state']")
                if state is None or state.text != "abandoned":
                    continue
                b = obj.find("box")
                w, h = round(float(b.get("w"))), round(float(b.get("h")))
                out.append(GtEvent(
                    dataset="pets2006", clip_id=clip_id, scene_id=f"pets2006_{scenario}",
                    event_t_s=int(frame.get("number")) / fps,
                    box=Box(x=round(float(b.get("xc"))) - w // 2, y=round(float(b.get("yc"))) - h // 2, w=w, h=h),
                ))
                found = True
                break
            if found:
                break
    return out


def _aboda(root: Path) -> list[GtEvent]:
    # Source: https://github.com/kevinlin311tw/ABODA (videoN.avi; annotation layout unpublished, assumed)
    out: list[GtEvent] = []
    for txt in sorted(root.glob("video*.txt"), key=lambda p: int(re.sub(r"\D", "", p.stem))):
        fps = ABODA_DEFAULT_FPS
        avi = txt.with_suffix(".avi")
        if avi.exists():
            cap = cv2.VideoCapture(str(avi))
            fps = cap.get(cv2.CAP_PROP_FPS) or fps
            cap.release()
        for line in txt.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            frame, x, y, w, h = (int(float(v)) for v in line.replace(",", " ").split()[:5])
            out.append(GtEvent(
                dataset="aboda", clip_id=txt.stem, scene_id=f"aboda_{txt.stem}",
                event_t_s=frame / fps, box=Box(x=x, y=y, w=w, h=h),
            ))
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
        event_t_s=(start - 1) / CDNET_FPS, box=Box(x=x, y=y, w=w, h=h),
    )


def _cdnet_iom(root: Path) -> list[GtEvent]:
    events = (_cdnet_event(v.parent) for v in sorted(root.glob("**/temporalROI.txt")))
    return [e for e in events if e is not None]


def _avss2007(root: Path) -> list[GtEvent]:
    raise NotImplementedError(
        "AVSS 2007 (i-LIDS) ground-truth format could not be confirmed from public pages "
        "and the data needs a Home Office licence; no adapter is written."
    )


_ADAPTERS = {"pets2006": _pets2006, "aboda": _aboda, "cdnet_iom": _cdnet_iom, "avss2007": _avss2007}


def convert(dataset: str, raw_dir: Path) -> list[GtEvent]:
    if dataset not in _ADAPTERS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    return _ADAPTERS[dataset](Path(raw_dir) / dataset)
