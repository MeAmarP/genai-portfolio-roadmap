"""Resolve a gt.csv clip to something `cv2.VideoCapture` can open."""
from __future__ import annotations

from pathlib import Path

VIDEO_EXTS = (".avi", ".mp4", ".mpg", ".mpeg", ".mov", ".mkv")


def _find_video(root: Path, clip_id: str) -> Path | None:
    if not root.is_dir():
        return None
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.stem == clip_id and p.suffix.lower() in VIDEO_EXTS:
            return p
    return None


def clip_source(dataset: str, clip_id: str, raw_dir: str | Path) -> str:
    """pets2006 / aboda: the video file `<clip_id>.<ext>` under `raw_dir/<dataset>/`.
    cdnet_iom: an image-sequence pattern `<video>/input/in%06d.jpg` (clip_id = video directory name)."""
    root = Path(raw_dir) / dataset
    if dataset in ("pets2006", "aboda"):
        found = _find_video(root, clip_id)
        if found is None:
            raise FileNotFoundError(f"{dataset}: no video named {clip_id}{{{','.join(VIDEO_EXTS)}}} under {root}")
        return str(found)
    if dataset == "cdnet_iom":
        for d in sorted(root.glob(f"**/{clip_id}")) if root.is_dir() else []:
            if (d / "input").is_dir():
                if not (d / "input" / "in000001.jpg").exists():
                    raise FileNotFoundError(f"{dataset}: {d / 'input'} has no in000001.jpg")
                return str(d / "input" / "in%06d.jpg")
        raise FileNotFoundError(f"{dataset}: no {clip_id}/input image sequence under {root}")
    raise FileNotFoundError(f"{dataset}: no clip source rule for dataset {dataset!r}")
