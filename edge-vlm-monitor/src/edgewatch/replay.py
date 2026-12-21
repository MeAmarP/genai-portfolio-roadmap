"""Build the static replay site: excerpts for redistributable clips, event data for all of them.

Footage (excerpts and crops) is produced only for datasets whose `redistribution` is `allowed` in
LICENSES.yaml; every other clip is numbers only. Event times stay in source video time; the page
subtracts `video_offset_s`.
"""
from __future__ import annotations

import datetime
import json
import shutil
import subprocess
from pathlib import Path

import cv2

from edgewatch.data.clips import clip_source
from edgewatch.data.licenses import DEFAULT_PATH, load_licenses, redistribution_allowed
from edgewatch.eval.report import DEFAULT_EDGE
from edgewatch.schemas import Event

NOT_RUN = "not yet run"
PRE_S = POST_S = 10.0
DEFAULT_FPS = 30.0
SEQUENCE_DATASETS = ("cdnet_iom",)
CLIP_KEYS = ("id", "dataset", "citation", "video", "video_offset_s", "frame_w", "frame_h", "events")
EVENT_KEYS = ("t", "box", "decided_by", "alert", "edge", "gpu", "timings", "crop")
ENC_ARGS = ["-an", "-vf", "scale=640:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def excerpt_window(times: list[float], pre: float = PRE_S, post: float = POST_S) -> tuple[float, float]:
    """10 s before the first candidate to 10 s after the last (start clamped at 0)."""
    return max(0.0, min(times) - pre), max(times) + post


def probe(source: str) -> dict:
    """Frame size and fps via cv2. `fps_assumed` is True when the source reports none."""
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open {source}")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    ok = fps and fps > 0 and fps == fps
    return {"w": w, "h": h, "fps": float(fps) if ok else DEFAULT_FPS, "fps_assumed": not ok}


def citation(entry: dict | None, dataset: str) -> str:
    return f"{entry['name']} — {entry['url']}" if entry else f"{dataset} — unknown source"


def ffmpeg_cmd(dataset: str, src: str, start: float, end: float, fps: float, dst: Path) -> tuple[list[str], float]:
    """Returns (command, offset in source seconds actually used)."""
    if dataset in SEQUENCE_DATASETS:
        first = int(start * fps) + 1  # in%06d.jpg numbering starts at 1
        cmd = ["ffmpeg", "-y", "-framerate", f"{fps:g}", "-start_number", str(first), "-i", src,
               "-t", f"{end - start:.3f}", *ENC_ARGS, str(dst)]
        return cmd, (first - 1) / fps
    return ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", src, *ENC_ARGS, str(dst)], start


def _latest_runs(e2e_dir: Path) -> dict[str, tuple[dict, list[Event]]]:
    """Best run per clip_id: a cascade run (run.json `gpu` is a dict) beats an edge-only one, then newest `date`, then run name."""
    best: dict[str, tuple[tuple, dict, list[Event]]] = {}
    for rj in sorted(Path(e2e_dir).glob("*/run.json")):
        meta = json.loads(rj.read_text(encoding="utf-8"))
        ev_path = rj.parent / "events.jsonl"
        if "clip_id" not in meta or not ev_path.exists():
            continue
        evs = [Event.model_validate_json(line) for line in ev_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        key = (isinstance(meta.get("gpu"), dict), meta.get("date") or "", rj.parent.name)
        if meta["clip_id"] not in best or key > best[meta["clip_id"]][0]:
            best[meta["clip_id"]] = (key, meta, evs)
    return {c: (m, e) for c, (_, m, e) in best.items()}


def _event_row(ev: Event, crop: str | None) -> dict:
    return {"t": ev.candidate.t, "box": ev.candidate.box.model_dump(), "decided_by": ev.decided_by,
            "alert": ev.alert, "edge": ev.edge.model_dump() if ev.edge else None,
            "gpu": ev.gpu.model_dump() if ev.gpu else None, "timings": ev.timings, "crop": crop}


def _copy_crop(ev: Event, clip_id: str, idx: int, media: Path) -> str | None:
    if not ev.crop_path or not Path(ev.crop_path).is_file():
        return None
    rel = f"media/crops/{clip_id}/{idx:03d}.png"
    dst = media.parent / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ev.crop_path, dst)
    return rel


def build_summary(report: dict | None, n_clips: int, n_video: int, n_events: int, n_alerts: int,
                  video_url: str | None, assumed_fps: list[str]) -> dict:
    """Headline values copied from report.json; a missing value is the string "not yet run"."""
    report = report or {}
    cascade_e2e = next((m for m in report.get("per_event", {}).get("e2e", []) if m.get("mode") == "cascade"), None)
    f1 = cascade_e2e.get("f1") if cascade_e2e and cascade_e2e.get("status") == "ok" else None
    casc = report.get("cascade") or {}
    esc = (casc.get("cv") or {}).get("escalation_rate") if casc.get("status") == "ok" else None
    pi = next((r["pi"]["p50"] for r in report.get("bench", {}).get("rows", [])
               if r.get("pi") and r.get("label") == casc.get("requested_edge") and r.get("quant") == DEFAULT_EDGE["quant"]
               and isinstance(r["pi"].get("p50"), (int, float))), None)
    hosts = report.get("sources", {}).get("hosts") or []
    return {
        "cascade_per_event_f1": f1 or NOT_RUN,
        "escalation_rate": esc if esc is not None else NOT_RUN,
        "pi_p50_latency_ms": pi if pi is not None else NOT_RUN,
        "hosts": hosts or NOT_RUN,
        "small_test_set": report.get("caveat") or NOT_RUN,
        "n_clips": n_clips, "n_clips_with_video": n_video, "n_events": n_events, "n_alerts": n_alerts,
        "assumed_fps_clips": assumed_fps,
        "video_url": video_url,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def build_replay(e2e_dir, licenses=DEFAULT_PATH, clips_index: dict[str, str] | None = None, out="replay/site",
                 report: dict | None = None, raw_dir="data/raw", video_url: str | None = None,
                 runner=subprocess.run, prober=probe) -> dict:
    """`clips_index` maps clip_id -> dataset; a clip missing from it is treated as forbidden.

    `out/media` is deleted first, so only footage allowed by this build's licences is left.
    """
    out = Path(out)
    media = out / "media"
    shutil.rmtree(media, ignore_errors=True)  # never keep footage from an earlier build (licences may have changed)
    reg = load_licenses(licenses)
    clips, assumed = [], []
    runs = _latest_runs(Path(e2e_dir))
    for clip_id in sorted(runs):
        _, evs = runs[clip_id]
        dataset = (clips_index or {}).get(clip_id, "unknown")
        allowed = redistribution_allowed(dataset, licenses)
        video, offset, fw, fh, crops = None, 0.0, None, None, [None] * len(evs)
        if allowed and evs:
            src = clip_source(dataset, clip_id, raw_dir)
            info = prober(src)
            fw, fh = info["w"], info["h"]
            start, end = excerpt_window([e.candidate.t for e in evs])
            media.mkdir(parents=True, exist_ok=True)
            dst = media / f"{clip_id}.mp4"
            cmd, offset = ffmpeg_cmd(dataset, src, start, end, info["fps"], dst)
            runner(cmd, check=True, capture_output=True)
            video = f"media/{clip_id}.mp4"
            if info["fps_assumed"] and dataset in SEQUENCE_DATASETS:
                assumed.append(clip_id)
            crops = [_copy_crop(e, clip_id, i, media) for i, e in enumerate(evs)]
        rows = [_event_row(e, crops[i]) for i, e in enumerate(evs)]
        clips.append({"id": clip_id, "dataset": dataset, "citation": citation(reg.get(dataset), dataset),
                      "video": video, "video_offset_s": offset, "frame_w": fw, "frame_h": fh, "events": rows})
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "clips.json").write_text(json.dumps(clips, indent=2), encoding="utf-8")
    summary = build_summary(report, len(clips), sum(c["video"] is not None for c in clips),
                            sum(len(c["events"]) for c in clips),
                            sum(e["alert"] for c in clips for e in c["events"]), video_url, assumed)
    (data / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
