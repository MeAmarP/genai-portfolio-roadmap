"""`edgewatch run` command line."""
from __future__ import annotations

import argparse
import datetime
import json
import platform
from pathlib import Path

from edgewatch.config import Settings
from edgewatch.data.adapters import DATASETS, convert
from edgewatch.data.folds import make_folds
from edgewatch.data.gt import write_gt
from edgewatch.eventlog import EventLog
from edgewatch.pipeline import run_source
from edgewatch.vlm import VlmClient
from edgewatch.watcher.persons import OnnxPersonDetector
from edgewatch.worker import VerifierWorker

EDGE_TIMEOUT_S = 120


def parse_cpuinfo(text: str) -> str | None:
    """x86 has `model name`; Raspberry Pi has `Model` (preferred) and maybe `Hardware`."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep and val.strip():
            fields.setdefault(key.strip().lower(), val.strip())
    for key in ("model name", "model", "hardware"):
        if key in fields and not fields[key].isdigit():
            return fields[key]
    return None


def cpu_model() -> str:
    try:
        found = parse_cpuinfo(Path("/proc/cpuinfo").read_text())
    except OSError:
        found = None
    return found or platform.processor() or "unknown"


def host_info() -> dict:
    return {"machine": platform.machine(), "node": platform.node(), "cpu": cpu_model()}


def build_run_meta(settings: Settings, source, clip_id: str, full_frame: bool, tiled: bool, gpu: bool) -> dict:
    edge, gpu_t = settings.edge_tier(), settings.gpu_tier()
    return {
        "full_frame": full_frame,
        "tiled": tiled,
        "settings": settings.model_dump(exclude={"api_key"}),
        "edge": {"model": edge.model, "base_url": edge.base_url},
        "gpu": {"model": gpu_t.model, "base_url": gpu_t.base_url} if gpu else None,
        "host": host_info(),
        "source": str(source),
        "clip_id": clip_id,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def run_gt(raw: Path, out: Path, folds_path: Path, fps: float | None = None) -> int:
    settings = Settings.from_env()
    events = []
    for name in DATASETS:
        if not (raw / name).is_dir():
            print(f"{name}: not found under {raw}, skipped")
            continue
        try:
            found = convert(name, raw, fps=fps)
        except NotImplementedError as exc:
            print(f"{name}: skipped ({exc})")
            continue
        print(f"{name}: {len(found)} events, {len({e.scene_id for e in found})} scenes")
        if any(e.time_basis != "measured" for e in found):
            print(f"!! {name}: event times are ASSUMED (guessed or overridden frame rate), not measured")
        events += found
    write_gt(out, events)
    scene_ids = [e.scene_id for e in events]
    k = min(settings.n_folds, len(set(scene_ids)))
    if k < settings.n_folds:
        print(f"!! only {k} scenes: using {k} folds instead of {settings.n_folds}")
    folds = make_folds(scene_ids, k, settings.seed)
    folds_path.parent.mkdir(parents=True, exist_ok=True)
    folds_path.write_text(json.dumps(folds, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="edgewatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="watch a video file or camera")
    r.add_argument("--source", required=True, help="video path or camera index")
    r.add_argument("--clip-id", required=True)
    r.add_argument("--log", required=True, help="runs/<name>/events.jsonl")
    r.add_argument("--crops-dir")
    r.add_argument("--person-model", default="models/yolox_nano.onnx")
    r.add_argument("--no-gpu", action="store_true")
    r.add_argument("--full-frame", action="store_true")
    r.add_argument("--no-tile", action="store_true")
    g = sub.add_parser("gt", help="normalise dataset ground truth and make scene folds")
    g.add_argument("--raw", default="data/raw")
    g.add_argument("--out", default="data/work/gt.csv")
    g.add_argument("--folds", default="data/work/folds.json")
    g.add_argument("--fps", type=float, help="explicit ABODA frame rate when the .avi cannot give one")
    args = ap.parse_args(argv)
    if args.cmd == "gt":
        return run_gt(Path(args.raw), Path(args.out), Path(args.folds), args.fps)

    settings = Settings.from_env()
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    log = EventLog(args.log)
    meta = build_run_meta(settings, source, args.clip_id, args.full_frame, not args.no_tile, not args.no_gpu)
    (Path(args.log).parent / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    edge = VlmClient(settings.edge_tier(), timeout_s=EDGE_TIMEOUT_S)
    gpu = None if args.no_gpu else VlmClient(settings.gpu_tier(), timeout_s=settings.escalation_timeout_s)
    worker = VerifierWorker(
        edge, gpu, settings, log,
        crops_dir=Path(args.crops_dir) if args.crops_dir else None,
        full_frame_mode=args.full_frame, tiled=not args.no_tile,
    )
    detector = OnnxPersonDetector(args.person_model)
    worker.start()
    try:
        run_source(source, args.clip_id, settings, detector, worker)
    finally:
        worker.close(drain=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
