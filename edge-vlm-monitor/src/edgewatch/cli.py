"""`edgewatch run` command line."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from edgewatch.config import Settings
from edgewatch.data.adapters import DATASETS, convert
from edgewatch.data.candidates import run_candidates
from edgewatch.data.folds import make_folds, names_match_fold
from edgewatch.data.gt import load_gt, write_gt
from edgewatch.eventlog import EventLog
from edgewatch.hostinfo import host
from edgewatch.pipeline import run_source
from edgewatch.vlm import VlmClient
from edgewatch.watcher.persons import OnnxPersonDetector
from edgewatch.worker import VerifierWorker

EDGE_TIMEOUT_S = 120


def fold_check(edge: VlmClient, trained_fold: int | None, skip: bool) -> dict:
    """served_models (best-effort: None if the server cannot list them) and the trained-fold check, as eval does."""
    from edgewatch.eval.run import served_models

    try:
        ids = served_models(edge)
    except Exception as exc:  # no listing is recorded as null, not a crash
        print(f"warning: could not list served models: {exc!r}")
        ids = None
    check = None
    if trained_fold is not None:
        if skip:
            print("warning: --skip-model-check: not verifying the served model belongs to the trained fold")
            check = "skipped"
        elif not names_match_fold(ids, trained_fold):
            raise ValueError(
                f"server lists models {ids}, none contains 'fold_{trained_fold}'; "
                "wrong fold's model loaded? (--skip-model-check for aliased names)"
            )
        else:
            check = "passed"
    return {"served_models": ids, "trained_fold": trained_fold, "model_check": check}


def build_run_meta(settings: Settings, source, clip_id: str, full_frame: bool, tiled: bool, gpu: bool) -> dict:
    edge, gpu_t = settings.edge_tier(), settings.gpu_tier()
    return {
        "full_frame": full_frame,
        "tiled": tiled,
        "settings": settings.model_dump(exclude={"api_key"}),
        "edge": {"model": edge.model, "base_url": edge.base_url},
        "gpu": {"model": gpu_t.model, "base_url": gpu_t.base_url} if gpu else None,
        "host": host(),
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


def run_candidates_cmd(gt_path: Path, folds_path: Path, raw: Path, out: Path, person_model: str) -> int:
    settings = Settings.from_env()
    gt = load_gt(gt_path)
    folds = json.loads(folds_path.read_text(encoding="utf-8"))
    n_folds = max(folds.values()) + 1  # from folds.json: the gt command may have clamped settings.n_folds
    recall = run_candidates(gt, folds, raw, out, settings, OnnxPersonDetector(person_model))
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    for k in range(n_folds):
        in_fold = [r for r in rows if r["fold"] == k]
        pos = sum(r["label"] for r in in_fold)
        print(f"fold {k}: {pos} positive, {len(in_fold) - pos} negative")
    for name, r in recall.items():
        print(f"{name}: watcher recall {r['matched']}/{r['n']}")
    return 0


def run_sft_data(candidates: Path, out: Path, spotcheck: Path | None) -> int:
    from edgewatch.train.sft_data import export

    settings = Settings.from_env()
    teacher = VlmClient(settings.gpu_tier(), timeout_s=settings.escalation_timeout_s)
    r = export(candidates, out, teacher, spotcheck)
    print(f"{r['rows']} rows, {r['folds']} folds; skipped {r['skipped']} (teacher failed), "
          f"dropped {r['dropped']} (spotcheck ok=no)")
    return 0


def _client(settings: Settings, tier: str) -> VlmClient:
    cfg = settings.edge_tier() if tier == "edge" else settings.gpu_tier()
    return VlmClient(cfg, timeout_s=EDGE_TIMEOUT_S)


def run_eval_cmd(args) -> int:
    from edgewatch.eval.run import EvalConfig, evaluate

    config = EvalConfig(name=args.config, model_label=args.model_label, quant=args.quant,
                        input=args.input, tiled=args.tiled, fold=args.fold, trained_fold=args.trained_fold)
    client = _client(Settings.from_env(), args.tier)
    print(evaluate(Path(args.candidates), config, client, Path(args.out), args.skip_model_check))
    return 0


def run_bench_cmd(args) -> int:
    from edgewatch.eval.bench import bench

    crops_dir = Path(args.crops)
    crops = sorted((crops_dir / "crops" if (crops_dir / "crops").is_dir() else crops_dir).glob("*.png"))
    if not crops:
        print(f"no PNG crops under {crops_dir}")
        return 1
    result = bench(_client(Settings.from_env(), args.tier), crops, args.n, args.server_pid, args.power_w,
                   model_label=args.model_label, quant=args.quant)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(out)
    return 0


def run_replay_cmd(args) -> int:
    from edgewatch.replay import build_replay

    rp = Path(args.report)
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    index = {g.clip_id: g.dataset for g in load_gt(args.gt)} if Path(args.gt).exists() else {}
    s = build_replay(args.e2e, clips_index=index, out=args.out, report=report, raw_dir=args.raw, video_url=args.video_url)
    print(f"{s['n_clips']} clips ({s['n_clips_with_video']} with footage), {s['n_events']} events -> {args.out}")
    if s["assumed_fps_clips"]:
        print(f"!! frame rate ASSUMED (30) for: {', '.join(s['assumed_fps_clips'])}")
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
    r.add_argument("--cutoff", type=float, help="cascade cutoff (overrides EDGE_CUTOFF); use the fold's CV cutoff")
    r.add_argument("--trained-fold", type=int, help="fold whose scenes the served edge model held out")
    r.add_argument("--skip-model-check", action="store_true", help="server model names are aliased")
    g = sub.add_parser("gt", help="normalise dataset ground truth and make scene folds")
    g.add_argument("--raw", default="data/raw")
    g.add_argument("--out", default="data/work/gt.csv")
    g.add_argument("--folds", default="data/work/folds.json")
    g.add_argument("--fps", type=float, help="explicit ABODA frame rate when the .avi cannot give one")
    c = sub.add_parser("candidates", help="run the watcher over gt clips and label candidates")
    c.add_argument("--gt", default="data/work/gt.csv")
    c.add_argument("--folds", default="data/work/folds.json")
    c.add_argument("--raw", default="data/raw")
    c.add_argument("--out", default="data/work/candidates/")
    c.add_argument("--person-model", default="models/yolox_nano.onnx")
    s = sub.add_parser("sft-data", help="teacher descriptions and SFT export")
    s.add_argument("--candidates", default="data/work/candidates/candidates.jsonl")
    s.add_argument("--out", default="data/work/sft/")
    s.add_argument("--spotcheck")
    e = sub.add_parser("eval", help="score one model configuration on labelled candidates")
    e.add_argument("--candidates", default="data/work/candidates/candidates.jsonl")
    e.add_argument("--config", required=True, help="run name: runs/eval/<config>/")
    e.add_argument("--model-label", required=True)
    e.add_argument("--quant", required=True)
    e.add_argument("--input", choices=["crop", "full"], required=True)
    e.add_argument("--tiled", action="store_true")
    e.add_argument("--fold", type=int)
    e.add_argument("--trained-fold", type=int, help="fine-tuned run: fold the served model held out (needs --fold)")
    e.add_argument("--skip-model-check", action="store_true", help="server model names are aliased")
    e.add_argument("--tier", choices=["edge", "gpu"], default="edge")
    e.add_argument("--out", default="runs/eval")
    b = sub.add_parser("bench", help="latency, memory and power against a running llama-server")
    b.add_argument("--crops", required=True)
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--server-pid", type=int)
    b.add_argument("--power-w", type=float)
    b.add_argument("--tier", choices=["edge", "gpu"], default="edge")
    b.add_argument("--model-label", required=True, help="model_label this bench measures (joins the report plot)")
    b.add_argument("--quant", required=True)
    b.add_argument("--out", required=True)
    rp = sub.add_parser("report", help="build runs/report.md, report.json and quality_vs_speed.png")
    rp.add_argument("--runs", default="runs/")
    rp.add_argument("--data", default="data/work")
    rp.add_argument("--out", default="runs/report.md")
    rp.add_argument("--cascade-edge", default="ft-500m", help="model_label of the edge row (crop, single, Q4_K_M)")
    rp.add_argument("--cascade-gpu", default="gpu-7b", help="model_label of the GPU row")
    pl = sub.add_parser("replay", help="build the static replay site")
    pl.add_argument("--e2e", default="runs/e2e")
    pl.add_argument("--report", default="runs/report.json")
    pl.add_argument("--raw", default="data/raw")
    pl.add_argument("--gt", default="data/work/gt.csv")
    pl.add_argument("--out", default="replay/site")
    pl.add_argument("--video-url", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        return run_replay_cmd(args)
    if args.cmd == "report":
        from edgewatch.eval.report import build_report

        out = Path(args.out)
        build_report(Path(args.runs), out, out.with_suffix(".json"), Path(args.data),
                     args.cascade_edge, args.cascade_gpu)
        print(out)
        return 0
    if args.cmd == "eval":
        return run_eval_cmd(args)
    if args.cmd == "bench":
        return run_bench_cmd(args)
    if args.cmd == "sft-data":
        return run_sft_data(Path(args.candidates), Path(args.out), Path(args.spotcheck) if args.spotcheck else None)
    if args.cmd == "candidates":
        return run_candidates_cmd(Path(args.gt), Path(args.folds), Path(args.raw), Path(args.out), args.person_model)
    if args.cmd == "gt":
        return run_gt(Path(args.raw), Path(args.out), Path(args.folds), args.fps)

    settings = Settings.from_env()
    if args.cutoff is not None:
        settings = settings.model_copy(update={"cutoff": args.cutoff})
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    edge = VlmClient(settings.edge_tier(), timeout_s=EDGE_TIMEOUT_S)
    checked = fold_check(edge, args.trained_fold, args.skip_model_check)  # raises before anything is written
    log = EventLog(args.log)
    meta = build_run_meta(settings, source, args.clip_id, args.full_frame, not args.no_tile, not args.no_gpu) | checked
    (Path(args.log).parent / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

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
