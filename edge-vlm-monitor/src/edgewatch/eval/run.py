"""Offline evaluation runner: score one model configuration on labelled candidates, with a resumable cache."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, model_validator

from edgewatch.config import Settings
from edgewatch.crops import tile
from edgewatch.hostinfo import host
from edgewatch.vlm import VlmClient

CHUNK = 4


class EvalConfig(BaseModel):
    name: str
    model_label: str
    quant: str
    input: Literal["crop", "full"]
    tiled: bool = False
    fold: int | None = None
    trained_fold: int | None = None  # set for a fine-tuned run: the fold whose scenes the served model held out

    @model_validator(mode="after")
    def _fold_matches_trained_fold(self) -> EvalConfig:
        if self.trained_fold is not None and self.fold != self.trained_fold:
            raise ValueError(
                f"trained_fold={self.trained_fold} requires fold={self.trained_fold} "
                f"(got fold={self.fold}): only the held-out fold may be scored"
            )
        return self


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # torn last line from an interrupted run: that id is simply retried
    return out


def _served_models(client: VlmClient) -> list[str]:
    res = client.client.models.list()
    return [m.id for m in getattr(res, "data", res)]


def _check_served_model(config: EvalConfig, client: VlmClient, skip: bool) -> dict:
    if config.trained_fold is None:
        return {"served_models": None, "model_check": None}
    if skip:
        print("warning: --skip-model-check: not verifying the served model belongs to the trained fold")
        return {"served_models": None, "model_check": "skipped"}
    ids = _served_models(client)
    pat = re.compile(rf"fold_{config.trained_fold}(?!\d)")
    if not any(pat.search(i) for i in ids):
        raise ValueError(
            f"server lists models {ids}, none contains 'fold_{config.trained_fold}'; "
            "wrong fold's model loaded? (--skip-model-check for aliased names)"
        )
    return {"served_models": ids, "model_check": "passed"}


def _check_config(path: Path, config: EvalConfig, client: VlmClient, served: dict) -> dict:
    full = config.model_dump() | {"model": client.tier.model, "base_url": client.tier.base_url} | served
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != full:
            raise ValueError(f"{path} exists with a different config; use a new --config so caches are not mixed")
    else:
        path.write_text(json.dumps(full, indent=2, sort_keys=True), encoding="utf-8")
    return full


def _chunks(rows: list[dict], tiled: bool) -> list[list[dict]]:
    if not tiled:
        return [[r] for r in rows]
    by_clip: dict[str, list[dict]] = {}
    for r in rows:
        by_clip.setdefault(r["clip_id"], []).append(r)
    out = []
    for clip_rows in by_clip.values():
        clip_rows.sort(key=lambda r: r["t"])
        out += [clip_rows[i : i + CHUNK] for i in range(0, len(clip_rows), CHUNK)]
    return out


def evaluate(candidates_jsonl: Path, config: EvalConfig, client: VlmClient, out: Path,
             skip_model_check: bool = False) -> Path:
    """Write out/<name>/preds.jsonl (one row per candidate) and return its path."""
    candidates_jsonl = Path(candidates_jsonl)
    base = candidates_jsonl.parent
    served = _check_served_model(config, client, skip_model_check)
    run_dir = Path(out) / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    full_cfg = _check_config(run_dir / "config.json", config, client, served)
    preds_path = run_dir / "preds.jsonl"
    # keep successes only: failed ids are retried, and rewriting avoids duplicate rows and torn lines
    done = [r for r in _read_jsonl(preds_path) if r.get("error") is None]
    tmp = preds_path.with_name(preds_path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
    os.replace(tmp, preds_path)
    seen = {r["id"] for r in done}

    rows = _read_jsonl(candidates_jsonl)
    if config.fold is not None:
        rows = [r for r in rows if r["fold"] == config.fold]
    rows = [r for r in rows if r["id"] not in seen]
    key = "crop_path" if config.input == "crop" else "full_path"
    tile_px = Settings().tile_px
    this_host = host()

    with preds_path.open("a", encoding="utf-8") as f:
        for chunk in _chunks(rows, config.tiled):
            n = len(chunk)
            t0 = time.perf_counter()
            verdicts, error = None, None
            try:
                images = []
                for r in chunk:
                    with Image.open(base / r[key]) as im:
                        images.append(im.convert("RGB"))
                verdicts = client.verify(tile(images, tile_px) if n > 1 else images[0], n_cells=n)
                if len(verdicts) != n:
                    raise ValueError(f"expected {n} verdicts, got {len(verdicts)}")
            except Exception as exc:  # a failed call is data, not a crash
                verdicts, error = None, f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - t0) * 1000
            for i, r in enumerate(chunk):
                v = verdicts[i] if verdicts else None
                f.write(json.dumps({
                    "id": r["id"], "fold": r["fold"], "trained_fold": config.trained_fold, "config": full_cfg,
                    "verdict": v.model_dump() if v else None,
                    "confidence": v.confidence if v else None,
                    "latency_ms": latency_ms, "n_cells": n,
                    "server_timings": v.server_timings if v else None,
                    "host": this_host, "error": error,
                }) + "\n")
            f.flush()
    return preds_path
