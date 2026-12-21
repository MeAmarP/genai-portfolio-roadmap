"""Teacher descriptions (GPU model) and SFT export. Labels always come from ground truth."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from PIL import Image

from edgewatch.prompts import DESCRIBE_SCHEMA, SYSTEM_PROMPT, describe_text, user_text
from edgewatch.vlm import VlmClient, image_data_uri

SPOT_FRACTION = 0.1
SPOT_COLUMNS = ["id", "crop_path", "label", "description", "ok"]


def teacher_describe(client: VlmClient, crop: Image.Image, label: bool) -> str:
    resp = client.client.chat.completions.create(
        model=client.tier.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_uri(crop)}},
                    {"type": "text", "text": describe_text(label)},
                ],
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "description", "schema": DESCRIBE_SCHEMA},
        },
        temperature=0,
        max_tokens=120,
        timeout=client.timeout_s,
    )
    text = json.loads(resp.choices[0].message.content)["description"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty teacher description")
    return text.strip()


def to_sft_row(row: dict, description: str, base: Path) -> dict:
    """Chat-format row; the assistant JSON key order matches the prompt (abandoned first)."""
    answer = json.dumps({"abandoned": row["label"], "description": description})
    return {
        "id": row["id"],
        "images": [str((base / row["crop_path"]).resolve())],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text(1)}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
    }


def _read_jsonl(path: Path, tolerant: bool = False) -> list[dict]:
    """Read JSONL; `tolerant` skips undecodable lines (a half-written last line of a cache)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if not tolerant:
                raise
    return out


def describe_all(rows: list[dict], base: Path, out: Path, client: VlmClient) -> tuple[dict[str, str], int]:
    """Describe every row, caching in out/descriptions.jsonl. Returns (descriptions, skipped)."""
    cache_path = out / "descriptions.jsonl"
    entries = _read_jsonl(cache_path, tolerant=True)
    # rewrite so a torn last line cannot glue itself to the next appended entry
    cache_path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    # the description is conditioned on the label: an entry for a different label is a miss
    latest = {e["id"]: e for e in entries}
    cached = {i: e["description"] for i, e in latest.items() if "label" in e}
    labels = {i: e["label"] for i, e in latest.items() if "label" in e}
    wanted = {r["id"]: r["label"] for r in rows}
    cached = {i: d for i, d in cached.items() if labels[i] == wanted.get(i)}
    skipped = 0
    with cache_path.open("a", encoding="utf-8") as f:
        for row in rows:
            if row["id"] in cached:
                continue
            try:
                with Image.open(base / row["crop_path"]) as img:
                    desc = teacher_describe(client, img.convert("RGB"), row["label"])
            except Exception as exc:  # one bad row must not lose the whole run
                print(f"teacher failed for {row['id']}: {exc!r}")
                skipped += 1
                continue
            cached[row["id"]] = desc
            f.write(json.dumps({"id": row["id"], "label": row["label"], "description": desc}) + "\n")
            f.flush()
    return cached, skipped


def write_spotcheck(path: Path, rows: list[dict], descriptions: dict[str, str]) -> None:
    pool = [r for r in rows if r["id"] in descriptions]
    n = max(1, round(len(pool) * SPOT_FRACTION)) if pool else 0
    picked = random.Random(0).sample(pool, n)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(SPOT_COLUMNS)
        for r in picked:
            w.writerow([r["id"], r["crop_path"], str(r["label"]).lower(), descriptions[r["id"]], ""])


def rejected_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f) if (r.get("ok") or "").strip().lower() == "no"}


def _has_review(path: Path) -> bool:
    with path.open(encoding="utf-8", newline="") as f:
        return any((r.get("ok") or "").strip() for r in csv.DictReader(f))


def export(candidates: Path, out: Path, client: VlmClient, spotcheck: Path | None = None) -> dict:
    base = candidates.parent
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(candidates)
    descriptions, skipped = describe_all(rows, base, out, client)
    kept = [r for r in rows if r["id"] in descriptions]
    dropped = 0
    if spotcheck is not None and not Path(spotcheck).exists():
        print(f"{spotcheck} does not exist yet; writing a fresh spot-check sheet instead")
        spotcheck = None
    if spotcheck is not None:
        bad = rejected_ids(spotcheck)
        dropped = sum(r["id"] in bad for r in kept)
        kept = [r for r in kept if r["id"] not in bad]
    else:
        sheet = out / "spotcheck.csv"
        if sheet.exists() and _has_review(sheet):
            print(f"{sheet} already has reviewed rows; left untouched")
        else:
            write_spotcheck(sheet, kept, descriptions)
    n_folds = max((r["fold"] for r in rows), default=-1) + 1
    sft = [(r, to_sft_row(r, descriptions[r["id"]], base)) for r in kept]

    def dump(name: str, items: list[dict]) -> None:
        (out / name).write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")

    for k in range(n_folds):
        dump(f"fold_{k}_train.jsonl", [s for r, s in sft if r["fold"] != k])
    return {"rows": len(sft), "folds": n_folds, "skipped": skipped, "dropped": dropped}
