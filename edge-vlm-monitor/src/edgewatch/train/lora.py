"""Per-fold LoRA fine-tune of SmolVLM on the SFT export; writes a merged HF model dir.

Loss covers the assistant reply (and its end-of-turn token) only. LoRA targets the language
model's attention and MLP projections; the vision encoder stays frozen. Needs the `train` extra.

Images are not split: one 512 px crop is one image tile (64 image tokens), the spec's single tile.
The stock SmolVLM processor would cut it into 4x4 tiles plus a global view (1088 tokens).
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from datetime import date
from pathlib import Path

END_TOKEN = "<end_of_utterance>"
# full-match regex: language-model projections only (the vision tower also has q/k/v_proj)
TARGET_REGEX = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
DEFAULT_BASE = "HuggingFaceTB/SmolVLM-500M-Instruct"
PROCESSOR_KWARGS = {"do_image_splitting": False, "size": {"longest_edge": 512}}


def load_processor(base: str, **kw):
    """The processor with the training image settings (PROCESSOR_KWARGS); saved next to the merged model."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(base, **PROCESSOR_KWARGS, **kw)


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no SFT rows in {path}")
    return rows


def make_collate(processor) -> Callable[[list[dict]], dict]:
    """Collate SFT rows ({"images": [path], "messages": [...]}) into a padded training batch."""
    import torch
    from PIL import Image

    tok = processor.tokenizer
    end_id = tok.convert_tokens_to_ids(END_TOKEN)
    image_id = processor.image_token_id

    def encode(row: dict) -> dict:
        images = []
        for p in row["images"]:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        messages = row["messages"]
        full_text = processor.apply_chat_template(messages, add_generation_prompt=False)
        prompt_text = processor.apply_chat_template(messages[:-1], add_generation_prompt=True)
        full = processor(text=full_text, images=[images], return_tensors="pt")
        prompt = processor(text=prompt_text, images=[images], return_tensors="pt")
        ids = full["input_ids"][0]
        start = prompt["input_ids"].shape[1]
        if not torch.equal(ids[:start], prompt["input_ids"][0]):
            raise ValueError(f"prompt tokens are not a prefix of the full conversation (row {row.get('id')})")
        ends = (ids == end_id).nonzero().flatten()
        end = int(ends[-1]) + 1  # include the end-of-turn token, drop the template's trailing newline
        labels = torch.full_like(ids, -100)
        labels[start:end] = ids[start:end]
        labels[ids == image_id] = -100
        answer = messages[-1]["content"][0]["text"]
        if tok.decode(ids[start:end]).strip() != answer + END_TOKEN:
            raise ValueError(f"assistant span mismatch (row {row.get('id')})")
        return {
            "input_ids": ids,
            "labels": labels,
            "pixel_values": full["pixel_values"][0],
            "pixel_attention_mask": full["pixel_attention_mask"][0],
        }

    def collate(rows: list[dict]) -> dict:
        items = [encode(r) for r in rows]
        n = max(len(it["input_ids"]) for it in items)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.full((len(items), n), pad_id, dtype=torch.long)
        labels = torch.full((len(items), n), -100, dtype=torch.long)
        attn = torch.zeros((len(items), n), dtype=torch.long)
        for i, it in enumerate(items):
            k = len(it["input_ids"])
            input_ids[i, :k], labels[i, :k], attn[i, :k] = it["input_ids"], it["labels"], 1
        tiles = max(it["pixel_values"].shape[0] for it in items)
        pv0, pm0 = items[0]["pixel_values"], items[0]["pixel_attention_mask"]
        pixel_values = torch.zeros((len(items), tiles, *pv0.shape[1:]), dtype=pv0.dtype)
        pixel_mask = torch.zeros((len(items), tiles, *pm0.shape[1:]), dtype=pm0.dtype)
        for i, it in enumerate(items):
            t = it["pixel_values"].shape[0]
            pixel_values[i, :t], pixel_mask[i, :t] = it["pixel_values"], it["pixel_attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attn,
            "labels": labels,
            "pixel_values": pixel_values,
            "pixel_attention_mask": pixel_mask,
        }

    return collate


def train(
    fold: int,
    sft_dir: Path,
    base: str = DEFAULT_BASE,
    out: Path = Path("models"),
    epochs: int = 3,
    lr: float = 1e-4,
    r: int = 16,
    seed: int = 0,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_steps: int | None = None,
) -> Path:
    """Fine-tune on sft_dir/fold_<fold>_train.jsonl; returns the merged model dir out/fold_<fold>/merged."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    rows = load_rows(Path(sft_dir) / f"fold_{fold}_train.jsonl")
    fold_dir = Path(out) / f"fold_{fold}"
    merged_dir = fold_dir / "merged"
    fold_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    device = "cuda" if use_cuda else "cpu"

    processor = load_processor(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype).to(device)
    if hasattr(model, "activation_checkpointing_enable"):  # transformers >= 5 (old name is deprecated)
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=TARGET_REGEX, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()

    collate = make_collate(processor)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_steps = math.ceil(len(rows) * epochs / (batch_size * grad_accum))
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / max(1, total_steps)))

    rng = random.Random(seed)
    steps, micro, last_loss = 0, 0, float("nan")
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch = collate([rows[j] for j in order[i : i + batch_size]])
            batch = {k: v.to(device) for k, v in batch.items()}
            if bf16:
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch).loss
            (loss / grad_accum).backward()
            last_loss = float(loss.detach())
            micro += 1
            if micro % grad_accum == 0:
                opt.step(), sched.step(), opt.zero_grad()
                steps += 1
                if steps >= total_steps:
                    break
        if steps >= total_steps:
            break
    if micro % grad_accum and steps < total_steps:  # flush a partial last accumulation
        opt.step(), sched.step(), opt.zero_grad()
        steps += 1

    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    (fold_dir / "train.json").write_text(
        json.dumps(
            {
                "fold": fold, "base_model": base, "rows": len(rows), "seed": seed,
                "date": date.today().isoformat(), "epochs": epochs, "lr": lr, "lora_r": r,
                "lora_alpha": 2 * r, "lora_dropout": 0.05, "target_modules": TARGET_REGEX,
                "batch_size": batch_size, "grad_accum": grad_accum, "max_steps": max_steps,
                "optimizer_steps": steps, "last_loss": last_loss,
                "dtype": str(dtype).removeprefix("torch."), "gradient_checkpointing": True,
                "do_image_splitting": PROCESSOR_KWARGS["do_image_splitting"],
                "image_longest_edge": PROCESSOR_KWARGS["size"]["longest_edge"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return merged_dir


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="LoRA fine-tune one cross-validation fold")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--sft-dir", type=Path, default=Path("data/work/sft"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(train(a.fold, a.sft_dir, a.base, a.out, a.epochs, a.lr, a.r, a.seed, max_steps=a.max_steps))


if __name__ == "__main__":
    main()
