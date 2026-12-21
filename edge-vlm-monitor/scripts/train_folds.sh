#!/usr/bin/env bash
# Usage: scripts/train_folds.sh [sft_dir] [out_dir]
# Fine-tunes one LoRA model per fold; the fold count is the number of fold_*_train.jsonl files.
set -euo pipefail
SFT_DIR="${1:-data/work/sft}"
OUT_DIR="${2:-models}"
shopt -s nullglob
files=("$SFT_DIR"/fold_*_train.jsonl)
n=${#files[@]}
[ "$n" -gt 0 ] || { echo "no fold_*_train.jsonl files in $SFT_DIR" >&2; exit 1; }
for ((k = 0; k < n; k++)); do
  echo "== fold $k of $n =="
  python -m edgewatch.train.lora --fold "$k" --sft-dir "$SFT_DIR" --out "$OUT_DIR"
done
