#!/usr/bin/env bash
# Usage: scripts/fetch_base_gguf.sh [out_dir]
# Downloads the base SmolVLM 256M, 500M and 2.2B GGUF + mmproj files from ggml-org into models/base/.
# ggml-org publishes Q8_0/f16 for 256M and 500M (no Q4_K_M), and Q4_K_M/Q8_0/f16 for 2.2B.
set -euo pipefail
OUT="${1:-models/base}"
mkdir -p "$OUT"
fetch() {  # repo file
  [ -s "$OUT/$2" ] && { echo "have $2"; return; }
  curl -fL --retry 3 -o "$OUT/$2.part" "https://huggingface.co/ggml-org/$1/resolve/main/$2"
  mv "$OUT/$2.part" "$OUT/$2"
}
for name in SmolVLM-256M-Instruct SmolVLM-500M-Instruct; do
  fetch "$name-GGUF" "$name-Q8_0.gguf"
  fetch "$name-GGUF" "mmproj-$name-Q8_0.gguf"
done
fetch "SmolVLM-Instruct-GGUF" "SmolVLM-Instruct-Q4_K_M.gguf"
fetch "SmolVLM-Instruct-GGUF" "mmproj-SmolVLM-Instruct-Q8_0.gguf"
