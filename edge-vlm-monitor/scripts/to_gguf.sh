#!/usr/bin/env bash
# Usage: LLAMA_CPP_DIR=/path/to/llama.cpp scripts/to_gguf.sh <merged_dir> <out_dir>
# Converts a merged HF model to f16 GGUF + mmproj, then quantizes to Q4_K_M and Q8_0.
set -euo pipefail
[ -n "${LLAMA_CPP_DIR:-}" ] || { echo "LLAMA_CPP_DIR is not set: point it at your llama.cpp checkout (with a build/)" >&2; exit 2; }
[ $# -eq 2 ] || { echo "usage: $0 <merged_dir> <out_dir>" >&2; exit 2; }
MERGED="$1"
OUT="$2"
CONVERT="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
QUANTIZE="$LLAMA_CPP_DIR/build/bin/llama-quantize"
[ -f "$CONVERT" ] || { echo "missing $CONVERT" >&2; exit 2; }
[ -x "$QUANTIZE" ] || { echo "missing $QUANTIZE (build llama.cpp first)" >&2; exit 2; }
[ -d "$MERGED" ] || { echo "merged model dir not found: $MERGED" >&2; exit 2; }
mkdir -p "$OUT"
python "$CONVERT" "$MERGED" --outtype f16 --outfile "$OUT/model-f16.gguf"
python "$CONVERT" "$MERGED" --outtype f16 --mmproj --outfile "$OUT/mmproj-f16.gguf"
"$QUANTIZE" "$OUT/model-f16.gguf" "$OUT/model-Q4_K_M.gguf" Q4_K_M
"$QUANTIZE" "$OUT/model-f16.gguf" "$OUT/model-Q8_0.gguf" Q8_0
echo "wrote $OUT: model-Q4_K_M.gguf model-Q8_0.gguf mmproj-f16.gguf"
