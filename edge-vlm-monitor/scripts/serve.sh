#!/usr/bin/env bash
# Usage: scripts/serve.sh <gguf> <mmproj> <port>
# --jinja: render the model's own chat template, the one training used (README D.3 checks it).
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 <gguf> <mmproj> <port>" >&2; exit 2; }
exec llama-server -m "$1" --mmproj "$2" --port "$3" --host 0.0.0.0 -c 4096 --jinja
