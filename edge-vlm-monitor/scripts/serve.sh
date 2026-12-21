#!/usr/bin/env bash
# Usage: scripts/serve.sh <gguf> <mmproj> <port>
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 <gguf> <mmproj> <port>" >&2; exit 2; }
exec llama-server -m "$1" --mmproj "$2" --port "$3" --host 0.0.0.0 -c 4096
