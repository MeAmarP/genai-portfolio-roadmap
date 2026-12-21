#!/usr/bin/env bash
# Usage: scripts/pi_setup.sh
# Sets up a 64-bit Raspberry Pi OS (Pi 5) as the edge node: system packages, llama.cpp built natively
# for the ARM CPU (llama-server + llama-quantize), the project venv, and the person-detector model.
# Env: LLAMA_CPP_DIR (default $HOME/llama.cpp).
set -euo pipefail

[ "$(uname -m)" = "aarch64" ] || echo "!! warning: machine is $(uname -m), not aarch64 (64-bit Raspberry Pi OS expected)" >&2

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"

echo "== apt packages =="
sudo apt-get update
sudo apt-get install -y build-essential cmake git ffmpeg python3-venv curl libcurl4-openssl-dev
# optional: faster matmul on CPU; not fatal if the package is unavailable
sudo apt-get install -y libopenblas-dev || echo "libopenblas-dev not installed (optional), continuing"

echo "== llama.cpp in $LLAMA_CPP_DIR =="
if [ -d "$LLAMA_CPP_DIR/.git" ]; then
  git -C "$LLAMA_CPP_DIR" pull --ff-only
else
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_CPP_DIR/build" -j"$(nproc)" --target llama-server llama-quantize

echo "== uv and venv =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
cd "$PROJECT_DIR"
uv venv --python 3.11
uv pip install -e ".[dev]"

echo "== person model =="
bash scripts/fetch_person_model.sh

BIN="$LLAMA_CPP_DIR/build/bin"
"$BIN/llama-server" --version || echo "!! llama-server --version failed" >&2

cat <<MSG

Pi setup done. Next steps:
  export PATH="$BIN:\$PATH"        # scripts/serve.sh calls plain 'llama-server'
  export LLAMA_CPP_DIR="$LLAMA_CPP_DIR"
  source $PROJECT_DIR/.venv/bin/activate
  # copy models/fold_<k>/ (Q4_K_M GGUF + mmproj) and models/base/ from the laptop, or run scripts/fetch_base_gguf.sh
  # then follow "Reproducing the results" in README.md (serve.sh, edgewatch eval / bench / run)
MSG
