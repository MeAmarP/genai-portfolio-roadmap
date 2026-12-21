#!/usr/bin/env bash
# Downloads YOLOX-Nano (ONNX, 416x416) into models/ (gitignored).
# Source:  https://github.com/Megvii-BaseDetection/YOLOX (release 0.1.1rc0)
# Licence: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
URL="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
curl -fL --retry 3 -o models/yolox_nano.onnx "$URL"
echo "saved models/yolox_nano.onnx (YOLOX-Nano, Apache-2.0)"
