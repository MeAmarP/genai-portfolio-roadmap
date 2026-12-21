from pathlib import Path

import numpy as np
import pytest

from edgewatch.watcher.persons import OnnxPersonDetector

MODEL = Path(__file__).resolve().parents[1] / "models" / "yolox_nano.onnx"


@pytest.mark.skipif(not MODEL.exists(), reason="models/yolox_nano.onnx not fetched")
def test_blank_frame_has_no_persons():
    det = OnnxPersonDetector(str(MODEL))
    assert det.detect(np.full((240, 320, 3), 128, np.uint8)) == []
