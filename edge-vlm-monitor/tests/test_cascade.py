import time

from PIL import Image

from edgewatch.cascade import decide
from edgewatch.schemas import Verdict


def _v(abandoned, confidence, model="m"):
    return Verdict(abandoned=abandoned, description="d", confidence=confidence, model=model, latency_ms=1.0)


class FakeGpu:
    def __init__(self, verdict=None, sleep=0.0, exc=None):
        self.verdict, self.sleep, self.exc = verdict, sleep, exc
        self.calls = []

    def verify(self, image, n_cells=1, hint=None):
        self.calls.append(hint)
        if self.sleep:
            time.sleep(self.sleep)
        if self.exc:
            raise self.exc
        return [self.verdict]


IMG = Image.new("RGB", (8, 8))


def test_confident_edge_decides():
    gpu = FakeGpu(_v(False, 0.99))
    edge = _v(True, 0.9)
    assert decide(edge, IMG, gpu, 0.8, 1.0) == (True, "edge", None, 0)
    assert gpu.calls == []


def test_low_confidence_escalates_and_gpu_is_final():
    edge, g = _v(True, 0.6), _v(False, 0.95, "gpu")
    gpu = FakeGpu(g)
    alert, by, gv, ms = decide(edge, IMG, gpu, 0.8, 1.0)
    assert (alert, by, gv) == (False, "escalated", g)
    assert ms >= 0
    assert gpu.calls == [edge]


def test_none_confidence_escalates():
    gpu = FakeGpu(_v(False, 0.9))
    alert, by, _, _ = decide(_v(True, None), IMG, gpu, 0.8, 1.0)
    assert (alert, by) == (False, "escalated")


def test_gpu_timeout_raises_unverified_alert():
    gpu = FakeGpu(_v(False, 0.9), sleep=1.0)
    t0 = time.monotonic()
    alert, by, gv, ms = decide(_v(False, 0.1), IMG, gpu, 0.8, 0.2)
    assert time.monotonic() - t0 < 0.7
    assert (alert, by, gv) == (True, "unverified", None)
    assert ms >= 200 * 0.9


def test_gpu_error_raises_unverified_alert():
    gpu = FakeGpu(exc=RuntimeError("down"))
    alert, by, gv, _ = decide(_v(False, 0.1), IMG, gpu, 0.8, 1.0)
    assert (alert, by, gv) == (True, "unverified", None)


def test_no_gpu_configured_is_unverified():
    assert decide(_v(False, 0.1), IMG, None, 0.8, 1.0) == (True, "unverified", None, 0)
