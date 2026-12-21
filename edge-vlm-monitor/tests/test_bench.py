import os

import pytest
from PIL import Image

from edgewatch.config import TierConfig
from edgewatch.eval.bench import bench
from edgewatch.schemas import Verdict


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeVlm:
    """Request i (1-based) takes i ms on the fake clock."""

    def __init__(self, clock):
        self.tier = TierConfig(base_url="http://x/v1", model="tiny", api_key="k")
        self.clock = clock
        self.n = 0
        self.seen = []

    def verify(self, image, n_cells=1, hint=None):
        self.n += 1
        self.seen.append(image.size)
        self.clock.t += (self.n - 1) / 1000  # request 1 is the warm-up, then 1..100 ms
        return [Verdict(abandoned=False, description="", confidence=None, model="tiny", latency_ms=0.0,
                        server_timings={"prompt_ms": float(self.n), "predicted_ms": 10.0, "cache_n": 0})]


@pytest.fixture
def crops(tmp_path):
    out = []
    for i, s in enumerate((4, 6)):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (s, s)).save(p)
        out.append(p)
    return out


def test_bench_percentiles(crops):
    clock = Clock()
    client = FakeVlm(clock)
    r = bench(client, crops, 100, None, None, clock=clock)
    assert r["latency_ms"]["p50"] == pytest.approx(50.5)
    assert r["latency_ms"]["p95"] == pytest.approx(95.05)
    assert type(r["latency_ms"]["p50"]) is float
    assert r["n"] == 100 and r["model"] == "tiny" and r["warmup"] == 1 and r["base_url"] == "http://x/v1"
    assert client.seen[:4] == [(4, 4), (4, 4), (6, 6), (4, 4)] and len(client.seen) == 101
    assert r["server_timings"]["prompt_ms"] == 51.5 and r["server_timings"]["predicted_ms"] == 10.0


def test_bench_records_host_and_not_measured_power(crops):
    clock = Clock()
    r = bench(FakeVlm(clock), crops, 3, None, None, clock=clock)
    assert set(r["host"]) == {"machine", "node", "cpu"}
    assert r["power_w"] == "not measured"
    assert r["peak_rss_mb"] is None
    r = bench(FakeVlm(clock), crops, 3, None, 6.1, clock=clock)
    assert r["power_w"] == 6.1


def test_bench_rss_of_live_and_missing_pid(crops):
    clock = Clock()
    r = bench(FakeVlm(clock), crops, 2, os.getpid(), None, clock=clock)
    assert isinstance(r["peak_rss_mb"], float) and r["peak_rss_mb"] > 0
    r = bench(FakeVlm(clock), crops, 2, 2**22 + 12345, None, clock=clock)
    assert r["peak_rss_mb"] == "server_not_found"


def test_cli_bench_writes_json_with_120s_timeout(tmp_path, crops, monkeypatch):
    import json

    from edgewatch import cli

    clock = Clock()
    monkeypatch.setattr(cli, "VlmClient", lambda tier, client=None, timeout_s=None: (
        setattr(FakeVlm, "timeout", timeout_s) or FakeVlm(clock)))
    out = tmp_path / "b" / "x.json"
    assert cli.main(["bench", "--crops", str(crops[0].parent), "--n", "3", "--model-label", "ft-500m",
                     "--quant", "Q4_K_M", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["model_label"] == "ft-500m" and data["quant"] == "Q4_K_M"
    assert data["n"] == 3 and data["power_w"] == "not measured"
    assert FakeVlm.timeout == 120


def test_bench_rss_access_denied(crops, monkeypatch):
    import psutil

    from edgewatch.eval import bench as bench_mod

    def deny(pid):
        raise psutil.AccessDenied()

    monkeypatch.setattr(bench_mod, "_rss_bytes", deny)
    clock = Clock()
    assert bench(FakeVlm(clock), crops, 2, 1, None, clock=clock)["peak_rss_mb"] == "access_denied"


def test_bench_rejects_bad_args(crops):
    clock = Clock()
    with pytest.raises(ValueError):
        bench(FakeVlm(clock), crops, 0, None, None, clock=clock)
    with pytest.raises(ValueError):
        bench(FakeVlm(clock), [], 5, None, None, clock=clock)


def test_cli_bench_requires_label_and_quant(tmp_path, crops):
    from edgewatch import cli

    with pytest.raises(SystemExit):
        cli.main(["bench", "--crops", str(crops[0].parent), "--out", str(tmp_path / "x.json")])
