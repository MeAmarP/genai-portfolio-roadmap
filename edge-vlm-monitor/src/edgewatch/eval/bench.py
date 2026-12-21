"""Latency / memory / power benchmark against one llama-server, tagged with the host it ran on."""
from __future__ import annotations

import statistics
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

from edgewatch.hostinfo import host

SAMPLE_S = 0.1


def _rss_bytes(pid: int) -> int:
    proc = psutil.Process(pid)
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


class _RssSampler:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.peak = 0
        self.missing = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            self.peak = max(self.peak, _rss_bytes(self.pid))
        except psutil.NoSuchProcess:
            if self.peak == 0:
                self.missing = True

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(SAMPLE_S)

    def __enter__(self) -> _RssSampler:
        self._sample()  # synchronous first sample so a short run still has a reading
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def result(self) -> float | str:
        return "server_not_found" if self.missing else self.peak / 1e6


def bench(client, crops: list[Path], n: int, server_pid: int | None, power_w: float | None,
          clock=time.perf_counter) -> dict:
    """n sequential requests cycling through crops. Latency percentiles are linear (numpy default)."""
    lat: list[float] = []
    timings: dict[str, list[float]] = {}

    def run() -> None:
        for i in range(n):
            with Image.open(crops[i % len(crops)]) as im:
                img = im.convert("RGB")
            t0 = clock()
            verdicts = client.verify(img)
            lat.append((clock() - t0) * 1000)
            for k, v in (verdicts[0].server_timings or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    timings.setdefault(k, []).append(float(v))

    peak: float | str | None = None
    if server_pid is None:
        run()
    else:
        with _RssSampler(server_pid) as sampler:
            run()
        peak = sampler.result()
    return {
        "host": host(),
        "model": client.tier.model,
        "n": n,
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
        "server_timings": {k: statistics.median(v) for k, v in timings.items()},
        "peak_rss_mb": peak,
        "power_w": power_w if power_w is not None else "not measured",
    }
