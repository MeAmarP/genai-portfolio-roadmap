"""Edge-first decision with GPU escalation; fails towards alerting."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from edgewatch.schemas import Verdict
from edgewatch.vlm import VlmClient

# Shared pool: an abandoned (timed-out) call keeps its thread until it returns,
# so the pool is module-level rather than created per call.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gpu-escalate")


def decide(
    edge_verdict: Verdict,
    crop: Image.Image,
    gpu: VlmClient | None,
    cutoff: float,
    timeout_s: float,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[bool, str, Verdict | None, float]:
    """Return ``(alert, decided_by, gpu_verdict, network_ms)``.

    A confident edge verdict stands. Otherwise the crop is escalated to ``gpu``
    with the edge verdict as hint. A missing GPU, any ``Exception`` from it, or
    exceeding ``timeout_s`` yields ``(True, "unverified", None, ms)``.

    The deadline is enforced here and does not rely on the client's timeout, but
    callers should also give the GPU ``VlmClient`` a ``timeout_s`` so abandoned
    calls end instead of occupying a pool thread indefinitely.
    """
    conf = edge_verdict.confidence
    if conf is not None and conf >= cutoff:
        return edge_verdict.abandoned, "edge", None, 0
    if gpu is None:
        return True, "unverified", None, 0
    pool = executor or _POOL
    t0 = time.monotonic()
    try:
        future = pool.submit(gpu.verify, crop, 1, edge_verdict)
        verdict = future.result(timeout=timeout_s)[0]
    except Exception:  # includes the future's TimeoutError
        return True, "unverified", None, (time.monotonic() - t0) * 1000
    return verdict.abandoned, "escalated", verdict, (time.monotonic() - t0) * 1000
