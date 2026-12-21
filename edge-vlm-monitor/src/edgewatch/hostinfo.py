"""Host identity attached to every benchmark and latency result."""
from __future__ import annotations

import platform
from pathlib import Path


def parse_cpuinfo(text: str) -> str | None:
    """x86 has `model name`; Raspberry Pi has `Model` (preferred) and maybe `Hardware`."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep and val.strip():
            fields.setdefault(key.strip().lower(), val.strip())
    for key in ("model name", "model", "hardware"):
        if key in fields and not fields[key].isdigit():
            return fields[key]
    return None


def cpu_model() -> str:
    try:
        found = parse_cpuinfo(Path("/proc/cpuinfo").read_text())
    except OSError:
        found = None
    return found or platform.processor() or "unknown"


def host() -> dict:
    return {"machine": platform.machine(), "node": platform.node(), "cpu": cpu_model()}
