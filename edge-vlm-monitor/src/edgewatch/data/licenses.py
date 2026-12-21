"""Licence register lookups. `unknown` (or a missing entry) is treated as forbidden."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "LICENSES.yaml"


def load_licenses(path: str | Path = DEFAULT_PATH) -> dict[str, dict]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {e["name"]: e for e in doc["datasets"]}


def redistribution_allowed(name: str, path: str | Path = DEFAULT_PATH) -> bool:
    entry = load_licenses(path).get(name)
    return bool(entry) and entry.get("redistribution") == "allowed"
