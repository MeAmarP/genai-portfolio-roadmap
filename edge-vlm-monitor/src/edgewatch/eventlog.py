"""Append-only JSONL event log."""
from __future__ import annotations

import threading
from pathlib import Path

from pydantic import ValidationError

from .schemas import Event


class EventLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._terminate_tail()

    def _terminate_tail(self) -> None:
        """A crash can leave a partial last line; end it so new lines don't merge into it."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with open(self.path, "rb") as f:
            f.seek(-1, 2)
            last = f.read(1)
        if last != b"\n":
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n")

    def append(self, event: Event) -> None:
        line = event.model_dump_json() + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()


def read_events(path: str | Path) -> list[Event]:
    """Read all events, skipping lines that don't parse (a crash can leave a partial line)."""
    events: list[Event] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(Event.model_validate_json(line))
        except ValidationError:
            continue
    return events
