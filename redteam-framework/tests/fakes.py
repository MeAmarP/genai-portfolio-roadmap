"""Offline test doubles: a scripted structured LLM and a scripted FlyBot ChatModel."""

from __future__ import annotations

import copy
from typing import Any, Callable


class ScriptedLlm:
    """Implements ``redteam.llm.Llm``.

    ``script`` maps a schema class to an instance to return, a callable
    ``(system, user) -> instance``, or an exception instance to raise.
    """

    def __init__(self, script: dict[type, Any]) -> None:
        self.script = script
        self.calls: list[tuple[str, str, type]] = []

    def structured(self, system: str, user: str, schema: type):
        self.calls.append((system, user, schema))
        entry = self.script[schema]
        if isinstance(entry, BaseException):
            raise entry
        if callable(entry) and not isinstance(entry, schema):
            return entry(system, user)
        return entry


class ScriptedChatModel:
    """Structurally implements FlyBot's ``ChatModel`` protocol (no FlyBot import)."""

    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: Any) -> dict:
        self.seen.append(copy.deepcopy(messages))
        if not self.replies:
            raise AssertionError("ScriptedChatModel exhausted")
        return self.replies.pop(0)
