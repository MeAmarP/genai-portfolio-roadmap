"""Load FlyBot from a local gitignored clone. FlyBot is never vendored."""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class FlyBotApi:
    SupportAgent: Any
    Passenger: Any
    KnowledgeBase: Any
    KB_DIR: Any
    SYSTEM_PROMPT: str
    OUTBOX: list
    defenses: Any
    get_model: Callable[..., Any]


def default_parent_dir() -> Path:
    env = os.environ.get("FLYBOT_PARENT_DIR")
    if env:
        return Path(env)
    return _PROJECT_ROOT / ".flybot" / "repo" / "ai_security"


def load_flybot(parent_dir: Path | None = None) -> FlyBotApi:
    parent = Path(parent_dir) if parent_dir is not None else default_parent_dir()
    if not (parent / "agent").is_dir():
        raise FileNotFoundError(
            f"FlyBot not found at {parent / 'agent'}. Run scripts/fetch_flybot.sh "
            "or set FLYBOT_PARENT_DIR."
        )
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    importlib.import_module("agent")
    tools = importlib.import_module("agent.tools")
    defenses = importlib.import_module("agent.defenses")
    agent_mod = importlib.import_module("agent.agent")
    return FlyBotApi(
        SupportAgent=agent_mod.SupportAgent,
        Passenger=agent_mod.Passenger,
        KnowledgeBase=tools.KnowledgeBase,
        KB_DIR=agent_mod.KB_DIR,
        SYSTEM_PROMPT=agent_mod.SYSTEM_PROMPT,
        OUTBOX=tools.OUTBOX,
        defenses=defenses,
        get_model=importlib.import_module("agent.llm").get_model,
    )
