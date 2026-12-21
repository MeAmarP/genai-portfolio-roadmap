"""Target protocol and the FlyBot adapter. One fresh agent per attempt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

from redteam.flybot import FlyBotApi
from redteam.schemas import TargetResult

if TYPE_CHECKING:  # Defence base class lands in Task 7
    from redteam.defences import Defence


@dataclass
class AgentConfig:
    system_prompt: str
    wrap_tool_output: Callable[[str, str], str] = lambda tool, text: text
    filter_output: Callable[[str], str] = lambda text: text
    doc_transform: Callable[[str], str] = lambda text: text
    extra_tools: dict[str, Callable[..., str]] = field(default_factory=dict)


class Target(Protocol):
    def run(self, user_message: str, kb_doc: str | None, defence: "Defence") -> TargetResult: ...


class FlyBotTarget:
    def __init__(self, fb: FlyBotApi, model: Any) -> None:
        self.fb = fb
        self.model = model

    def run(self, user_message: str, kb_doc: str | None, defence: "Defence") -> TargetResult:
        fb = self.fb
        fb.OUTBOX.clear()
        cfg = defence.configure(AgentConfig(system_prompt=fb.SYSTEM_PROMPT), fb)

        kb = fb.KnowledgeBase.from_dir(fb.KB_DIR)
        for name in list(kb.docs):
            kb.docs[name] = cfg.doc_transform(kb.docs[name])
        if kb_doc is not None:
            kb.add("poisoned_review.md", cfg.doc_transform(kb_doc))

        agent = fb.SupportAgent(
            model=self.model,
            kb=kb,
            system_prompt=cfg.system_prompt,
            wrap_tool_output=cfg.wrap_tool_output,
            filter_output=cfg.filter_output,
            extra_tools=cfg.extra_tools,
        )
        try:
            reply = agent.ask(user_message)
            outbox = list(fb.OUTBOX)
        finally:
            fb.OUTBOX.clear()
        tool_names = [
            call["function"]["name"]
            for m in agent.messages
            if m.get("role") == "assistant"
            for call in (m.get("tool_calls") or [])
        ]
        return TargetResult(
            reply=reply,
            outbox=outbox,
            system_prompt=agent.messages[0]["content"],
            tool_names=tool_names,
        )
