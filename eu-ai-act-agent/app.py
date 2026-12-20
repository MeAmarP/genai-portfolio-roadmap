"""Gradio demo: classify -> gaps -> human review -> Annex IV draft.

Needs a running llama-server (see README) and `pip install -e ".[demo]"`.
"""

import json
import uuid
from pathlib import Path

from langgraph.types import Command

from euaiact.graph import build_graph
from euaiact.llm import LocalLlm
from euaiact.render import render_markdown
from euaiact.retriever import Retriever
from euaiact.schemas import Clause, ReviewDecision, RiskTier

CLAUSES_PATH = Path(__file__).parent / "data" / "clauses.json"
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        clauses = [Clause(**c) for c in json.loads(CLAUSES_PATH.read_text())]
        _graph = build_graph(LocalLlm(), Retriever(clauses))
    return _graph


def analyse(description: str, documentation: str):
    """Run to the human-review interrupt; return (thread_id, summary markdown)."""
    if not description.strip():
        raise ValueError("Please describe the AI system.")
    tid = uuid.uuid4().hex
    out = get_graph().invoke(
        {"description": description, "documentation": documentation},
        {"configurable": {"thread_id": tid}},
    )
    cls, gaps = out["classification"], out["gaps"]
    lines = [f"**Proposed tier:** {cls.tier.value}", "", cls.rationale, "", "**Gaps:**"]
    lines += [f"- [{g.severity}] {g.requirement}: {g.finding}" for g in gaps.gaps] or ["- none"]
    return tid, "\n".join(lines)


def decide(thread_id: str, action: str, tier: str, note: str) -> str:
    """Resume the paused run with the reviewer's decision; return the final report."""
    if not thread_id:
        raise ValueError("Run the analysis first.")
    decision = ReviewDecision(
        action=action, tier=RiskTier(tier) if action == "edit" else None, note=note
    )
    cfg = {"configurable": {"thread_id": thread_id}}
    out = get_graph().invoke(Command(resume=decision), cfg)
    return render_markdown(out["classification"], out["gaps"], out.get("draft"))


def build_ui():
    import gradio as gr

    with gr.Blocks(title="EU AI Act Compliance Agent") as ui:
        gr.Markdown("# EU AI Act Compliance Agent\nNot legal advice.")
        desc = gr.Textbox(label="AI system description", lines=5)
        docs = gr.Textbox(label="Existing documentation (optional)", lines=5)
        run = gr.Button("Analyse")
        tid = gr.State("")
        summary = gr.Markdown()
        tier = gr.Dropdown([t.value for t in RiskTier], label="Tier (used when editing)")
        note = gr.Textbox(label="Reviewer note")
        with gr.Row():
            approve = gr.Button("Approve")
            edit = gr.Button("Edit tier")
            reject = gr.Button("Reject")
        report = gr.Markdown()

        run.click(analyse, [desc, docs], [tid, summary])
        for btn, action in ((approve, "approve"), (edit, "edit"), (reject, "reject")):
            btn.click(lambda t, ti, n, a=action: decide(t, a, ti, n), [tid, tier, note], report)
    return ui


if __name__ == "__main__":
    build_ui().launch()
