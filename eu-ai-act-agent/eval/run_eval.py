"""Evaluate risk-tier classification on eval/cases.jsonl against a local llama-server.

Usage (from eu-ai-act-agent/):
    llama-server -m <model.gguf> --port 8080
    python eval/run_eval.py
"""

import json
import sys
import uuid
from pathlib import Path

from euaiact.schemas import ReviewDecision, RiskTier

ROOT = Path(__file__).resolve().parents[1]


def score(predictions: list[RiskTier], labels: list[RiskTier]) -> dict:
    if len(predictions) != len(labels):
        raise ValueError(f"length mismatch: {len(predictions)} predictions vs {len(labels)} labels")
    n = len(labels)
    accuracy = sum(p == t for p, t in zip(predictions, labels)) / n if n else 0.0
    confusion: dict[str, dict[str, int]] = {
        t.value: {p.value: 0 for p in RiskTier} for t in RiskTier
    }
    for p, t in zip(predictions, labels):
        confusion[t.value][p.value] += 1
    high = [(p, t) for p, t in zip(predictions, labels) if t is RiskTier.HIGH]
    recall = sum(p is RiskTier.HIGH for p, _ in high) / len(high) if high else None
    return {"accuracy": accuracy, "confusion": confusion, "high_risk_recall": recall}


def load_cases(path: Path = ROOT / "eval" / "cases.jsonl") -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main() -> int:
    import openai
    from langgraph.types import Command

    from euaiact.graph import build_graph
    from euaiact.llm import LocalLlm
    from euaiact.retriever import Retriever
    from euaiact.schemas import Clause

    clauses = [Clause(**c) for c in json.loads((ROOT / "data" / "clauses.json").read_text())]
    llm = LocalLlm()
    try:
        llm.client.models.list()
    except openai.APIConnectionError:
        print(
            f"ERROR: cannot reach the LLM server at {llm.client.base_url}. Start it, e.g.\n"
            "  llama-server -m <model.gguf> --port 8080\n"
            "or set LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.",
            file=sys.stderr,
        )
        return 2
    graph = build_graph(llm, Retriever(clauses))
    cases = load_cases()
    preds, labels = [], []
    for c in cases:
        cfg = {"configurable": {"thread_id": f"eval-{c['id']}-{uuid.uuid4().hex[:6]}"}}
        out = graph.invoke({"description": c["description"], "documentation": ""}, cfg)
        preds.append(out["classification"].tier)
        labels.append(RiskTier(c["label"]))
        # auto-approve to finish the run
        graph.invoke(Command(resume=ReviewDecision(action="approve")), cfg)
        print(f"{c['id']}: label={c['label']} pred={preds[-1].value}")
    result = score(preds, labels)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
