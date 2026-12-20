"""Evaluate risk-tier classification on eval/cases.jsonl against a local llama-server.

Usage (from eu-ai-act-agent/):
    llama-server -m <model.gguf> --port 8080
    python eval/run_eval.py
"""

import json
import sys
import uuid
from pathlib import Path

from euaiact.llm import LlmOutputError
from euaiact.schemas import RiskTier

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


def run_cases(graph, cases: list[dict]) -> tuple[list[RiskTier], list[RiskTier], list[str]]:
    """Classify each case up to the review interrupt; return (preds, labels, errored ids).

    A case whose LLM output fails validation (LlmOutputError) is recorded as an
    error and skipped; API/transport errors propagate.
    """
    preds: list[RiskTier] = []
    labels: list[RiskTier] = []
    errors: list[str] = []
    for c in cases:
        cfg = {"configurable": {"thread_id": f"eval-{c['id']}-{uuid.uuid4().hex[:6]}"}}
        try:
            out = graph.invoke({"description": c["description"], "documentation": ""}, cfg)
        except LlmOutputError as e:
            errors.append(c["id"])
            print(f"{c['id']}: ERROR {e}", file=sys.stderr)
            continue
        # the run is paused at the human-review interrupt; the classification is all we need
        preds.append(out["classification"].tier)
        labels.append(RiskTier(c["label"]))
        print(f"{c['id']}: label={c['label']} pred={preds[-1].value}")
    return preds, labels, errors


def main() -> int:
    import openai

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
    preds, labels, errors = run_cases(graph, cases)
    if errors:
        print(f"{len(errors)} case(s) errored and are excluded from the score: {', '.join(errors)}")
    result = score(preds, labels)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
