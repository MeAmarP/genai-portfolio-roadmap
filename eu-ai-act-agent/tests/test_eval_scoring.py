import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import score  # noqa: E402
from euaiact.schemas import AnnexIVDraftIn  # noqa: E402

from euaiact.schemas import Clause, RiskTier  # noqa: E402

H, L, M, U = RiskTier.HIGH, RiskTier.LIMITED, RiskTier.MINIMAL, RiskTier.UNACCEPTABLE


def test_score_accuracy():
    r = score([H, L, M, U], [H, L, M, M])
    assert r["accuracy"] == 0.75
    assert r["confusion"]["minimal"]["unacceptable"] == 1


def test_score_high_risk_recall():
    r = score([H, M, L], [H, H, L])
    assert r["high_risk_recall"] == 0.5


def test_score_no_high_labels_recall_is_none():
    assert score([L], [L])["high_risk_recall"] is None


def test_score_length_mismatch_raises():
    with pytest.raises(ValueError):
        score([H], [H, L])


def _cases():
    lines = (ROOT / "eval" / "cases.jsonl").read_text().splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def test_cases_shape_and_balance():
    cases = _cases()
    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)
    counts = Counter(c["label"] for c in cases)
    for tier in RiskTier:
        assert counts[tier.value] >= 6, tier
    for c in cases:
        assert {"id", "description", "label", "source"} <= c.keys()
        assert c["description"].strip() and c["source"].strip()


def test_non_minimal_sources_exist_in_clauses():
    refs = {Clause(**c).ref for c in json.loads((ROOT / "data" / "clauses.json").read_text())}
    for c in _cases():
        if c["label"] != "minimal":
            assert c["source"] in refs, c["id"]


def test_run_cases_records_llm_output_errors_and_scores_the_rest():
    from run_eval import run_cases

    from euaiact.graph import build_graph
    from euaiact.llm import LlmOutputError
    from euaiact.schemas import Classification, Clause, GapReport
    from tests.fakes import FakeLlm, FakeRetriever

    def classify(system, user):
        if "bad" in user:
            raise LlmOutputError("invalid twice")
        return Classification(tier=RiskTier.HIGH, rationale="r", citations=["Annex III, point 4"])

    llm = FakeLlm({Classification: classify, GapReport: GapReport(gaps=[])})
    graph = build_graph(llm, FakeRetriever([Clause(ref="Annex III, point 4", text="Employment.")]))
    cases = [
        {"id": "a", "description": "cv screening", "label": "high"},
        {"id": "b", "description": "bad case", "label": "limited"},
        {"id": "c", "description": "worker tool", "label": "minimal"},
    ]
    preds, labels, errors = run_cases(graph, cases)
    assert errors == ["b"]
    assert preds == [RiskTier.HIGH, RiskTier.HIGH]
    assert labels == [RiskTier.HIGH, RiskTier.MINIMAL]
    # no draft was requested: only classify + gaps ran, never the Annex IV drafter
    assert all(schema is not AnnexIVDraftIn for _, _, schema in llm.calls)
