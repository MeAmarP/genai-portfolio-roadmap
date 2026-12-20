from langgraph.types import Command

from euaiact.graph import build_graph
from euaiact.schemas import (
    AnnexIVDraftIn,
    AnnexSection,
    Classification,
    Clause,
    Gap,
    GapReport,
    ReviewDecision,
    RiskTier,
)
from tests.fakes import FakeLlm, FakeRetriever

CLAUSES = [
    Clause(ref="Annex III, point 4", text="Employment and workers management."),
    Clause(ref="Article 50", text="Transparency obligations."),
    Clause(ref="Annex IV, point 1", text="A general description of the AI system."),
]


def _llm(tier=RiskTier.HIGH):
    gap = GapReport(
        gaps=[Gap(requirement="r", finding="f", severity="low", citations=["Annex III, point 4"])]
    )
    draft = AnnexIVDraftIn(
        sections=[
            AnnexSection(number=n, heading="h", body="body", citations=[]) for n in range(1, 10)
        ]
    )
    cls = Classification(
        tier=tier, rationale="because", citations=["Annex III, point 4"], needs_review=False
    )
    return FakeLlm({Classification: cls, GapReport: gap, AnnexIVDraftIn: draft})


def _start(llm):
    graph = build_graph(llm, FakeRetriever(CLAUSES))
    config = {"configurable": {"thread_id": "t1"}}
    first = graph.invoke({"description": "CV screening tool", "documentation": ""}, config)
    return graph, config, first


def _schemas(llm):
    return [c[2] for c in llm.calls]


def test_pauses_at_human_review():
    llm = _llm()
    graph, config, first = _start(llm)
    assert "__interrupt__" in first
    assert first.get("draft") is None
    payload = first["__interrupt__"][0].value
    assert payload["classification"].tier is RiskTier.HIGH
    assert "gaps" in payload
    assert AnnexIVDraftIn not in _schemas(llm)


def test_approve_produces_draft():
    llm = _llm()
    graph, config, _ = _start(llm)
    state = graph.invoke(Command(resume=ReviewDecision(action="approve")), config)
    assert [s.number for s in state["draft"].sections] == list(range(1, 10))


def test_edit_overrides_tier():
    llm = _llm(RiskTier.HIGH)
    graph, config, _ = _start(llm)
    state = graph.invoke(Command(resume=ReviewDecision(action="edit", tier=RiskTier.LIMITED)), config)
    assert state["classification"].tier is RiskTier.LIMITED
    assert state["classification"].citations == ["Annex III, point 4"]
    assert state["draft"] is not None
    # gaps re-run for the new tier, then drafting ran
    assert _schemas(llm) == [Classification, GapReport, GapReport, AnnexIVDraftIn]
    assert "limited" in llm.calls[2][0]


def test_edit_to_minimal_skips_gap_llm_but_drafts():
    llm = _llm(RiskTier.HIGH)
    graph, config, _ = _start(llm)
    state = graph.invoke(Command(resume=ReviewDecision(action="edit", tier=RiskTier.MINIMAL)), config)
    assert state["gaps"].gaps == []
    assert _schemas(llm) == [Classification, GapReport, AnnexIVDraftIn]
    assert state["draft"] is not None


def test_reject_ends_without_draft():
    llm = _llm()
    graph, config, _ = _start(llm)
    state = graph.invoke(Command(resume=ReviewDecision(action="reject", note="no")), config)
    assert state["draft"] is None
    assert AnnexIVDraftIn not in _schemas(llm)


def test_edit_without_tier_treated_as_approve():
    llm = _llm(RiskTier.HIGH)
    graph, config, _ = _start(llm)
    state = graph.invoke(Command(resume=ReviewDecision(action="edit")), config)
    assert state["classification"].tier is RiskTier.HIGH
    assert _schemas(llm) == [Classification, GapReport, AnnexIVDraftIn]
    assert state["draft"] is not None
