import pytest

pytest.importorskip("langgraph")


def test_app_review_summary_and_edit_without_tier(monkeypatch):
    import app
    from euaiact.graph import build_graph
    from euaiact.schemas import (
        AnnexIVDraftIn, AnnexSection, Classification, Clause, DISCLAIMER, GapReport,
    )
    from tests.fakes import FakeLlm, FakeRetriever

    cls = Classification(tier="high", rationale="r", citations=["Annex III, point 4"], needs_review=True)
    draft = AnnexIVDraftIn(sections=[AnnexSection(number=n, heading="h", body="b") for n in range(1, 10)])
    llm = FakeLlm({Classification: cls, GapReport: GapReport(gaps=[]), AnnexIVDraftIn: draft})
    monkeypatch.setattr(app, "_graph", build_graph(llm, FakeRetriever([Clause(ref="Annex III, point 4", text="t")])))

    tid, summary = app.analyse("cv screening", "")
    assert DISCLAIMER in summary and "Annex III, point 4" in summary and "NEEDS REVIEW" in summary
    report = app.decide(tid, "edit", None, "")  # no tier selected: treated as approve
    assert DISCLAIMER in report
