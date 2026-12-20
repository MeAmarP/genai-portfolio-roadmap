from euaiact.nodes.draft import PLACEHOLDER, draft_annex_iv
from euaiact.render import render_markdown
from euaiact.schemas import (
    ANNEX_IV_HEADINGS,
    DISCLAIMER,
    AnnexIVDraft,
    AnnexIVDraftIn,
    AnnexSection,
    Classification,
    Clause,
    Gap,
    GapReport,
    RiskTier,
)
from tests.fakes import FakeLlm, FakeRetriever

CLAUSES = [
    Clause(ref="Annex IV, point 1", text="A general description of the AI system."),
    Clause(ref="Annex IV, point 2", text="Detailed description of elements."),
]


def _sec(n, body="body", citations=None, heading="LLM heading"):
    return AnnexSection(number=n, heading=heading, body=body, citations=citations or [])


def _raw(sections):
    return AnnexIVDraftIn(sections=sections)


def _draft(sections, retriever=None):
    llm = FakeLlm({AnnexIVDraftIn: _raw(sections)})
    return draft_annex_iv("desc", "docs", GapReport(gaps=[]), llm, retriever or FakeRetriever(CLAUSES)), llm


def test_draft_has_nine_sections_in_order():
    draft, _ = _draft([_sec(n) for n in range(1, 10)])
    assert [s.number for s in draft.sections] == list(range(1, 10))
    assert [s.heading for s in draft.sections] == ANNEX_IV_HEADINGS


def test_missing_section_filled_with_placeholder():
    draft, _ = _draft([_sec(n, citations=["Annex IV, point 1"]) for n in range(1, 8)])
    assert len(draft.sections) == 9
    for s in draft.sections[7:]:
        assert s.body == "Not provided: insufficient documentation."
        assert s.citations == []
    assert draft.sections[0].body == "body"


def test_duplicate_and_out_of_range_sections_ignored():
    draft, _ = _draft([
        _sec(1, body="first"), _sec(1, body="second"),
        _sec(0, body="zero"), _sec(10, body="ten"), _sec(-3, body="neg"),
    ])
    assert [s.number for s in draft.sections] == list(range(1, 10))
    assert draft.sections[0].body == "first"
    assert all(s.body == PLACEHOLDER for s in draft.sections[1:])


def test_citations_filtered_to_retrieved_set():
    draft, llm = _draft([_sec(1, citations=["Annex IV, point 1", "Article 999"])])
    assert draft.sections[0].citations == ["Annex IV, point 1"]
    system, user, _ = llm.calls[0]
    assert "[Annex IV, point 1]" in system
    assert "Not provided" in system
    assert "desc" in user and "docs" in user


def test_llm_is_asked_for_lenient_schema():
    _, llm = _draft([_sec(1)])
    assert llm.calls[0][2] is AnnexIVDraftIn


def test_lenient_schema_accepts_three_sections():
    assert len(AnnexIVDraftIn(sections=[_sec(1), _sec(2), _sec(3)]).sections) == 3


def test_no_documentation_still_works():
    draft, _ = _draft([])
    assert all(s.body == PLACEHOLDER for s in draft.sections)


CLS = Classification(tier=RiskTier.HIGH, rationale="Employment screening.", citations=["Annex III, point 4"])
GAPS = GapReport(
    gaps=[Gap(requirement="Data governance", finding="No data docs", severity="high",
              citations=["Article 10(2)"])],
    needs_review=True,
)


def _full_draft():
    return AnnexIVDraft(sections=[
        AnnexSection(number=n, heading=ANNEX_IV_HEADINGS[n - 1], body=f"Body {n}",
                     citations=["Annex IV, point 1"] if n == 1 else [])
        for n in range(1, 10)
    ])


def test_render_ends_with_disclaimer():
    out = render_markdown(CLS, GAPS, _full_draft())
    assert out.rstrip().endswith(DISCLAIMER)
    assert "Annex IV, point 1" in out
    assert ANNEX_IV_HEADINGS[0] in out
    assert "Article 10(2)" in out
    assert "NEEDS REVIEW" in out


def test_render_without_draft_for_rejected_run():
    out = render_markdown(CLS, GAPS, None)
    assert out.rstrip().endswith(DISCLAIMER)
    assert "high" in out and "Data governance" in out
    assert ANNEX_IV_HEADINGS[0] not in out
    assert "Annex IV" not in out


def test_annex_iv_points_supplied_by_get_appear_in_prompt_and_survive():
    class R(FakeRetriever):
        def search(self, query, k=8):
            return [Clause(ref="Article 11(1)", text="Technical documentation.")]

    r = R([Clause(ref="Annex IV, point 3", text="Monitoring, functioning and control.")])
    draft, llm = _draft([_sec(3, citations=["[Annex IV, point 3]", "Article 11(1)"])], retriever=r)
    system = llm.calls[0][0]
    assert "[Annex IV, point 3]" in system and "[Article 11(1)]" in system
    assert system.count("[Article 11(1)]") == 1
    assert draft.sections[2].citations == ["Annex IV, point 3", "Article 11(1)"]


def test_clause_list_deduped_by_ref():
    _, llm = _draft([_sec(1)])
    assert llm.calls[0][0].count("[Annex IV, point 1]") == 1
