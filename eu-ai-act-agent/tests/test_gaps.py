from euaiact.nodes.gaps import analyse_gaps
from euaiact.schemas import Classification, Clause, Gap, GapReport, RiskTier
from tests.fakes import FakeLlm, FakeRetriever

CLAUSES = [
    Clause(ref="Article 10(2)", text="Training data shall meet quality criteria."),
    Clause(ref="Article 14(1)", text="High-risk AI systems shall allow human oversight."),
]


def _cls(tier):
    return Classification(tier=tier, rationale="r", citations=["Article 6(2)"])


def _llm(gaps):
    return FakeLlm({GapReport: GapReport(gaps=gaps)})


def _gap(citations, severity="medium"):
    return Gap(requirement="Data governance", finding="none", severity=severity, citations=citations)


def test_minimal_tier_skips_llm():
    llm = _llm([])
    report = analyse_gaps("chatbot", "docs", _cls(RiskTier.MINIMAL), llm, FakeRetriever(CLAUSES))
    assert report == GapReport(gaps=[])
    assert llm.calls == []


def test_unacceptable_tier_returns_single_high_gap():
    llm = _llm([])
    art5 = [Clause(ref="Article 5(1)", text="Prohibited manipulation."),
            Clause(ref="Article 6(2)", text="other")]
    report = analyse_gaps("x", "", _cls(RiskTier.UNACCEPTABLE), llm, FakeRetriever(art5))
    assert len(report.gaps) == 1
    gap = report.gaps[0]
    assert gap.severity == "high"
    assert "prohibited" in gap.requirement.lower()
    assert gap.citations == ["Article 5(1)"]
    assert llm.calls == []


def test_unacceptable_without_article5_flags_review():
    report = analyse_gaps("x", "", _cls(RiskTier.UNACCEPTABLE), _llm([]), FakeRetriever(CLAUSES))
    assert report.gaps[0].citations == []
    assert report.needs_review is True


def test_gap_citations_filtered():
    llm = _llm([_gap(["Article 10(2)", "Article 99(9)"])])
    report = analyse_gaps("hr tool", "docs", _cls(RiskTier.HIGH), llm, FakeRetriever(CLAUSES))
    assert report.gaps[0].citations == ["Article 10(2)"]
    assert report.needs_review is False


def test_gap_with_no_citations_dropped():
    llm = _llm([_gap(["Article 99(9)"]), _gap(["Article 14(1)"])])
    report = analyse_gaps("hr tool", "docs", _cls(RiskTier.HIGH), llm, FakeRetriever(CLAUSES))
    assert [g.citations for g in report.gaps] == [["Article 14(1)"]]
    assert report.needs_review is True


def test_empty_documentation_still_runs():
    llm = _llm([])
    analyse_gaps("hr tool", "  ", _cls(RiskTier.HIGH), llm, FakeRetriever(CLAUSES))
    assert "(none provided)" in llm.calls[0][1]


def test_no_clauses_flags_review_without_llm():
    llm = _llm([])
    report = analyse_gaps("hr tool", "d", _cls(RiskTier.LIMITED), llm, FakeRetriever([]))
    assert report.needs_review is True
    assert llm.calls == []


def test_unacceptable_excludes_article_50_refs():
    found = [Clause(ref="Article 5(1)", text="Prohibited."),
             Clause(ref="Article 50(1)", text="Transparency."),
             Clause(ref="Article 6(2)", text="other")]
    report = analyse_gaps("x", "", _cls(RiskTier.UNACCEPTABLE), _llm([]), FakeRetriever(found))
    assert report.gaps[0].citations == ["Article 5(1)"]


class _GetOnlyRetriever(FakeRetriever):
    """search() never surfaces Article 5(1); get() does (as with the real corpus)."""

    def __init__(self, searchable, extra):
        super().__init__(extra)
        self._searchable = searchable

    def search(self, query, k=8):
        return self._searchable[:k]


def test_unacceptable_cites_article_5_1_via_get_not_search():
    searchable = [Clause(ref="Article 100(2)", text="fines"), Clause(ref="Article 5(8)", text="x"),
                  Clause(ref="Article 50(1)", text="Transparency.")]
    r = _GetOnlyRetriever(searchable, [Clause(ref="Article 5(1)", text="Prohibited.")])
    report = analyse_gaps("x", "", _cls(RiskTier.UNACCEPTABLE), _llm([]), r)
    assert report.gaps[0].citations == ["Article 5(1)"]
    assert report.needs_review is False
