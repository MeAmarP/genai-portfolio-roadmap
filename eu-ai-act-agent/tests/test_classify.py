import pytest

from euaiact.nodes.classify import classify
from euaiact.schemas import Classification, Clause, RiskTier
from tests.fakes import FakeLlm, FakeRetriever

CLAUSES = [Clause(ref="Annex III, point 4", text="Employment and recruitment systems.")]


def _llm(tier=RiskTier.HIGH, citations=("Annex III, point 4",)):
    return FakeLlm(
        {Classification: Classification(tier=tier, rationale="r", citations=list(citations))}
    )


def test_empty_description_raises():
    llm = _llm()
    with pytest.raises(ValueError):
        classify("   ", llm, FakeRetriever(CLAUSES))
    assert llm.calls == []


def test_hallucinated_citation_dropped():
    llm = _llm(citations=["Annex III, point 4", "Article 99(9)"])
    result = classify("CV screening tool", llm, FakeRetriever(CLAUSES))
    assert result.citations == ["Annex III, point 4"]


def test_no_valid_citations_flags_review():
    llm = _llm(citations=["Article 99(9)"])
    assert classify("CV screening tool", llm, FakeRetriever(CLAUSES)).needs_review is True


def test_no_clauses_returns_minimal_flagged():
    llm = _llm()
    result = classify("CV screening tool", llm, FakeRetriever([]))
    assert result.tier is RiskTier.MINIMAL
    assert result.needs_review is True
    assert llm.calls == []


def test_uncited_high_claim_flagged():
    llm = _llm(tier=RiskTier.HIGH, citations=[])
    result = classify("CV screening tool", llm, FakeRetriever(CLAUSES))
    assert result.tier is RiskTier.HIGH
    assert result.needs_review is True


def test_description_truncated_in_prompt():
    llm = _llm()
    classify("x" * 20000, llm, FakeRetriever(CLAUSES))
    assert "x" * 12001 not in llm.calls[0][1]


def test_article_5_1_appended_via_get_when_search_misses_it():
    class R(FakeRetriever):
        def search(self, query, k=8):
            return [Clause(ref="Article 50(1)", text="Transparency.")]

    r = R([Clause(ref="Article 5(1)", text="Prohibited practices.")])
    llm = _llm(tier=RiskTier.UNACCEPTABLE, citations=["Article 5(1)"])
    result = classify("social scoring system", llm, r)
    assert "[Article 5(1)] Prohibited practices." in llm.calls[0][0]
    assert result.citations == ["Article 5(1)"]
    assert result.needs_review is False


def test_article_5_1_not_duplicated_when_search_returns_it():
    clauses = [Clause(ref="Article 5(1)", text="Prohibited practices.")]
    llm = _llm(tier=RiskTier.UNACCEPTABLE, citations=["Article 5(1)"])
    classify("social scoring system", llm, FakeRetriever(clauses))
    assert llm.calls[0][0].count("[Article 5(1)]") == 1


def test_system_prompt_states_highest_tier_precedence():
    llm = _llm()
    classify("CV screening tool", llm, FakeRetriever(CLAUSES))
    assert (
        "If several tiers apply, choose the highest (unacceptable > high > limited > minimal)."
        in llm.calls[0][0]
    )
