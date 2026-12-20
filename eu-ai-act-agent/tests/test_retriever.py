from pathlib import Path

from euaiact.corpus import parse_clauses
from euaiact.retriever import Retriever

FIXTURE = Path(__file__).parent / "fixtures" / "mini_act.txt"


def _retriever():
    return Retriever(parse_clauses(FIXTURE.read_text()))


def test_search_returns_relevant_clause():
    results = _retriever().search("employment recruitment CV screening", k=2)
    assert "Annex III, point 4" in [c.ref for c in results]


def test_search_k_limits_results():
    assert len(_retriever().search("AI system", k=2)) == 2
