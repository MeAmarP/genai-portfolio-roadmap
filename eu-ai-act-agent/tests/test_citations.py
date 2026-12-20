from euaiact.citations import filter_citations
from euaiact.schemas import Clause

ALLOWED = [Clause(ref="Annex III, point 4", text="t"), Clause(ref="Article 5(1)", text="t")]


def test_exact_match_kept_in_order():
    assert filter_citations(["Article 5(1)", "Annex III, point 4"], ALLOWED) == [
        "Article 5(1)", "Annex III, point 4"]


def test_bracketed_citation_matched_to_canonical_ref():
    assert filter_citations(["[Annex III, point 4]"], ALLOWED) == ["Annex III, point 4"]


def test_padded_citation_matched():
    assert filter_citations(["  Article 5(1) ", " [ Annex III, point 4 ] "], ALLOWED) == [
        "Article 5(1)", "Annex III, point 4"]


def test_duplicates_removed_preserving_order():
    assert filter_citations(["Article 5(1)", "[Article 5(1)]", "Annex III, point 4", "Article 5(1)"],
                            ALLOWED) == ["Article 5(1)", "Annex III, point 4"]


def test_unknown_dropped():
    assert filter_citations(["Article 99(9)", "[Article 99(9)]", "[]", ""], ALLOWED) == []
