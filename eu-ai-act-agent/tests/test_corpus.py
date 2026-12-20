from pathlib import Path

from euaiact.corpus import parse_clauses

FIXTURE = Path(__file__).parent / "fixtures" / "mini_act.txt"


def test_parse_clauses_refs():
    clauses = parse_clauses(FIXTURE.read_text())
    assert [c.ref for c in clauses] == [
        "Article 5(1)",
        "Article 6(1)",
        "Article 6(2)",
        "Annex III, point 4",
        "Article 3",
    ]


def test_parse_clauses_text_not_empty():
    clauses = parse_clauses(FIXTURE.read_text())
    assert all(c.text.strip() for c in clauses)
    by_ref = {c.ref: c.text for c in clauses}
    assert "subliminal" in by_ref["Article 5(1)"]
    assert "CV screening" in by_ref["Annex III, point 4"]
    assert "CHAPTER" not in by_ref["Annex III, point 4"]


def test_annex_sections_restart_numbering():
    path = Path(__file__).parent / "fixtures" / "mini_sections.txt"
    clauses = parse_clauses(path.read_text())
    assert [c.ref for c in clauses] == [
        "Annex VIII, Section A, point 1",
        "Annex VIII, Section A, point 2",
        "Annex VIII, Section B, point 1",
        "Annex VIII, Section B, point 2",
        "Annex VIII, Section C, point 1",
    ]
    by_ref = {c.ref: c.text for c in clauses}
    assert by_ref["Annex VIII, Section A, point 2"] == "The trade name."
    assert "Section" not in by_ref["Annex VIII, Section A, point 2"]
    assert by_ref["Annex VIII, Section C, point 1"] == "The name of the deployer."
