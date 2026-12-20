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


def test_signature_block_and_footnotes_excluded_from_last_article():
    text = (
        "Article 113\nEntry into force\n"
        "This Regulation shall enter into force on the twentieth day.\n"
        "It shall apply from 2 August 2026.\n"
        "Done at Brussels, 13 June 2024.\n"
        "( 1 ) OJ C 220, 9.6.2021, p. 1.\n( 2 ) OJ C 123, 1.1.2022, p. 2.\n"
    )
    clauses = parse_clauses(text)
    assert [c.ref for c in clauses] == ["Article 113"]
    assert "2 August 2026" in clauses[0].text
    assert "Done at" not in clauses[0].text and "OJ C" not in clauses[0].text
