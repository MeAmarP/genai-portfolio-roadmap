import pytest
from pydantic import ValidationError

from euaiact.schemas import ANNEX_IV_HEADINGS, AnnexIVDraft, AnnexSection, RiskTier


def _sections(n):
    return [
        AnnexSection(number=i, heading=f"h{i}", body="b", citations=[])
        for i in range(1, n + 1)
    ]


def test_rank_orders_tiers():
    assert (
        RiskTier.UNACCEPTABLE.rank()
        > RiskTier.HIGH.rank()
        > RiskTier.LIMITED.rank()
        > RiskTier.MINIMAL.rank()
    )


def test_annex_iv_requires_nine_sections():
    with pytest.raises(ValidationError):
        AnnexIVDraft(sections=_sections(8))
    assert len(AnnexIVDraft(sections=_sections(9)).sections) == 9


def test_annex_iv_headings_has_nine():
    assert len(ANNEX_IV_HEADINGS) == 9


def test_annex_section_without_citations_validates():
    s = AnnexSection.model_validate({"number": 1, "heading": "h", "body": "b"})
    assert s.citations == []


def test_annex_iv_headings_nine_and_no_stray_space_before_semicolon():
    assert len(ANNEX_IV_HEADINGS) == 9
    assert all(" ;" not in h for h in ANNEX_IV_HEADINGS)
    assert "Union; where" in ANNEX_IV_HEADINGS[6]
