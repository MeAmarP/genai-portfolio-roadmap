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
