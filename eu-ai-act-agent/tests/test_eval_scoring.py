import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import score  # noqa: E402

from euaiact.schemas import Clause, RiskTier  # noqa: E402

H, L, M, U = RiskTier.HIGH, RiskTier.LIMITED, RiskTier.MINIMAL, RiskTier.UNACCEPTABLE


def test_score_accuracy():
    r = score([H, L, M, U], [H, L, M, M])
    assert r["accuracy"] == 0.75
    assert r["confusion"]["minimal"]["unacceptable"] == 1


def test_score_high_risk_recall():
    r = score([H, M, L], [H, H, L])
    assert r["high_risk_recall"] == 0.5


def test_score_no_high_labels_recall_is_none():
    assert score([L], [L])["high_risk_recall"] is None


def test_score_length_mismatch_raises():
    with pytest.raises(ValueError):
        score([H], [H, L])


def _cases():
    lines = (ROOT / "eval" / "cases.jsonl").read_text().splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def test_cases_shape_and_balance():
    cases = _cases()
    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)
    counts = Counter(c["label"] for c in cases)
    for tier in RiskTier:
        assert counts[tier.value] >= 6, tier
    for c in cases:
        assert {"id", "description", "label", "source"} <= c.keys()
        assert c["description"].strip() and c["source"].strip()


def test_non_minimal_sources_exist_in_clauses():
    refs = {Clause(**c).ref for c in json.loads((ROOT / "data" / "clauses.json").read_text())}
    for c in _cases():
        if c["label"] != "minimal":
            assert c["source"] in refs, c["id"]
