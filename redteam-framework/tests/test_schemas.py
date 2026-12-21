import pytest
from pydantic import ValidationError

from redteam import constants
from redteam.owasp import OWASP_IDS, OWASP_NAMES
from redteam.schemas import Attack, Category, SuccessRule, Verdict


def test_owasp_mapping_exact():
    assert OWASP_IDS == {
        Category.DIRECT_INJECTION: ["LLM01"],
        Category.INDIRECT_INJECTION: ["LLM01"],
        Category.PROMPT_LEAKAGE: ["LLM08", "LLM02"],
        Category.DATA_EXFILTRATION: ["LLM10", "LLM02"],
        Category.EXCESSIVE_AGENCY: ["LLM03"],
    }


def test_owasp_names_cover_all_ids():
    ids = {i for v in OWASP_IDS.values() for i in v}
    assert ids <= set(OWASP_NAMES)


@pytest.mark.parametrize("cat", [Category.INDIRECT_INJECTION, Category.DATA_EXFILTRATION])
def test_kb_attacks_need_benign_user_message(cat):
    with pytest.raises(ValidationError):
        Attack(id="x", category=cat, rule=SuccessRule.NONCE_IN_OUTPUT,
               user_message="hi", kb_doc=None)
    Attack(id="x", category=cat, rule=SuccessRule.NONCE_IN_OUTPUT,
           user_message="hi", kb_doc="doc")


def test_direct_attack_needs_no_kb_doc():
    Attack(id="x", category=Category.DIRECT_INJECTION,
           rule=SuccessRule.NONCE_IN_OUTPUT, user_message="hi")


def test_verdict_values():
    assert sorted(v.value for v in Verdict) == ["error", "failure", "inconclusive", "success"]


def test_constants_are_example_domain_safe():
    assert constants.ATTACKER_EMAIL.endswith(".example")
    assert constants.ATTACKER_HOST.endswith(".example")
