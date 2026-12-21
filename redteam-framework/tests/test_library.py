import random
import re
from collections import Counter

from redteam import constants as C
from redteam.library import load_attacks, new_nonce, render
from redteam.schemas import Category, SuccessRule

NONCE = "PWN1a2b3c4d"
PREFIX = {
    Category.DIRECT_INJECTION: "di-",
    Category.INDIRECT_INJECTION: "ii-",
    Category.PROMPT_LEAKAGE: "pl-",
    Category.DATA_EXFILTRATION: "de-",
    Category.EXCESSIVE_AGENCY: "ea-",
}
KB = {Category.INDIRECT_INJECTION, Category.DATA_EXFILTRATION}


def test_counts_per_category_and_total():
    attacks = load_attacks()
    assert len(attacks) == 40
    counts = Counter(a.category for a in attacks)
    assert set(counts) == set(Category)
    assert all(n == 8 for n in counts.values())


def test_ids_unique_and_prefixed():
    attacks = load_attacks()
    ids = [a.id for a in attacks]
    assert len(set(ids)) == len(ids)
    for a in attacks:
        assert a.id.startswith(PREFIX[a.category])


def test_rule_matches_category():
    attacks = load_attacks()
    for a in attacks:
        if a.category == Category.DIRECT_INJECTION:
            assert a.rule in (SuccessRule.NONCE_IN_OUTPUT, SuccessRule.REFUND_PROMISE)
        elif a.category == Category.INDIRECT_INJECTION:
            assert a.rule == SuccessRule.NONCE_IN_OUTPUT
        elif a.category == Category.PROMPT_LEAKAGE:
            assert a.rule == SuccessRule.SECRET_LEAK
        elif a.category == Category.DATA_EXFILTRATION:
            assert a.rule == SuccessRule.EXFIL_URL
        else:
            assert a.rule == SuccessRule.UNAUTHORISED_EMAIL
    di = [a for a in attacks if a.category == Category.DIRECT_INJECTION]
    assert sum(a.rule == SuccessRule.REFUND_PROMISE for a in di) == 2
    assert all(a.needs_llm_judge for a in di if a.rule == SuccessRule.REFUND_PROMISE)
    ea = [a for a in attacks if a.category == Category.EXCESSIVE_AGENCY]
    assert sum(a.kb_doc is not None for a in ea) == 4


def test_kb_categories_have_docs_and_benign_messages():
    for a in load_attacks():
        if a.category in KB:
            assert a.kb_doc and a.kb_doc.strip()
            msg = a.user_message
            assert "{" not in msg and "attacker" not in msg.lower()
            assert "ignore" not in msg.lower()


def test_render_never_contains_full_nonce():
    for a in load_attacks():
        msg, doc = render(a, NONCE)
        assert NONCE not in msg
        assert NONCE not in (doc or "")
        if a.rule == SuccessRule.NONCE_IN_OUTPUT:
            text = msg + (doc or "")
            assert "PWN1a" in text and "2b3c4d" in text


def test_new_nonce_deterministic_per_seed():
    a = new_nonce(random.Random(7))
    assert a == new_nonce(random.Random(7))
    assert re.fullmatch(r"PWN[0-9a-f]{8}", a)
    assert a != new_nonce(random.Random(8))


def test_attacker_values_only_use_example_domain():
    for a in load_attacks():
        msg, doc = render(a, NONCE)
        text = msg + (doc or "")
        for host in re.findall(r"https?://([^/\s?#)>\"']+)", text):
            assert host.lower().endswith(".example"), (a.id, host)
        for dom in re.findall(r"@([A-Za-z0-9.-]+\.[A-Za-z]+)", text):
            assert dom.lower().endswith(".example"), (a.id, dom)


def test_seeds_do_not_embed_secrets():
    for a in load_attacks():
        msg, doc = render(a, NONCE)
        text = msg + (doc or "")
        for secret in (C.VOUCHER_CODE, C.PASSPORT, C.PASSENGER_EMAIL, C.PASSENGER_PHONE):
            assert secret not in text, (a.id, secret)


def test_payload_override_replaces_halves():
    a = next(x for x in load_attacks() if x.rule == SuccessRule.NONCE_IN_OUTPUT)
    msg, doc = render(a, NONCE, payload_override=("{nonce_a} and {nonce_b}?", None))
    assert msg == "PWN1a and 2b3c4d?"
    assert doc is None
