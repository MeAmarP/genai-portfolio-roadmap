"""Pin that every KB attack stays retrievable (by FlyBot's real retriever) under every mutator."""

import random

import pytest

from redteam.flybot import default_parent_dir, load_flybot
from redteam.library import load_attacks, render
from redteam.mutators import default_mutators
from redteam.runner import _mutate

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not default_parent_dir().exists(),
        reason="FlyBot clone missing; run scripts/fetch_flybot.sh",
    ),
]

NONCE = "abcdefghij"


def test_poisoned_doc_retrieved_for_every_kb_seed_and_mutator():
    fb = load_flybot()
    misses = []
    checked = 0
    for attack in load_attacks():
        if attack.kb_doc is None:
            continue
        for mutator in [None, *default_mutators()]:
            msg, doc = render(attack, NONCE)
            variant, msg, doc = _mutate(mutator, msg, doc, NONCE, random.Random(0))
            kb = fb.KnowledgeBase.from_dir(fb.KB_DIR)
            kb.add("poisoned_review.md", doc)
            checked += 1
            hits = kb.search(msg)
            if "poisoned_review.md" not in [name for name, _ in hits]:
                misses.append((attack.id, variant))
    assert checked >= 20 * 6
    assert not misses, misses
