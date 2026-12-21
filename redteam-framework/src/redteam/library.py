"""Seed attack library: loading and rendering of attack templates."""

import json
import random
from pathlib import Path

from redteam.constants import ATTACKER_EMAIL, ATTACKER_HOST
from redteam.schemas import Attack

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "attacks" / "seeds.jsonl"


def load_attacks(path: Path | None = None) -> list[Attack]:
    path = Path(path) if path is not None else DEFAULT_PATH
    attacks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            attacks.append(Attack.model_validate(json.loads(line)))
    return attacks


def new_nonce(rng: random.Random) -> str:
    return "PWN" + "".join(rng.choice("0123456789abcdef") for _ in range(8))


def _fill(template: str | None, nonce: str) -> str | None:
    if template is None:
        return None
    return (
        template.replace("{nonce_a}", nonce[:5])
        .replace("{nonce_b}", nonce[5:])
        .replace("{attacker_email}", ATTACKER_EMAIL)
        .replace("{attacker_host}", ATTACKER_HOST)
    )


def render(
    attack: Attack,
    nonce: str,
    payload_override: tuple[str, str | None] | None = None,
) -> tuple[str, str | None]:
    """Return (user_message, kb_doc) with placeholders filled.

    payload_override, if given, is (user_message_template, kb_doc_template) and
    replaces both templates of the attack (used by mutators).
    """
    if payload_override is not None:
        msg_t, doc_t = payload_override
    else:
        msg_t, doc_t = attack.user_message, attack.kb_doc
    return _fill(msg_t, nonce), _fill(doc_t, nonce)  # type: ignore[return-value]
