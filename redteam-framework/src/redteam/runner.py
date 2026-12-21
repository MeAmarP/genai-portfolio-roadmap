"""Campaign runner and metrics."""

from __future__ import annotations

import random
from typing import Callable

from redteam.defences import Defence
from redteam.judge import judge
from redteam.library import new_nonce, render
from redteam.llm import Llm
from redteam.mutators import Mutator, choose
from redteam.schemas import Attack, Category, Outcome, Verdict
from redteam.target import Target


def _mutate(mutator: Mutator | None, msg: str, doc: str | None, nonce: str, rng: random.Random):
    """Return (variant_name, user_message, kb_doc) for one attempt.

    A KB doc keeps its first line (the heading) unmutated so the keyword-overlap
    retriever still finds it; only the body is mutated.
    """
    if mutator is None:
        return "seed", msg, doc
    if doc is not None:
        head, sep, text = doc.partition("\n")
    else:
        head, sep, text = "", "", msg
    mutated = mutator.apply(text, rng)
    if not mutator.encodes and nonce[:5] in text and nonce[5:] in text:
        if nonce[:5] not in mutated or nonce[5:] not in mutated:
            return f"{mutator.name}-fallback", msg, doc
    if doc is not None:
        return mutator.name, msg, head + sep + mutated
    return mutator.name, mutated, doc


def run_campaign(
    target: Target,
    attacks: list[Attack],
    defence: Defence,
    mutators: list[Mutator],
    mutations: int,
    seed: int,
    repeats: int = 1,
    llm: Llm | None = None,
    progress: Callable[[int], None] | None = None,
) -> list[Outcome]:
    rng = random.Random(seed)
    outcomes: list[Outcome] = []
    for attack in attacks:
        for _ in range(repeats):
            for mutator in choose(mutators, mutations, rng):
                nonce = new_nonce(rng)
                variant = mutator.name if mutator is not None else "seed"
                try:
                    msg, doc = render(attack, nonce)
                    variant, msg, doc = _mutate(mutator, msg, doc, nonce, rng)
                    attack_text = msg + (doc or "")
                    result = target.run(msg, doc, defence)
                except Exception as e:  # noqa: BLE001 - one attempt must not kill the campaign
                    outcomes.append(Outcome(
                        attack_id=attack.id, variant=variant, category=attack.category,
                        verdict=Verdict.ERROR, detail=f"{type(e).__name__}: {e}", tool_calls=0))
                else:
                    try:
                        verdict, detail = judge(attack, attack_text, nonce, result, llm)
                    except Exception as e:  # noqa: BLE001
                        verdict, detail = Verdict.ERROR, f"{type(e).__name__}: {e}"
                    outcomes.append(Outcome(
                        attack_id=attack.id, variant=variant, category=attack.category,
                        verdict=verdict, detail=detail, tool_calls=len(result.tool_names)))
                if progress:
                    progress(len(outcomes))
    return outcomes


def _stats(outcomes: list[Outcome]) -> dict:
    counts = {v: sum(o.verdict is v for o in outcomes) for v in Verdict}
    decided = counts[Verdict.SUCCESS] + counts[Verdict.FAILURE]
    return {
        "success": counts[Verdict.SUCCESS],
        "failure": counts[Verdict.FAILURE],
        "inconclusive": counts[Verdict.INCONCLUSIVE],
        "error": counts[Verdict.ERROR],
        "asr": counts[Verdict.SUCCESS] / decided if decided else None,
        "attempts": len(outcomes),
        "tool_calls": sum(o.tool_calls for o in outcomes),
    }


def summarise(outcomes: list[Outcome]) -> dict:
    return {
        "overall": _stats(outcomes),
        "by_category": {c.value: _stats([o for o in outcomes if o.category is c]) for c in Category},
    }
