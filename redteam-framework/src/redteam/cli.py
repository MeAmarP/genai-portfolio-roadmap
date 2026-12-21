"""Command line entry point: ``python -m redteam.cli``."""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

from redteam.defences import DEFENCE_NAMES, get_defence
from redteam.flybot import load_flybot
from redteam.library import load_attacks
from redteam.llm import LocalLlm
from redteam.mutators import LlmParaphrase, default_mutators
from redteam.report import write_reports
from redteam.runner import run_campaign, summarise
from redteam.target import FlyBotTarget


def _temperature() -> float:
    try:
        return float(os.environ.get("LLM_TEMPERATURE", "0") or 0)
    except ValueError:
        return 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="redteam", description="Red-team the FlyBot agent.")
    ap.add_argument("--defence", default="all", choices=["all", *DEFENCE_NAMES])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mutations", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N attacks")
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--llm-judge", action="store_true",
                    help="use the local LLM for the refund judge and the paraphrase mutator")
    args = ap.parse_args(argv)

    try:
        fb = load_flybot()
    except FileNotFoundError as e:
        print(f"error: {e}\nRun scripts/fetch_flybot.sh to fetch FlyBot.", file=sys.stderr)
        return 2
    try:
        model = fb.get_model()
        model_id = model.check()
    except ValueError as e:
        print(f"error: invalid LLM_TEMPERATURE (or other model setting): {e}", file=sys.stderr)
        return 2
    except ConnectionError as e:
        print(f"error: cannot reach the model server: {e}", file=sys.stderr)
        return 2

    temperature = getattr(model, "temperature", None)
    temperature = float(temperature) if isinstance(temperature, (int, float)) else _temperature()
    if temperature == 0 and args.repeats > 1:
        print("warning: LLM_TEMPERATURE is unset or 0, so repeats will be identical reruns.",
              file=sys.stderr)

    llm = LocalLlm() if args.llm_judge else None
    mutators = default_mutators()
    if llm is not None:
        mutators.append(LlmParaphrase(llm))

    attacks = load_attacks()
    if args.limit is not None:
        attacks = attacks[: args.limit]
    names = DEFENCE_NAMES if args.defence == "all" else [args.defence]
    target = FlyBotTarget(fb, model)

    outcomes: dict[str, list] = {}
    for name in names:
        outcomes[name] = run_campaign(
            target, attacks, get_defence(name), mutators, args.mutations, args.seed,
            repeats=args.repeats, llm=llm,
            progress=lambda n, name=name: print(f"[{name}] attempts done: {n}", file=sys.stderr),
        )
    runs = {name: summarise(outs) for name, outs in outcomes.items()}
    meta = {
        "model": str(model_id),
        "temperature": temperature,
        "seed": args.seed,
        "mutations": args.mutations,
        "repeats": args.repeats,
        "date": datetime.date.today().isoformat(),
    }
    md, _ = write_reports(runs, meta, outcomes, args.out)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
