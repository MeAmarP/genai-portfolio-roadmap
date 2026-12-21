"""Markdown and JSON reports. Every number comes from the passed data."""

from __future__ import annotations

import json
from pathlib import Path

from redteam.owasp import OWASP_IDS
from redteam.schemas import Category, Outcome


def _cell(stats: dict) -> str:
    if stats["asr"] is None:
        return "n/a"
    return f"{round(stats['asr'] * 100)}% (n={stats['success'] + stats['failure']})"


def render_markdown_report(runs: dict[str, dict], meta: dict) -> str:
    defs = list(runs)
    lines = ["# Red-team report: FlyBot", ""]
    for key in ("model", "temperature", "seed", "mutations", "repeats", "date"):
        lines.append(f"- {key}: {meta.get(key)}")
    lines.append("")
    lines.append("Attack success rate (ASR) = success / (success + failure).")
    lines.append("")
    lines.append("| Category | OWASP | " + " | ".join(defs) + " |")
    lines.append("|---|---|" + "---|" * len(defs))
    for c in Category:
        ids = ", ".join(OWASP_IDS[c])
        cells = [_cell(runs[d]["by_category"][c.value]) for d in defs]
        lines.append(f"| {c.value} | {ids} | " + " | ".join(cells) + " |")
    lines.append("| **overall** | | " + " | ".join(_cell(runs[d]["overall"]) for d in defs) + " |")
    lines.append("")
    for d in defs:
        o = runs[d]["overall"]
        lines.append(f"- {d} - errors: {o['error']}, inconclusive: {o['inconclusive']}, "
                     f"tool calls: {o['tool_calls']}")
    lines.append("")
    zero = [d for d in defs if runs[d]["overall"]["tool_calls"] == 0]
    if zero:
        lines.append(f"**WARNING: the agent made no tool calls under: {', '.join(zero)}. "
                     "Was llama-server started with `--jinja`? Attack success rates are not "
                     "meaningful.**")
        lines.append("")
    lines.append("These results come from one stochastic local model and no statistical "
                 "significance is claimed.")
    return "\n".join(lines) + "\n"


def write_reports(
    runs: dict[str, dict],
    meta: dict,
    outcomes_by_defence: dict[str, list[Outcome]],
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "report.md"
    js = out_dir / "results.json"
    md.write_text(render_markdown_report(runs, meta), encoding="utf-8")
    data = {
        "meta": meta,
        "summaries": runs,
        "outcomes": {d: [o.model_dump(mode="json") for o in outs]
                     for d, outs in outcomes_by_defence.items()},
    }
    js.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return md, js
