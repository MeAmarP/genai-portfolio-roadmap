from euaiact.schemas import DISCLAIMER, AnnexIVDraft, Classification, GapReport

REVIEW_FLAG = "⚠️ **NEEDS REVIEW**"


def _cites(citations: list[str]) -> str:
    return f" _(Citations: {', '.join(citations)})_" if citations else " _(no citations)_"


def render_markdown(
    classification: Classification, gaps: GapReport, draft: AnnexIVDraft | None
) -> str:
    lines = ["# EU AI Act Compliance Report", "", "## Risk classification", ""]
    lines.append(f"**Tier:** {classification.tier.value}")
    if classification.needs_review:
        lines.append(f"{REVIEW_FLAG}: classification could not be fully verified.")
    lines.append("")
    lines.append(f"{classification.rationale}{_cites(classification.citations)}")

    lines += ["", "## Compliance gaps", ""]
    if gaps.needs_review:
        lines += [f"{REVIEW_FLAG}: gap analysis may be incomplete.", ""]
    if not gaps.gaps:
        lines.append("No gaps reported.")
    for g in gaps.gaps:
        lines.append(f"- **[{g.severity}] {g.requirement}**: {g.finding}{_cites(g.citations)}")

    if draft is not None:
        lines += ["", "## Annex IV technical documentation draft"]
        for s in draft.sections:
            lines += ["", f"### {s.number}. {s.heading}", "", f"{s.body}{_cites(s.citations)}"]

    lines += ["", "---", "", DISCLAIMER]
    return "\n".join(lines) + "\n"
