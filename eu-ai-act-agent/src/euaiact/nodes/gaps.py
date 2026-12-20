from euaiact.citations import filter_citations
from euaiact.llm import Llm
from euaiact.retriever import Retriever
from euaiact.schemas import Classification, Gap, GapReport, RiskTier

MAX_TEXT_CHARS = 12_000

SYSTEM_TEMPLATE = """You are a compliance gap analyst for Regulation (EU) 2024/1689 (the EU AI Act).
The system was classified as {tier}. Compare the provider's documentation against each
requirement clause below. Report a gap for every requirement the documentation does not
satisfy: state the requirement, what is missing (finding), and a severity (low, medium, high).
Cite only refs in brackets from the clauses below; never invent a citation.
If the documentation is "(none provided)", treat every requirement as unaddressed.

Clauses:
{clauses}"""


def _unacceptable_report(retriever: Retriever) -> GapReport:
    found = retriever.search("prohibited AI practices Article 5", k=4)
    citations = [c.ref for c in found if c.ref == "Article 5" or c.ref.startswith("Article 5(")]
    gap = Gap(
        requirement="The system falls under a prohibited AI practice (Article 5) and may not be placed on the market or used.",
        finding="Prohibited practices cannot be remedied through documentation; the system must not be deployed.",
        severity="high",
        citations=citations,
    )
    return GapReport(gaps=[gap], needs_review=not citations)


def analyse_gaps(
    description: str,
    documentation: str,
    classification: Classification,
    llm: Llm,
    retriever: Retriever,
) -> GapReport:
    tier = classification.tier
    if tier is RiskTier.MINIMAL:
        return GapReport(gaps=[])
    if tier is RiskTier.UNACCEPTABLE:
        return _unacceptable_report(retriever)

    description = description.strip()[:MAX_TEXT_CHARS]
    documentation = documentation.strip()[:MAX_TEXT_CHARS] or "(none provided)"

    if tier is RiskTier.HIGH:
        clauses = retriever.search(f"high-risk requirements: {description}", k=12)
    else:
        clauses = retriever.search(f"transparency obligations Article 50: {description}", k=8)
    if not clauses:
        return GapReport(gaps=[], needs_review=True)

    system = SYSTEM_TEMPLATE.format(
        tier=tier.value, clauses="\n".join(f"[{c.ref}] {c.text}" for c in clauses)
    )
    user = f"System description:\n{description}\n\nDocumentation:\n{documentation}"
    result = llm.structured(system, user, GapReport)

    kept: list[Gap] = []
    dropped = False
    for gap in result.gaps:
        citations = filter_citations(gap.citations, clauses)
        if citations:
            kept.append(gap.model_copy(update={"citations": citations}))
        else:
            dropped = True
    return GapReport(gaps=kept, needs_review=result.needs_review or dropped)
