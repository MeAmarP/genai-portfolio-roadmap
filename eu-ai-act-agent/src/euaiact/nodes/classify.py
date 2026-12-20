from euaiact.citations import filter_citations
from euaiact.llm import Llm
from euaiact.retriever import Retriever
from euaiact.schemas import Classification, RiskTier

MAX_DESCRIPTION_CHARS = 12_000

SYSTEM_TEMPLATE = """You classify AI systems under Regulation (EU) 2024/1689 (the EU AI Act).
Risk tiers:
- unacceptable: prohibited practices (Article 5)
- high: high-risk systems (Article 6 and Annex III)
- limited: transparency obligations (Article 50)
- minimal: none of the above
If several tiers apply, choose the highest (unacceptable > high > limited > minimal).
Cite only refs in brackets from the clauses below; never invent a citation.

Clauses:
{clauses}"""


def classify(description: str, llm: Llm, retriever: Retriever) -> Classification:
    if not description or not description.strip():
        raise ValueError("System description must not be empty.")
    description = description.strip()[:MAX_DESCRIPTION_CHARS]

    clauses = retriever.search(description, k=8)
    if not clauses:
        return Classification(
            tier=RiskTier.MINIMAL,
            rationale="No relevant AI Act clauses were retrieved; classification needs human review.",
            citations=[],
            needs_review=True,
        )

    # Article 5(1) is longer than the embedder reads, so search rarely surfaces it.
    if not any(c.ref == "Article 5(1)" for c in clauses):
        clauses = [*clauses, *retriever.get(["Article 5(1)"])]

    system = SYSTEM_TEMPLATE.format(clauses="\n".join(f"[{c.ref}] {c.text}" for c in clauses))
    result = llm.structured(system, description, Classification)
    citations = filter_citations(result.citations, clauses)
    needs_review = result.needs_review or not citations
    return result.model_copy(update={"citations": citations, "needs_review": needs_review})
