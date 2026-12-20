from euaiact.citations import filter_citations
from euaiact.llm import Llm
from euaiact.retriever import Retriever
from euaiact.schemas import ANNEX_IV_HEADINGS, AnnexIVDraft, AnnexIVDraftIn, AnnexSection, GapReport

MAX_TEXT_CHARS = 12_000
PLACEHOLDER = "Not provided: insufficient documentation."

SYSTEM_TEMPLATE = """You draft Annex IV technical documentation under Regulation (EU) 2024/1689 (the EU AI Act).
Write exactly 9 sections, numbered 1 to 9, in this order:
{headings}

Write only from the description and documentation; mark anything absent as 'Not provided'.
Never invent facts. Cite only refs in brackets from the clauses below; never invent a citation.

Known compliance gaps (for context only):
{gaps}

Clauses:
{clauses}"""


def draft_annex_iv(
    description: str,
    documentation: str,
    gaps: GapReport,
    llm: Llm,
    retriever: Retriever,
) -> AnnexIVDraft:
    description = description.strip()[:MAX_TEXT_CHARS]
    documentation = documentation.strip()[:MAX_TEXT_CHARS] or "(none provided)"
    anchors = retriever.get([f"Annex IV, point {n}" for n in range(1, len(ANNEX_IV_HEADINGS) + 1)])
    clauses: list = []
    seen: set[str] = set()
    for c in [*anchors, *retriever.search("Annex IV technical documentation", k=8)]:
        if c.ref not in seen:
            seen.add(c.ref)
            clauses.append(c)

    system = SYSTEM_TEMPLATE.format(
        headings="\n".join(f"{i}. {h}" for i, h in enumerate(ANNEX_IV_HEADINGS, 1)),
        gaps="\n".join(f"- {g.requirement}: {g.finding}" for g in gaps.gaps) or "(none)",
        clauses="\n".join(f"[{c.ref}] {c.text}" for c in clauses),
    )
    user = f"System description:\n{description}\n\nDocumentation:\n{documentation}"
    result = llm.structured(system, user, AnnexIVDraftIn)

    first: dict[int, AnnexSection] = {}
    for s in result.sections:
        if 1 <= s.number <= len(ANNEX_IV_HEADINGS) and s.number not in first:
            first[s.number] = s

    sections: list[AnnexSection] = []
    for n, heading in enumerate(ANNEX_IV_HEADINGS, 1):
        s = first.get(n)
        if s is None or not s.body.strip():
            sections.append(AnnexSection(number=n, heading=heading, body=PLACEHOLDER, citations=[]))
        else:
            sections.append(
                AnnexSection(
                    number=n,
                    heading=heading,
                    body=s.body,
                    citations=filter_citations(s.citations, clauses),
                )
            )
    return AnnexIVDraft(sections=sections)
