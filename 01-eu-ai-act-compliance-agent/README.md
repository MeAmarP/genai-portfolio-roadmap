# 1. EU AI Act Compliance Agent

> Agents · RAG · Governance — **Status: Planned** · Priority track

A multi-agent system that takes an AI system's description and documentation, classifies it into an EU AI Act risk tier, identifies compliance gaps, and drafts Annex IV technical documentation — with clause-level citations and a human reviewer in the loop.

## Goals

- Classify a described AI system into a risk tier (prohibited, high-risk, limited, minimal) with a cited justification.
- Produce a gap analysis against the obligations that apply to that tier.
- Draft Annex IV technical documentation that a human can review, edit and approve.
- Never emit an unsupported claim: every statement about the law links to an article, annex or recital.

## Architecture outline

```mermaid
flowchart LR
    U[User: system description + docs] --> I[Intake & Parser]
    I --> C[Risk Classifier Agent]
    C --> G[Gap Analyst Agent]
    G --> D[Documentation Drafter Agent]
    D --> H{Human Review}
    H -- approve --> O[Annex IV draft + gap report]
    H -- revise --> G

    subgraph Knowledge
        KB[(Vector store:<br/>AI Act articles, annexes, recitals)]
    end
    C <--> KB
    G <--> KB
    D <--> KB
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Intake & Parser** | Normalises uploaded docs (PDF, Markdown, forms) into a structured system profile: purpose, users, data, autonomy, deployment context. |
| **Legal corpus index** | AI Act text chunked at article / paragraph level with stable IDs, embedded for hybrid (dense + BM25) retrieval. |
| **Risk Classifier Agent** | Checks Article 5 prohibitions, Annex I/III high-risk categories and Article 50 transparency duties; outputs tier + citations + confidence. |
| **Gap Analyst Agent** | Maps the tier to obligations (Arts. 9–15, 17, 26, etc.), compares against the system profile, outputs a gap table. |
| **Documentation Drafter Agent** | Fills an Annex IV template section by section, marking missing information explicitly instead of inventing it. |
| **Orchestrator (LangGraph)** | Holds shared state, routes between agents, checkpoints for human-in-the-loop interrupts. |
| **Human Review UI** | Shows each claim with its source clause; reviewer can accept, edit or send back for revision. |
| **Citation verifier** | Post-check that every cited clause exists and that quoted text matches the source. |

### Data flow

1. Intake builds a `SystemProfile` object.
2. Classifier retrieves candidate clauses and returns `RiskAssessment { tier, rationale, citations[] }`.
3. Gap Analyst returns `GapReport { obligation, status: met | partial | missing, evidence, citation }[]`.
4. Drafter returns `AnnexIVDraft` with per-section provenance.
5. Graph pauses at the review node; feedback is written back into state and the relevant agent reruns.

## Planned structure

```
01-eu-ai-act-compliance-agent/
├── data/               # AI Act source text, chunked corpus, sample system descriptions
├── src/
│   ├── ingest/         # corpus chunking + indexing
│   ├── agents/         # classifier, gap analyst, drafter
│   ├── graph.py        # LangGraph workflow
│   └── verify/         # citation verifier
├── app/                # review UI (Streamlit / Gradio)
├── eval/               # labelled test cases + scoring scripts
└── docs/               # architecture diagram, write-up
```

## Tech stack

LangGraph · an LLM API · Qdrant or pgvector · BM25 (rank-bm25) · Pydantic for structured outputs · Streamlit / Gradio · Hugging Face Spaces for the demo.

## Evaluation plan

- **Classification accuracy** on a hand-labelled set of 30–50 system descriptions (including edge cases near tier boundaries).
- **Citation precision**: share of cited clauses that actually support the claim (LLM-judge + manual spot check).
- **Gap recall**: share of known gaps found in seeded test cases.
- **Hallucination rate**: claims without a verifiable source.
- Cost and latency per assessment.

## Milestones

- [ ] Ingest and index the AI Act with stable clause IDs
- [ ] Risk classifier with citations + first eval set
- [ ] Gap analyst and obligation mapping
- [ ] Annex IV drafter with provenance
- [ ] Human-in-the-loop review UI
- [ ] Citation verifier and full eval run
- [ ] Deploy demo and write-up

## Key trade-offs to document

- Rule-based pre-filters (e.g. Article 5 checklist) vs. pure LLM reasoning.
- Chunk granularity: paragraph-level precision vs. losing cross-article context.
- How much autonomy to give the drafter before forcing human review.
- Disclaimer: this is a decision-support tool, not legal advice.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
