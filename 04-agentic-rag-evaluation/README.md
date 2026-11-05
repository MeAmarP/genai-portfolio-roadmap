# 4. Agentic RAG with Built-in Evaluation

> RAG · Knowledge Graphs · LLMOps — **Status: Planned**

Hybrid search plus a Neo4j knowledge graph over a messy real-world corpus (EU regulations, research papers), with query routing, self-correction and an evaluation dashboard that tracks quality, cost and latency per query.

## Goals

- Answer questions over a heterogeneous corpus with grounded, cited answers.
- Route each query to the best retrieval strategy (dense, sparse, graph, or a combination).
- Detect weak retrieval or unsupported answers and self-correct before responding.
- Make quality measurable: every change is evaluated against a fixed test set.

## Architecture outline

```mermaid
flowchart TB
    Q[User query] --> RT[Query router / planner]
    RT -->|semantic| DV[Dense retrieval]
    RT -->|keyword / IDs| SP[Sparse BM25]
    RT -->|entities / relations| GR[Graph retrieval<br/>Neo4j Cypher]
    DV --> F[Fusion + rerank]
    SP --> F
    GR --> F
    F --> GE[Grader: relevant enough?]
    GE -- no --> RW[Query rewrite] --> RT
    GE -- yes --> GEN[Answer generator<br/>with citations]
    GEN --> HC[Hallucination check]
    HC -- fail --> RW
    HC -- pass --> A[Answer]

    subgraph Ingestion
        C[(Corpus: PDFs, HTML)] --> P[Parse + chunk]
        P --> E[Embed -> vector store]
        P --> X[Entity/relation extraction -> Neo4j]
        P --> B[BM25 index]
    end

    subgraph Observability
        LF[Langfuse traces] --- RT
        LF --- GEN
        EV[Eval runner: RAGAS + LLM-judge] --> DASH[Dashboard]
    end
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Ingestion** | Parse PDFs/HTML (tables, headings), chunk with metadata, build vector, BM25 and graph indexes. |
| **Knowledge graph** | Entities (regulations, articles, organisations, concepts, papers) and relations (amends, cites, defines). |
| **Router** | Classifies query intent and picks retrievers; multi-hop questions go to graph + dense. |
| **Fusion + rerank** | Reciprocal rank fusion, then a cross-encoder reranker. |
| **Grader / self-correction** | Corrective-RAG loop: grade retrieved context, rewrite query, bounded retries. |
| **Generator** | Answers only from context, with inline citations. |
| **Hallucination check** | Verifies each claim is supported by a cited chunk. |
| **Eval + dashboard** | Golden Q/A set, RAGAS metrics, LLM-judge, cost & latency per query, trend over versions. |

## Planned structure

```
04-agentic-rag-evaluation/
├── ingest/             # parsers, chunkers, indexers, graph extraction
├── retrieval/          # dense, sparse, graph, fusion, rerank
├── agent/              # router, grader, rewrite loop, generator
├── eval/
│   ├── golden_set/     # curated questions + reference answers
│   └── run_eval.py
├── dashboard/          # Streamlit / Grafana dashboard
└── docker-compose.yml  # Neo4j, vector DB, Langfuse (when wired up)
```

## Tech stack

LangGraph or LlamaIndex · Qdrant / pgvector · BM25 · Neo4j · cross-encoder reranker · RAGAS · Langfuse · Streamlit · Docker Compose.

## Evaluation plan

Ablation table, each row measured on the same golden set (~100 questions, including multi-hop):

| Config | Faithfulness | Answer relevance | Context recall | p50 latency | Cost / query |
|--------|--------------|------------------|----------------|-------------|--------------|
| Dense only | | | | | |
| + BM25 hybrid | | | | | |
| + rerank | | | | | |
| + graph | | | | | |
| + self-correction | | | | | |

## Milestones

- [ ] Choose corpus and build golden question set
- [ ] Ingestion + dense baseline + first eval run
- [ ] Hybrid search + reranking
- [ ] Knowledge graph extraction + graph retrieval
- [ ] Router and self-correction loop
- [ ] Langfuse tracing + dashboard
- [ ] Ablation results, demo, write-up

## Key trade-offs to document

- Graph construction cost and noise vs. multi-hop gains.
- Self-correction loops: quality vs. latency and cost.
- LLM-judge bias and how it was calibrated against manual labels.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
