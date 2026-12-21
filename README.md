# GenAI Portfolio Roadmap

A curated set of advanced Generative AI projects I'm building to show production-grade skills in **agentic AI, AI security, AI governance and edge deployment**.

Each project aims to be **deployed, evaluated and documented**: a live demo, measured results, an architecture diagram and a write-up of the trade-offs.

**Priority track:** Projects 1, 2 and 3 together cover governance, security and edge AI.

| # | Project | Focus | Status |
|---|---------|-------|--------|
| 1 | [EU AI Act Compliance Agent](#1-eu-ai-act-compliance-agent) · [code](eu-ai-act-agent/) | Agents · RAG · Governance | In progress |
| 2 | [LLM Red-Teaming & Guardrail Framework](#2-llm-red-teaming--guardrail-framework) · [code](redteam-framework/) | AI Security · Evaluation | In progress |
| 3 | [On-Device Vision-Language Model](#3-on-device-vision-language-model) · [code](edge-vlm-monitor/) | Edge AI · Quantization | In progress |
| 4 | [Agentic RAG with Built-in Evaluation](#4-agentic-rag-with-built-in-evaluation) | RAG · Knowledge Graphs · LLMOps | Planned |
| 5 | [Fine-Tune & Align a Small Model End to End](#5-fine-tune--align-a-small-model-end-to-end) | SFT · DPO · Evaluation | Planned |
| 6 | [MCP-Based Agent Platform](#6-mcp-based-agent-platform) | MCP · Orchestration · Observability | Planned |

---

## 1. EU AI Act Compliance Agent

A multi-agent system that takes an AI system's description and documentation, classifies it into an EU AI Act risk tier, identifies compliance gaps, and drafts Annex IV technical documentation.

**Key components**
- LangGraph multi-agent workflow (classifier, gap analyst, documentation drafter)
- RAG over the AI Act text with clause-level citations
- Human-in-the-loop review before final output

**Why it matters:** Directly relevant to European employers, and few engineers can build it credibly.

---

## 2. LLM Red-Teaming & Guardrail Framework

Automated generation of attacks against an agent application (prompt injection, jailbreaks, data leakage, tool misuse), with scoring and defense testing.

**Key components**
- Attacker and judge LLMs plus an evaluation harness
- Mapping of findings to the OWASP Top 10 for LLM Applications
- CI integration so every change is re-tested

**Why it matters:** AI security is a hiring gap. This connects application-security practice to GenAI systems.

---

## 3. On-Device Vision-Language Model

An abandoned-object monitor in which a small 4-bit VLM (SmolVLM class) on a Raspberry Pi 5 verifies candidates found by a classical watcher, and escalates low-confidence cases to a larger VLM on a laptop GPU. If the GPU is unreachable, the Pi still raises the alert, marked `unverified`.

**Key components**
- Background-subtraction watcher plus a small person detector; the VLM verifies and describes candidates rather than acting as the clock
- LoRA fine-tuning of the small model on public datasets, split by scene, with the fine-tuned model kept private
- GGUF conversion and 4-bit serving with llama.cpp on the Pi; cascade on token log-probability confidence
- Benchmarks: accuracy with counts and confidence intervals, latency, memory, power, quantization and model-size ablations; static replay page

**Why it matters:** Few GenAI candidates can show real edge deployment. Builds on prior production Edge AI work.

---

## 4. Agentic RAG with Built-in Evaluation

Hybrid search plus a Neo4j knowledge graph over a messy real-world corpus (EU regulations, research papers), with query routing, self-correction and an evaluation dashboard.

**Key components**
- Hybrid retrieval (dense + sparse) and graph retrieval
- RAGAS-style metrics and LLM-as-judge evaluation
- Tracing with Langfuse; cost and latency per query

**Why it matters:** Most RAG demos skip evaluation. Measured quality signals seniority.

---

## 5. Fine-Tune & Align a Small Model End to End

Pick a domain task, generate synthetic data, then run SFT, then DPO, then evaluate against a baseline. Publish the model and a technical write-up on Hugging Face.

**Key components**
- Synthetic data generation and quality filtering
- Supervised fine-tuning followed by preference optimization (DPO)
- Evaluation against the base model and a strong API baseline

**Why it matters:** Shows an understanding of training and alignment, not only API usage.

---

## 6. MCP-Based Agent Platform

MCP servers for a few real tools, plus an orchestrator agent with permissions, audit logs and cost limits.

**Key components**
- Custom MCP servers
- Orchestrator agent with scoped permissions
- Audit logging, observability and budget controls

**Why it matters:** Current technology, and the production concerns (auth, observability) show engineering maturity.

---

## Definition of done (every project)

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV

## Author

**Amar Potdar** · [GitHub](https://github.com/MeAmarP) · [LinkedIn](https://www.linkedin.com/in/meamarp/) · [Website](https://meamarp.github.io/)

