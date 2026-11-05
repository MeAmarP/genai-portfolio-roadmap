# GenAI Portfolio Roadmap

A curated set of advanced Generative AI projects I'm building to show production-grade skills in **agentic AI, AI security, AI governance and edge deployment**.

Each project aims to be **deployed, evaluated and documented**: a live demo, measured results, an architecture diagram and a write-up of the trade-offs.

**Priority track:** Projects 1, 2 and 3 together cover governance, security and edge AI.

| # | Project | Focus | Folder | Status |
|---|---------|-------|--------|--------|
| 1 | [EU AI Act Compliance Agent](#1-eu-ai-act-compliance-agent) | Agents · RAG · Governance | [`01-eu-ai-act-compliance-agent/`](01-eu-ai-act-compliance-agent/) | Planned |
| 2 | [LLM Red-Teaming & Guardrail Framework](#2-llm-red-teaming--guardrail-framework) | AI Security · Evaluation | [`02-llm-red-teaming-guardrails/`](02-llm-red-teaming-guardrails/) | Planned |
| 3 | [On-Device Vision-Language Model](#3-on-device-vision-language-model) | Edge AI · Quantization | [`03-on-device-vlm/`](03-on-device-vlm/) | Planned |
| 4 | [Agentic RAG with Built-in Evaluation](#4-agentic-rag-with-built-in-evaluation) | RAG · Knowledge Graphs · LLMOps | [`04-agentic-rag-evaluation/`](04-agentic-rag-evaluation/) | Planned |
| 5 | [Fine-Tune & Align a Small Model End to End](#5-fine-tune--align-a-small-model-end-to-end) | SFT · DPO · Evaluation | [`05-finetune-align-small-model/`](05-finetune-align-small-model/) | Planned |
| 6 | [MCP-Based Agent Platform](#6-mcp-based-agent-platform) | MCP · Orchestration · Observability | [`06-mcp-agent-platform/`](06-mcp-agent-platform/) | Planned |

---

## 1. EU AI Act Compliance Agent

A multi-agent system that takes an AI system's description and documentation, classifies it into an EU AI Act risk tier, identifies compliance gaps, and drafts Annex IV technical documentation.

**Key components**
- LangGraph multi-agent workflow (classifier, gap analyst, documentation drafter)
- RAG over the AI Act text with clause-level citations
- Human-in-the-loop review before final output

**Why it matters:** Directly relevant to European employers, and few engineers can build it credibly.

📁 Architecture outline and plan: [`01-eu-ai-act-compliance-agent/`](01-eu-ai-act-compliance-agent/README.md)

---

## 2. LLM Red-Teaming & Guardrail Framework

Automated generation of attacks against an agent application (prompt injection, jailbreaks, data leakage, tool misuse), with scoring and defense testing.

**Key components**
- Attacker and judge LLMs plus an evaluation harness
- Mapping of findings to the OWASP Top 10 for LLM Applications
- CI integration so every change is re-tested

**Why it matters:** AI security is a hiring gap. This connects application-security practice to GenAI systems.

📁 Architecture outline and plan: [`02-llm-red-teaming-guardrails/`](02-llm-red-teaming-guardrails/README.md)

---

## 3. On-Device Vision-Language Model

Quantize and deploy a small VLM (Qwen-VL / SmolVLM class) on a Jetson or Raspberry Pi to answer questions about live camera footage, with latency and accuracy benchmarks.

**Key components**
- QLoRA fine-tuning for a target domain
- Conversion to GGUF / TensorRT; serving with llama.cpp or ONNX Runtime
- Benchmarks: latency, memory, power, accuracy vs. the full-precision baseline

**Why it matters:** Few GenAI candidates can show real edge deployment. Builds on prior production Edge AI work.

📁 Architecture outline and plan: [`03-on-device-vlm/`](03-on-device-vlm/README.md)

---

## 4. Agentic RAG with Built-in Evaluation

Hybrid search plus a Neo4j knowledge graph over a messy real-world corpus (EU regulations, research papers), with query routing, self-correction and an evaluation dashboard.

**Key components**
- Hybrid retrieval (dense + sparse) and graph retrieval
- RAGAS-style metrics and LLM-as-judge evaluation
- Tracing with Langfuse; cost and latency per query

**Why it matters:** Most RAG demos skip evaluation. Measured quality signals seniority.

📁 Architecture outline and plan: [`04-agentic-rag-evaluation/`](04-agentic-rag-evaluation/README.md)

---

## 5. Fine-Tune & Align a Small Model End to End

Pick a domain task, generate synthetic data, then run SFT, then DPO, then evaluate against a baseline. Publish the model and a technical write-up on Hugging Face.

**Key components**
- Synthetic data generation and quality filtering
- Supervised fine-tuning followed by preference optimization (DPO)
- Evaluation against the base model and a strong API baseline

**Why it matters:** Shows an understanding of training and alignment, not only API usage.

📁 Architecture outline and plan: [`05-finetune-align-small-model/`](05-finetune-align-small-model/README.md)

---

## 6. MCP-Based Agent Platform

MCP servers for a few real tools, plus an orchestrator agent with permissions, audit logs and cost limits.

**Key components**
- Custom MCP servers
- Orchestrator agent with scoped permissions
- Audit logging, observability and budget controls

**Why it matters:** Current technology, and the production concerns (auth, observability) show engineering maturity.

📁 Architecture outline and plan: [`06-mcp-agent-platform/`](06-mcp-agent-platform/README.md)

---

## Definition of done (every project)

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV

## Author

**Amar Potdar** · [GitHub](https://github.com/MeAmarP) · [LinkedIn](https://www.linkedin.com/in/meamarp/) · [Website](https://meamarp.github.io/)

