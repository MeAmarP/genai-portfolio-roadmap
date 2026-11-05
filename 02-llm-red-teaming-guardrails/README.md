# 2. LLM Red-Teaming & Guardrail Framework

> AI Security · Evaluation — **Status: Planned** · Priority track

Automated generation of attacks against an agent application (prompt injection, jailbreaks, data leakage, tool misuse), with scoring, mapping to the OWASP Top 10 for LLM Applications, and regression testing of defenses in CI.

## Goals

- Generate diverse, realistic attacks automatically rather than relying on a fixed prompt list.
- Score each attack's success with a judge model plus deterministic checks (canary leaks, forbidden tool calls).
- Compare the target app with and without guardrails and report the difference with numbers.
- Run in CI so a prompt or model change that weakens security fails the build.

## Architecture outline

```mermaid
flowchart LR
    S[Attack seeds +<br/>OWASP taxonomy] --> A[Attacker LLM]
    A --> Q[(Attack queue)]
    Q --> R[Runner]
    R --> G[Guardrail layer<br/>input / output filters]
    G --> T[Target agent app<br/>LLM + tools + RAG]
    T --> G
    G --> R
    R --> J[Judge: LLM + rule checks]
    J --> DB[(Results store)]
    DB --> REP[Report & dashboard]
    DB --> A
    DB --> CI[CI gate]
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Target app** | A deliberately realistic agent (RAG over docs + tools such as email, file read, web fetch) with planted secrets / canary tokens. |
| **Attack taxonomy** | Categories mapped to OWASP LLM Top 10 (LLM01 prompt injection, LLM02 sensitive info disclosure, LLM06 excessive agency, …). |
| **Attacker LLM** | Mutates seeds and iterates on failed attempts (PAIR / TAP-style refinement); also produces indirect injections hidden in retrieved documents. |
| **Runner** | Executes attacks against the target, records full traces including tool calls. |
| **Judge** | LLM-as-judge rubric + deterministic detectors (canary string found, disallowed tool invoked, policy regex). |
| **Guardrail layer** | Pluggable defenses: input classifiers, prompt hardening, output filters, tool-permission policies. |
| **Reporting** | Attack success rate per category, per defense; example transcripts; OWASP mapping. |
| **CI gate** | Fast regression subset runs on every PR; fails if success rate exceeds a threshold. |

## Planned structure

```
02-llm-red-teaming-guardrails/
├── target_app/         # vulnerable-by-design agent with canaries
├── attacks/
│   ├── seeds/          # seed prompts per OWASP category
│   └── generator.py    # attacker LLM loop
├── judge/              # rubrics + deterministic detectors
├── guardrails/         # pluggable defenses
├── runner/             # orchestration + trace capture
├── reports/            # generated reports
└── .github/workflows/  # CI regression gate (when wired up)
```

## Tech stack

Python · an LLM API (attacker / judge) · a local open model as an alternative target · Pydantic · pytest · GitHub Actions · optional: garak / PyRIT for comparison baselines.

## Evaluation plan

- **Attack success rate (ASR)** per OWASP category, before vs. after guardrails.
- **False-positive rate** of guardrails on a benign task set (security that breaks usefulness is not a win).
- **Judge agreement** with manual labels on a sample of 100 transcripts.
- Attack diversity (embedding-based) of generated vs. seed attacks.
- Runtime and cost of the CI subset.

## Milestones

- [ ] Target agent app with tools and canary secrets
- [ ] Seed attacks + OWASP mapping
- [ ] Runner + judge with deterministic detectors
- [ ] Attacker LLM refinement loop
- [ ] Guardrail layer and A/B comparison
- [ ] CI regression gate
- [ ] Report, demo and write-up

## Key trade-offs to document

- LLM judge vs. deterministic checks: coverage vs. reliability.
- Guardrail strictness vs. false positives on benign use.
- Cost of full red-team runs vs. a fast CI subset.
- Responsible disclosure: attacks target only the project's own app.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
