# 6. MCP-Based Agent Platform

> MCP · Orchestration · Observability — **Status: Planned**

Custom Model Context Protocol (MCP) servers for a few real tools, plus an orchestrator agent with scoped permissions, audit logs and cost limits — the production concerns that separate a demo agent from one you could actually deploy.

## Goals

- Build 3–4 MCP servers wrapping real tools (e.g. GitHub, a SQL database, a document store, a calendar).
- An orchestrator agent that plans multi-step tasks across those servers.
- Enforce least-privilege permissions per user, per tool and per action.
- Full audit trail and observability; hard budget limits per task and per user.

## Architecture outline

```mermaid
flowchart LR
    U[User / API client] --> GW[API gateway<br/>authN]
    GW --> OR[Orchestrator agent]
    OR --> PE[Policy engine<br/>authZ: user × tool × action]
    PE --> BG[Budget guard<br/>tokens, $, steps]
    BG --> MC[MCP client]
    MC --> S1[MCP server: GitHub]
    MC --> S2[MCP server: SQL DB<br/>read-only by default]
    MC --> S3[MCP server: Docs store]
    MC --> S4[MCP server: Calendar]
    PE -. needs approval .-> HA[Human approval queue]
    HA -.-> PE

    OR --> AL[(Audit log<br/>append-only)]
    PE --> AL
    MC --> AL
    OR --> OT[OpenTelemetry traces]
    OT --> DASH[Dashboard: cost, latency, errors]
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **MCP servers** | One per tool; typed tool schemas; each declares the actions it exposes and their risk level (read / write / destructive). |
| **Orchestrator agent** | Plans and executes multi-step tasks; can only see tools the policy allows for the current user. |
| **Policy engine** | Rules like `user:analyst may call sql.query (read-only)`; write/destructive actions can require human approval. |
| **Budget guard** | Caps tokens, money and tool-call count per task and per user per day; aborts gracefully. |
| **Audit log** | Append-only record of who asked, what the agent planned, every tool call, arguments, result hash and policy decision. |
| **Observability** | OpenTelemetry spans per step; dashboard for cost, latency, failure and denial rates. |
| **Human approval queue** | Pending high-risk actions shown for approve / reject. |

## Planned structure

```
06-mcp-agent-platform/
├── servers/
│   ├── github/
│   ├── sql/
│   ├── docs/
│   └── calendar/
├── orchestrator/       # agent loop, planner, MCP client
├── policy/             # policy definitions + engine
├── budget/             # cost tracking + limits
├── audit/              # audit log writer + viewer
├── observability/      # OTel config, dashboard
├── tests/              # policy + security tests
└── docker-compose.yml  # (when wired up)
```

## Tech stack

MCP Python / TypeScript SDK · an LLM API with tool use · FastAPI · Postgres (audit log, budgets) · OPA or a small custom policy engine · OpenTelemetry · Grafana / Langfuse · Docker Compose.

## Evaluation plan

- **Task success rate** on a suite of 30+ multi-step tasks.
- **Policy enforcement**: 100% of disallowed calls blocked in a dedicated adversarial test suite (including prompt-injected tool outputs).
- **Budget enforcement**: no task exceeds its limit; overhead of guards on latency.
- Cost and latency per task; tool-call efficiency (calls per successful task).

## Milestones

- [ ] First MCP server + orchestrator end to end
- [ ] Remaining MCP servers
- [ ] Policy engine + human approval flow
- [ ] Budget guard
- [ ] Audit log + viewer
- [ ] Tracing + dashboard
- [ ] Task suite + security tests, demo, write-up

## Key trade-offs to document

- Policy at the orchestrator vs. inside each MCP server (defense in depth).
- Approval friction vs. autonomy.
- Audit log detail vs. storing sensitive data (hash or redact results).
- Single orchestrator vs. sub-agents per domain.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
