# EU AI Act Compliance Agent

A LangGraph workflow that takes an AI system description (and optional documentation), classifies its risk tier under Regulation (EU) 2024/1689, finds compliance gaps, pauses for human review, and drafts Annex IV technical documentation. Every claim carries a clause-level citation (`Article 6(2)`, `Annex III, point 4`).

> **Not legal advice.** Output is generated automatically for informational purposes only. Every rendered report ends with this disclaimer.

## Architecture

```mermaid
flowchart LR
    IN([description + documentation]) --> C[classify]
    C --> G[analyse_gaps]
    G --> H{{human_review<br/>interrupt}}
    H -- approve / edit tier --> D[draft_annex_iv]
    H -- reject --> END1([end, no draft])
    D --> OUT([Markdown report])
    R[(Retriever<br/>Chroma over AI Act clauses)] -.-> C
    R -.-> G
    R -.-> D
    L[[LocalLlm<br/>llama-server, OpenAI-compatible]] -.-> C
    L -.-> G
    L -.-> D
```

- Tiers: `unacceptable` (Art. 5), `high` (Art. 6 + Annex III), `limited` (Art. 50), `minimal`. Highest matching tier wins.
- `data/clauses.json` holds the clauses parsed from the official English text (one Article paragraph or Annex point each); `scripts/ingest.py` rebuilds it.
- On `edit` with a different tier, gaps are re-analysed for the reviewer's tier; `reject` ends the run without a draft.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,demo]"
pytest                                   # offline, no server or key needed

llama-server -m <model.gguf> --port 8080 -c 16384  # OpenAI-compatible local server
python app.py                                      # Gradio demo
```

Config via env vars: `LLM_BASE_URL` (default `http://localhost:8080/v1`), `LLM_MODEL` (default `local`), `LLM_API_KEY` (default `sk-no-key`), `LLM_TIMEOUT` (seconds, default `600`). The client does not retry transport errors.

### Context size

Give llama-server enough context with `-c` (`--ctx-size`); I have not verified llama-server's built-in default, so set it explicitly. Measured worst-case prompts (12k-char description and documentation, 8+ clauses):

- Annex IV draft: about 8.9k input tokens, plus the 9-section output, so `-c 16384` is a sensible minimum.
- Gap analysis: about 5.6k tokens.
- Classification: about 1k tokens.

`--parallel N` divides the context between N slots (each gets `-c / N`), so raise `-c` accordingly. A request longer than the available context fails with an HTTP 400, which surfaces as an `openai.APIStatusError`.

## Demo

Not yet recorded. (No GIF or hosted Space exists yet.)

## Evaluation

`eval/cases.jsonl` has 38 realistic system descriptions (8 unacceptable, 15 high, 7 limited, 8 minimal), each with the Act clause it is drawn from (Art. 5, Annex III, Art. 50). The scorer reports accuracy, a confusion matrix and high-risk recall.

**Results: not yet run.** The eval needs a running llama-server, which was not available when this was written, so no numbers are reported. To produce them:

```bash
llama-server -m <model.gguf> --port 8080 -c 16384
python eval/run_eval.py   # exits with a clear error if the server is unreachable; cases whose output fails validation are listed and excluded from the score
```

Then paste accuracy, confusion matrix and `high_risk_recall` here, together with the model name and quantisation.

## Deploying the demo

Not yet deployed. To publish `app.py` as a Hugging Face Space, the Space needs an OpenAI-compatible endpoint reachable via `LLM_BASE_URL` (a llama-server cannot run on free CPU hardware at useful quality), then add the Space link here.

## Trade-offs

- **Local model vs hosted:** a local llama-server keeps data on the machine and needs no keys, but small local models are weaker at structured output and legal reasoning than hosted ones. Expect more `needs_review` flags and misclassifications; the eval set exists to measure this.
- **Citation guard:** each LLM node only sees retrieved clauses, and any citation not in that set is dropped. If nothing cited remains, the result is flagged `needs_review=True` instead of failing. This limits fabricated citations but does not prove the cited clause supports the claim.
- **Lenient-then-strict Annex IV schema:** the LLM is asked for a lenient `AnnexIVDraftIn` (no count/order validation), which the drafter normalises into the strict `AnnexIVDraft` with exactly 9 sections using Annex IV's own headings. This tolerates sloppy model output; missing or empty sections get a placeholder body rather than the draft being rejected.
- **JSON-schema output with one retry:** `LocalLlm.structured` requests schema-constrained JSON and retries once on validation failure, then raises `LlmOutputError`. Transport errors are not retried.
- **In-memory checkpointer:** the graph uses LangGraph's `MemorySaver`, so paused reviews are lost on restart and not shared across processes. Fine for a demo; a persistent checkpointer is needed for real use.
- **Clause granularity:** sub-points (a), (b) stay inside their parent paragraph, so citations are paragraph/point level, not sub-point level.
