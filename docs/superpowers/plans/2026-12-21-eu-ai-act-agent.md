# EU AI Act Compliance Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a LangGraph multi-agent workflow that takes an AI system description, classifies its EU AI Act risk tier, finds compliance gaps, and drafts Annex IV technical documentation, all with clause-level citations and a human review gate.

**Architecture:** A `StateGraph` with nodes `classify -> analyse_gaps -> human_review -> draft_annex_iv`. Each LLM node retrieves AI Act clauses from a local Chroma index, asks the LLM for structured output, and drops any citation not in the retrieved set. All LLM access goes through one `Llm` protocol, so tests run offline with a fake.

**Tech Stack:** Python 3.11, pydantic v2, langgraph, the official `openai` SDK pointed at a local `llama-server` (llama.cpp, OpenAI-compatible API), chromadb, pytest, gradio (demo only).

**Spec:** `README.md` section "1. EU AI Act Compliance Agent" (no separate spec exists; decisions below fill its gaps and should be confirmed by the reviewer).

## Global Constraints

- Project lives in `eu-ai-act-agent/` (the repo root is a multi-project roadmap). Package name `euaiact`, source in `eu-ai-act-agent/src/euaiact/`, tests in `eu-ai-act-agent/tests/`.
- Source regulation: Regulation (EU) 2024/1689, English text. Index unit is one clause: an Article paragraph or an Annex point. Citation format is `"Article 6(2)"` or `"Annex III, point 4"`.
- Risk tiers, exactly: `unacceptable` (Art. 5), `high` (Art. 6 + Annex III), `limited` (Art. 50), `minimal`.
- Annex IV has exactly 9 sections; the drafter emits all 9, in order, with Annex IV's own headings.
- Every citation in any output must exist in the retrieved clause set for that call. Uncited claims are dropped, never invented.
- Tests make no network calls and need no API key. Only `scripts/ingest.py` and the real `LocalLlm` touch the network.
- LLM backend is a local `llama-server` exposing the OpenAI-compatible `/v1/chat/completions`. Config via env vars: `LLM_BASE_URL` (default `http://localhost:8080/v1`), `LLM_MODEL` (default `local`), `LLM_API_KEY` (default `sk-no-key`). No hosted-provider SDKs or keys anywhere in the code.
- Local models are weaker at structured output: `LocalLlm.structured` must request JSON-schema-constrained output and retry once on pydantic validation failure, then raise `LlmOutputError`.
- Not legal advice: every rendered output ends with the disclaimer constant `DISCLAIMER` in `euaiact/schemas.py`.

## Review Focus

- Empty or whitespace-only system description: raise `ValueError` with a clear message before any LLM call.
- LLM returns a citation not in the retrieved set: it is removed; if nothing cited remains, result is flagged `needs_review=True`, not crashed.
- System matches several tiers (e.g. prohibited practice and Annex III): highest tier wins (`unacceptable` > `high` > `limited` > `minimal`).
- Reviewer rejects or edits the tier at the human gate: drafting uses the reviewer's tier, and a reject ends the run without a draft.
- Retrieval returns zero clauses: classifier returns `minimal` with `needs_review=True` rather than guessing.

---

### Task 1: Project scaffold and schemas

**Files:**
- Create: `eu-ai-act-agent/pyproject.toml`, `eu-ai-act-agent/src/euaiact/__init__.py`, `eu-ai-act-agent/src/euaiact/schemas.py`
- Test: `eu-ai-act-agent/tests/test_schemas.py`

**Interfaces:**
- Produces (all in `euaiact/schemas.py`, pydantic `BaseModel` unless noted):
  - `class RiskTier(str, Enum)`: `UNACCEPTABLE="unacceptable"`, `HIGH="high"`, `LIMITED="limited"`, `MINIMAL="minimal"`; method `rank() -> int` (unacceptable=3 … minimal=0)
  - `Clause(ref: str, text: str)`
  - `Classification(tier: RiskTier, rationale: str, citations: list[str], needs_review: bool = False)`
  - `Gap(requirement: str, finding: str, severity: Literal["low","medium","high"], citations: list[str])`
  - `GapReport(gaps: list[Gap], needs_review: bool = False)`
  - `AnnexSection(number: int, heading: str, body: str, citations: list[str])`
  - `AnnexIVDraft(sections: list[AnnexSection])` (validator: exactly 9, numbered 1..9)
  - `ReviewDecision(action: Literal["approve","edit","reject"], tier: RiskTier | None = None, note: str = "")`
  - `DISCLAIMER: str`, `ANNEX_IV_HEADINGS: list[str]` (the 9 headings)

- [ ] **Step 1: Write failing tests** in `test_schemas.py`: `test_rank_orders_tiers` (`RiskTier.UNACCEPTABLE.rank() > HIGH.rank() > LIMITED.rank() > MINIMAL.rank()`); `test_annex_iv_requires_nine_sections` (8 sections raises `ValidationError`; 9 numbered 1..9 passes); `test_annex_iv_headings_has_nine`.
- [ ] **Step 2: Run** `cd eu-ai-act-agent && pip install -e ".[dev]" && pytest tests/test_schemas.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the models above and `pyproject.toml` (src layout, deps from Tech Stack, `dev` extra with pytest, pytest `testpaths=["tests"]`). Take the 9 Annex IV headings from the regulation text.
- [ ] **Step 4: Run** the same command. Expected: 3 PASS.
- [ ] **Step 5: Commit** `git add eu-ai-act-agent && git commit -m "scaffold euaiact package and schemas"`

---

### Task 2: AI Act corpus ingestion and retriever

**Files:**
- Create: `eu-ai-act-agent/src/euaiact/corpus.py`, `eu-ai-act-agent/src/euaiact/retriever.py`, `eu-ai-act-agent/scripts/ingest.py`, `eu-ai-act-agent/tests/fixtures/mini_act.txt`
- Test: `eu-ai-act-agent/tests/test_corpus.py`, `eu-ai-act-agent/tests/test_retriever.py`

**Interfaces:**
- Consumes: `Clause` from Task 1.
- Produces:
  - `parse_clauses(text: str) -> list[Clause]` in `corpus.py`: splits regulation plain text into one `Clause` per Article paragraph (`ref="Article 6(2)"`) or Annex point (`ref="Annex III, point 4"`); an Article with no numbered paragraphs is one clause (`ref="Article 3"`).
  - `class Retriever` in `retriever.py`: `__init__(self, clauses: list[Clause], persist_dir: str | None = None)` builds a Chroma collection (default embedding function); `search(self, query: str, k: int = 8) -> list[Clause]`.
  - `scripts/ingest.py`: downloads the EUR-Lex text to `data/raw/ai_act.txt` (gitignored), writes `data/clauses.json`.

- [ ] **Step 1: Write failing tests.** Fixture `mini_act.txt` holds ~5 hand-written clauses in the regulation's layout (Article 5 with paragraph 1, Article 6 with paragraphs 1–2, Annex III point 4, Article 3 unnumbered). `test_parse_clauses_refs` asserts the exact refs `["Article 5(1)","Article 6(1)","Article 6(2)","Annex III, point 4","Article 3"]` in order. `test_parse_clauses_text_not_empty`. `test_search_returns_relevant_clause`: query `"employment recruitment CV screening"` returns `"Annex III, point 4"` in the top 2. `test_search_k_limits_results`.
- [ ] **Step 2: Run** `pytest tests/test_corpus.py tests/test_retriever.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `parse_clauses` with regex on `Article N` / `ANNEX X` headings and `(n)`/`n.` paragraph markers; implement `Retriever` over an in-memory Chroma client unless `persist_dir` is given; write `ingest.py` (fetch with `urllib`, then `parse_clauses`, dump JSON). Add `data/raw/` to `.gitignore`.
- [ ] **Step 4: Run** the same command. Expected: 4 PASS (the semantic-search test may need the default embedding model cached once; run with network the first time).
- [ ] **Step 5: Run** `python scripts/ingest.py` once and check `data/clauses.json` contains refs `"Article 5(1)"` and `"Annex III, point 4"`. Commit `git commit -m "add AI Act clause parser and retriever"`.

---

### Task 3: LLM protocol, citation guard, and classifier node

**Files:**
- Test: `eu-ai-act-agent/tests/test_llm.py`
- Create: `eu-ai-act-agent/src/euaiact/llm.py`, `eu-ai-act-agent/src/euaiact/citations.py`, `eu-ai-act-agent/src/euaiact/nodes/classify.py`, `eu-ai-act-agent/tests/fakes.py`
- Test: `eu-ai-act-agent/tests/test_classify.py`

**Interfaces:**
- Consumes: `Retriever.search`, `Classification`, `RiskTier`.
- Produces:
  - `llm.py`: `class Llm(Protocol)` with `def structured(self, system: str, user: str, schema: type[T]) -> T`; `class LlmOutputError(Exception)`; `class LocalLlm(base_url: str | None = None, model: str | None = None, api_key: str | None = None, client: OpenAI | None = None)` implementing it via `client.chat.completions.create(..., temperature=0, response_format={"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}})`, then `schema.model_validate_json`; unset args read the `LLM_*` env vars.
  - `citations.py`: `filter_citations(cited: list[str], allowed: list[Clause]) -> list[str]` keeps only refs present in `allowed`, order preserved.
  - `tests/fakes.py`: `class FakeLlm` taking a dict `{schema_class: instance_or_callable}`, recording calls in `.calls`; `class FakeRetriever` returning a fixed `list[Clause]`.
  - `nodes/classify.py`: `classify(description: str, llm: Llm, retriever: Retriever) -> Classification`.

- [ ] **Step 1: Write failing tests** in `test_classify.py`:
  - `test_empty_description_raises`: `classify("   ", ...)` raises `ValueError` and `FakeLlm.calls == []`.
  - `test_hallucinated_citation_dropped`: LLM cites `["Annex III, point 4","Article 99(9)"]`, retriever has only the former; result citations `== ["Annex III, point 4"]`.
  - `test_no_valid_citations_flags_review`: LLM cites only unknown refs; result `needs_review is True`.
  - `test_no_clauses_returns_minimal_flagged`: `FakeRetriever([])`; result tier `MINIMAL`, `needs_review True`, LLM not called.
  - `test_uncited_high_claim_flagged`: tier `HIGH` with zero surviving citations sets `needs_review True`.
  - In `tests/test_llm.py` (inject a stub `client`): `test_local_llm_parses_valid_json`; `test_local_llm_retries_once_on_invalid_json` (first reply invalid, second valid → returns model, 2 calls); `test_local_llm_raises_after_second_failure` (`LlmOutputError`, 2 calls); `test_local_llm_reads_env_defaults` (monkeypatch `LLM_BASE_URL`, assert client base_url).
- [ ] **Step 2: Run** `pytest tests/test_classify.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `Llm`, `LocalLlm`, `LlmOutputError`, `filter_citations`, `classify`. `classify` retrieves with `retriever.search(description, k=8)`, builds a system prompt listing each clause as `[ref] text` and instructing the tier definitions from Global Constraints plus "cite only refs in brackets", then post-filters citations. Truncate `description` to 12,000 characters before prompting.
- [ ] **Step 4: Run** the same command. Expected: 5 PASS.
- [ ] **Step 5: Commit** `git commit -m "add classifier node with citation guard"`

---

### Task 4: Gap analyst node

**Files:**
- Create: `eu-ai-act-agent/src/euaiact/nodes/gaps.py`
- Test: `eu-ai-act-agent/tests/test_gaps.py`

**Interfaces:**
- Consumes: `Llm`, `Retriever`, `filter_citations`, `Classification`, `GapReport`.
- Produces: `analyse_gaps(description: str, documentation: str, classification: Classification, llm: Llm, retriever: Retriever) -> GapReport`.

- [ ] **Step 1: Write failing tests** in `test_gaps.py`: `test_minimal_tier_skips_llm` (tier `MINIMAL` returns `GapReport(gaps=[])` with no LLM call); `test_unacceptable_tier_returns_single_high_gap` (tier `UNACCEPTABLE` yields one gap with severity `"high"` whose requirement mentions "prohibited", no LLM call); `test_gap_citations_filtered` (a gap citing an unretrieved ref has it removed); `test_gap_with_no_citations_dropped` (such a gap is removed from the report and `needs_review` set True); `test_empty_documentation_still_runs` (empty documentation string is allowed and passed to the LLM as "(none provided)").
- [ ] **Step 2: Run** `pytest tests/test_gaps.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `analyse_gaps`: for `HIGH` retrieve Articles 8–15 and 17 requirements via `retriever.search("high-risk requirements: <description>", k=12)`; for `LIMITED` retrieve Art. 50 clauses. Prompt the LLM to compare documentation against each retrieved requirement.
- [ ] **Step 4: Run** the same command. Expected: 5 PASS.
- [ ] **Step 5: Commit** `git commit -m "add gap analyst node"`

---

### Task 5: Annex IV drafter node

**Files:**
- Create: `eu-ai-act-agent/src/euaiact/nodes/draft.py`, `eu-ai-act-agent/src/euaiact/render.py`
- Test: `eu-ai-act-agent/tests/test_draft.py`

**Interfaces:**
- Consumes: `Llm`, `Retriever`, `AnnexIVDraft`, `ANNEX_IV_HEADINGS`, `DISCLAIMER`.
- Produces:
  - `draft_annex_iv(description: str, documentation: str, gaps: GapReport, llm: Llm, retriever: Retriever) -> AnnexIVDraft`
  - `render_markdown(classification: Classification, gaps: GapReport, draft: AnnexIVDraft | None) -> str` in `render.py`.

- [ ] **Step 1: Write failing tests** in `test_draft.py`: `test_draft_has_nine_sections_in_order` (headings equal `ANNEX_IV_HEADINGS` even if the LLM returns different heading text: headings are overwritten from the constant); `test_missing_section_filled_with_placeholder` (LLM returns 7 sections: the other two get body `"Not provided: insufficient documentation."` and no citations); `test_render_ends_with_disclaimer`; `test_render_without_draft_for_rejected_run` (draft `None` renders classification and gaps only).
- [ ] **Step 2: Run** `pytest tests/test_draft.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both functions. The drafter must never fabricate facts: the prompt instructs "write only from the description and documentation; mark anything absent as 'Not provided'", and citations pass through `filter_citations` against `retriever.search("Annex IV technical documentation", k=8)`.
- [ ] **Step 4: Run** the same command. Expected: 4 PASS.
- [ ] **Step 5: Commit** `git commit -m "add Annex IV drafter and markdown renderer"`

---

### Task 6: LangGraph workflow with human review gate

**Files:**
- Create: `eu-ai-act-agent/src/euaiact/graph.py`
- Test: `eu-ai-act-agent/tests/test_graph.py`

**Interfaces:**
- Consumes: all node functions, `ReviewDecision`, `MemorySaver` from `langgraph.checkpoint.memory`.
- Produces:
  - `class AgentState(TypedDict, total=False)`: `description: str`, `documentation: str`, `classification: Classification`, `gaps: GapReport`, `decision: ReviewDecision`, `draft: AnnexIVDraft | None`
  - `build_graph(llm: Llm, retriever: Retriever)` returns a compiled graph with a `MemorySaver` checkpointer; graph run with config `{"configurable": {"thread_id": str}}`.
  - Run pauses at `human_review` via `langgraph.types.interrupt({"classification":…, "gaps":…})`; resume with `Command(resume=ReviewDecision(...))`.

- [ ] **Step 1: Write failing tests** in `test_graph.py` using `FakeLlm`/`FakeRetriever`: `test_pauses_at_human_review` (first `invoke` returns with `"__interrupt__"` in the result and no `draft`); `test_approve_produces_draft` (resume with `approve` yields a 9-section draft); `test_edit_overrides_tier` (LLM classified `HIGH`, reviewer edits to `LIMITED`: final `state["classification"].tier == LIMITED` and drafting ran with that tier); `test_reject_ends_without_draft` (`state["draft"] is None`, and the drafter's FakeLlm call count is 0); `test_edit_without_tier_treated_as_approve`.
- [ ] **Step 2: Run** `pytest tests/test_graph.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `build_graph`: edges `START -> classify -> analyse_gaps -> human_review`; conditional edge after `human_review` to `draft_annex_iv` (approve/edit) or `END` (reject). `human_review` applies an `edit` by replacing `classification.tier`, and re-running `analyse_gaps` when the tier changed.
- [ ] **Step 4: Run** `pytest -v` (whole suite). Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "wire LangGraph workflow with human review interrupt"`

---

### Task 7: Evaluation set, demo UI, and definition-of-done docs

**Files:**
- Create: `eu-ai-act-agent/eval/cases.jsonl`, `eu-ai-act-agent/eval/run_eval.py`, `eu-ai-act-agent/app.py`, `eu-ai-act-agent/README.md`
- Test: `eu-ai-act-agent/tests/test_eval_scoring.py`
- Modify: `README.md` (root; set project 1 status to "In progress", link the folder)

**Interfaces:**
- Consumes: `build_graph`, `LocalLlm`, `Retriever`, `RiskTier`.
- Produces: `score(predictions: list[RiskTier], labels: list[RiskTier]) -> dict` in `eval/run_eval.py` returning `{"accuracy": float, "confusion": dict[str, dict[str, int]], "high_risk_recall": float}`.

- [ ] **Step 1: Write failing tests** in `test_eval_scoring.py`: `test_score_accuracy` (3 of 4 correct → 0.75), `test_score_high_risk_recall` (2 true `HIGH`, 1 found → 0.5), `test_score_no_high_labels_recall_is_none`.
- [ ] **Step 2: Run** `pytest tests/test_eval_scoring.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `score`, plus `run_eval.py` main that runs the graph with auto-approve over `cases.jsonl` (fields `id`, `description`, `label`; at least 30 cases, at least 6 per tier, drawn from the Act's own examples in Annex III and Art. 5, each noted with its source clause) and prints the metrics. Implement `app.py` as a Gradio app: description and documentation inputs, run to the interrupt, show tier and gaps, approve/edit/reject buttons, then render `render_markdown`.
- [ ] **Step 4: Run** `pytest -v` (all PASS), then `python eval/run_eval.py` against a running `llama-server` (e.g. `llama-server -m <model.gguf> --port 8080`). Expected: prints accuracy and `high_risk_recall`; paste the numbers into `eu-ai-act-agent/README.md`.
- [ ] **Step 5: Write** `eu-ai-act-agent/README.md` covering the definition of done from the root README: architecture diagram, demo GIF placeholder, eval numbers, trade-offs. Deploy `app.py` as a Hugging Face Space and link it. Commit `git commit -m "add eval set, demo app and docs"`.

---

## Self-Review

- **Spec coverage:** LangGraph multi-agent (Tasks 3–6), RAG with clause-level citations (Tasks 2, 3), human-in-the-loop (Task 6), risk tier classification, gap identification, Annex IV drafting (Tasks 3–5), definition of done: demo, eval numbers, README (Task 7). The blog post is not in a task, because it isn't code.
- **Type consistency:** `Llm.structured`, `Retriever.search`, `filter_citations`, and `ReviewDecision` use the same names and signatures throughout.
- **Open decisions to confirm:** (1) Chroma default embeddings versus a hosted embedding model, (2) Gradio versus a Streamlit demo, (3) scope excludes GPAI-model obligations (Arts. 51–55), per YAGNI.
