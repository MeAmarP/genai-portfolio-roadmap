# Edge VLM Abandoned-Object Monitor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an abandoned-object monitor in which a classical watcher on a Raspberry Pi 5 finds candidates, a small 4-bit VLM on the Pi verifies them, and low-confidence cases escalate to a larger VLM on the laptop GPU. Fine-tune the small model on public datasets, evaluate everything with honest, host-tagged numbers, and publish a static replay page.

**Architecture:** A frame loop runs a dual-background static-region detector plus a person detector and emits `Candidate`s on video time. A background `VerifierWorker` drains a bounded queue. It crops (and tiles) the candidates, asks the edge VLM through an OpenAI-compatible `llama-server`, derives confidence from token log-probabilities, and escalates below a cutoff to the GPU tier. Every decision is a JSONL `Event`. The offline tools (dataset normalisation, candidate labelling, teacher descriptions, per-fold LoRA fine-tuning, metrics, benchmarks, report, replay builder) all read and write the same schemas.

**Tech Stack:** Python 3.11, numpy, opencv-python-headless, onnxruntime, pillow, pydantic v2, `openai` SDK, psutil, pyyaml, matplotlib, pytest. Optional `train` extra: torch, transformers, peft, accelerate, datasets. External: llama.cpp (`llama-server`, `convert_hf_to_gguf.py`, `llama-quantize`), ffmpeg. Replay page: plain static HTML/JS (Hugging Face Space, `sdk: static`).

**Spec:** `docs/superpowers/specs/2026-12-21-edge-vlm-abandoned-object-design.md`

## Global Constraints

- Project in `edge-vlm-monitor/`, package `edgewatch` (src layout), tests in `edge-vlm-monitor/tests/`. venv `edge-vlm-monitor/.venv` via `uv venv --python 3.11`; install `uv pip install -e ".[dev]"` (add `,train` on the laptop). Run tests with `.venv/bin/pytest` from `edge-vlm-monitor/`.
- `.gitignore`: `.venv/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `data/raw/`, `data/work/`, `models/`, `runs/`, `replay/site/media/`. Dataset footage, crops, weights and GGUFs are never committed. **The fine-tuned model stays private**: there is no upload step anywhere.
- LLM access only through the `openai` SDK against `llama-server`. Per-tier env vars: `EDGE_LLM_BASE_URL` (default `http://localhost:8080/v1`), `EDGE_LLM_MODEL` (default `edge`), `GPU_LLM_BASE_URL` (default `http://laptop.local:8081/v1`), `GPU_LLM_MODEL` (default `gpu`), and `LLM_API_KEY` (default `sk-no-key`, shared). No hosted-provider SDKs. Tests make no network calls and use fakes.
- Defaults in `config.Settings`: `unattended_s=30.0`, `static_s=5.0`, `owner_radius_scale=3.0`, `crop_margin=1.5`, `tile_px=512`, `max_tile=4`, `cutoff=0.8`, `escalation_timeout_s=20.0`, `queue_max=32`, `event_window_s=60.0`, `match_iou=0.3`, `n_folds=4`, `seed=0`.
- All candidate and event times are **video time** in seconds (from the frame timestamp), never wall-clock, except for the live-camera source, which uses a monotonic clock.
- `decided_by` values, exactly: `edge`, `escalated`, `unverified`, `overflow`.
- Every benchmark/latency result carries `host` = `{"machine": platform.machine(), "node": platform.node(), "cpu": <model string>}`. The report puts a number in a Pi column only if `machine == "aarch64"`.
- The README and report state numbers only from real runs. Anything not run says "not yet run". Power without a meter reading says "not measured". Every accuracy figure shows its count `n` and a 95% CI.
- Folds are grouped by `scene_id`. No scene appears in both the train and held-out sides of a fold. Fine-tuned predictions on a clip always come from the model whose fold held that clip's scene out.
- Replay page footage only from datasets with `redistribution: allowed` in `data/LICENSES.yaml`. Everything else appears as numbers only.

## Review Focus

- **Escalation tier down or slow:** a low-confidence candidate still becomes an alert (`decided_by="unverified"`, `alert=True`) within `escalation_timeout_s`. Owned by Task 6 (`test_gpu_timeout_raises_unverified_alert`).
- **Missing or odd logprobs** (server omits them, value split over several tokens, only one of true/false in `top_logprobs`): confidence is computed from what is there or is `None`, and `None` always escalates. Owned by Task 5 and Task 6 (`test_none_confidence_escalates`).
- **Queue backlog** when the Pi falls behind (a crowded scene, a slow model): the watcher never blocks, and a candidate that cannot be queued becomes an `overflow` unverified alert, never a silent drop. Owned by Task 7 (`test_full_queue_emits_overflow_event`).
- **An owner who returns or lingers:** a person near the object resets the unattended clock, and one object fires once, not every frame. Owned by Task 3 (`test_owner_nearby_resets_clock`, `test_fires_once_per_object`).
- **Processing slower than real time** on the Pi over recorded clips: candidate times still follow video time, so per-event matching is right. Owned by Task 7 (`test_times_are_video_time`).

---

### Task 1: Scaffold, schemas, settings, event log

**Files:**
- Create: `edge-vlm-monitor/pyproject.toml`, `.gitignore`, `src/edgewatch/__init__.py`, `src/edgewatch/schemas.py`, `src/edgewatch/config.py`, `src/edgewatch/eventlog.py`, `tests/__init__.py`
- Test: `tests/test_schemas.py`, `tests/test_eventlog.py`

**Interfaces:**
- Produces (pydantic models in `schemas.py`):
  - `Box(x:int, y:int, w:int, h:int)` with `iou(other)->float`, `center()->tuple[float,float]`, `max_side()->int`
  - `Candidate(id:str, clip_id:str, t:float, box:Box, frame_index:int)`
  - `Verdict(abandoned:bool, description:str, confidence:float|None, model:str, latency_ms:float, server_timings:dict|None)`
  - `Event(candidate:Candidate, edge:Verdict|None, gpu:Verdict|None, alert:bool, decided_by:Literal["edge","escalated","unverified","overflow"], timings:dict[str,float], crop_path:str|None)`
- `config.Settings` (pydantic) with the Global Constraints defaults and `Settings.from_env()`. Tier config: `TierConfig(base_url, model, api_key)` with `Settings.edge_tier()` and `Settings.gpu_tier()`.
- `eventlog.EventLog(path)`: `.append(event:Event)` writes one JSON line and flushes. `read_events(path)->list[Event]` skips a truncated last line.

- [ ] **Step 1: Write the failing tests.** `test_box_iou` (identical boxes give 1.0, disjoint give 0.0, `Box(0,0,10,10)` vs `Box(5,0,10,10)` gives `1/3`). `test_decided_by_rejects_unknown` (`"gpu"` raises `ValidationError`). `test_settings_defaults` (every default value listed above). `test_eventlog_roundtrip` (two events in, the same two out). `test_read_skips_truncated_last_line`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_schemas.py tests/test_eventlog.py -v`. Expected: FAIL (import errors).
- [ ] **Step 3: Implement** the files above. `pyproject.toml` follows `redteam-framework/pyproject.toml` (setuptools, `where=["src"]`) with deps `numpy`, `opencv-python-headless`, `onnxruntime`, `pillow`, `pydantic>=2`, `openai`, `psutil`, `pyyaml`, `matplotlib`; extras `dev=["pytest"]` and `train=["torch","transformers","peft","accelerate","datasets"]`; script `edgewatch = "edgewatch.cli:main"`.
- [ ] **Step 4: Run** the same tests. Expected: PASS.
- [ ] **Step 5: Commit** `edge-vlm-monitor: scaffold, schemas, settings, event log`.

### Task 2: Static-region detector (dual background)

**Files:**
- Create: `src/edgewatch/watcher/__init__.py`, `src/edgewatch/watcher/background.py`
- Test: `tests/test_background.py`

**Interfaces:**
- Produces: `StaticRegionDetector(fps:float, static_s:float, long_lr=0.0005, short_lr=0.01, min_area=400)` with `.update(frame:np.ndarray)->list[Box]`, which returns the boxes of regions that have been static foreground for at least `static_s`.

Algorithm (dual background, Porikli-style). Keep two `cv2.createBackgroundSubtractorMOG2(detectShadows=False)` instances. Apply one with `long_lr` and one with `short_lr`. A pixel is static foreground when it is foreground in the long model and background in the short one. An evidence image (uint16) goes up by 1 where a pixel is static and down by `k=4` elsewhere, clamped at 0. Threshold it at `static_s*fps`, apply a morphological open, take connected components with area ≥ `min_area`, and return their bounding boxes.

- [ ] **Step 1: Write the failing tests** on synthetic 240×320 frames (a grey background with noise, seeded):
  - `test_object_dropped_becomes_static`: 100 empty frames, then a 30×30 dark square stays for `static_s*fps + 20` frames. The last update returns one box with IoU ≥ 0.5 against the square.
  - `test_moving_object_never_static`: a square moves 5 px per frame and nothing is returned.
  - `test_short_stay_not_static`: the square stays for `static_s*fps/2` frames and nothing is returned.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_background.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `StaticRegionDetector`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `watcher: dual-background static region detector`.

### Task 3: Person detector and unattended-object tracker

**Files:**
- Create: `src/edgewatch/watcher/persons.py`, `src/edgewatch/watcher/tracker.py`, `scripts/fetch_person_model.sh`
- Test: `tests/test_tracker.py`

**Interfaces:**
- Produces: `PersonDetector` Protocol with `.detect(frame)->list[Box]`. `OnnxPersonDetector(model_path:str, conf=0.4)` implements it with onnxruntime and keeps the person class only. Pick a small COCO detector whose licence allows use from a public repo, and avoid AGPL weights. The script downloads the weights into `models/` (gitignored) and the README cites the licence.
- Produces: `UnattendedTracker(clip_id:str, unattended_s:float, owner_radius_scale:float, match_iou:float)` with `.update(t:float, frame_index:int, static_boxes:list[Box], persons:list[Box])->list[Candidate]`.

The tracker matches static boxes to its tracks by IoU ≥ `match_iou`. A track's unattended clock starts when it appears. The clock resets whenever a person's box centre is within `owner_radius_scale * box.max_side()` of the track's box centre. A candidate is emitted once per track, when `t - clock_start ≥ unattended_s`. A track that has been unmatched for 2 s is dropped. Candidate ids are `f"{clip_id}:{track_no}"`.

- [ ] **Step 1: Write the failing tests** (pure timeline feeds, no images):
  - `test_fires_after_unattended_s`: the same static box every 0.2 s from t=0. No candidate before t=30, exactly one at the first update with t ≥ 30, carrying that box and t.
  - `test_owner_nearby_resets_clock`: a person next to the box until t=20 means the candidate fires at t ≥ 50 and not before.
  - `test_person_far_away_does_not_reset`: a person beyond the radius gives a candidate at t ≥ 30.
  - `test_fires_once_per_object`: updates continue to t=120 and only one candidate is emitted in total.
  - `test_two_objects_two_candidates`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_tracker.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the tracker, `OnnxPersonDetector` and the fetch script.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `watcher: person detector and unattended tracker`.

### Task 4: Context crops and tiling

**Files:**
- Create: `src/edgewatch/crops.py`
- Test: `tests/test_crops.py`

**Interfaces:**
- Produces: `context_crop(frame:np.ndarray, box:Box, margin:float, size:int)->PIL.Image`. It takes a square region of side `max(box.w, box.h) * (1 + 2*margin)` centred on the box, clipped to the frame and padded with black where it overhangs, then resized to `size × size`.
- Produces: `full_frame(frame, size:int)->PIL.Image`, which resizes the longest side to `size` (the ablation baseline).
- Produces: `tile(images:list[PIL.Image], tile_px:int)->PIL.Image` for 1 to 4 images. One image is returned as is. Two to four go into a 2×2 grid of `tile_px//2` cells, each with its 1-based number drawn in the top-left corner, empty cells black.

- [ ] **Step 1: Write the failing tests.** `test_crop_size_and_centre` (output is 512×512, and the box's centre pixel colour sits at the image centre). `test_crop_at_frame_edge_pads` (a box at the corner gives no exception, the right size and a black overhang). `test_tile_counts` (1 image comes back unchanged; 3 images give 512×512 with the 4th cell black). `test_tile_rejects_five` (`ValueError`).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_crops.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `crops: context crop, full frame, tiling`.

### Task 5: VLM client with log-probability confidence

**Files:**
- Create: `src/edgewatch/vlm.py`, `src/edgewatch/prompts.py`
- Test: `tests/test_vlm.py`

**Interfaces:**
- Consumes: `TierConfig`, `Verdict`.
- Produces: `VlmClient(tier:TierConfig, client:OpenAI|None=None, timeout_s:float|None=None)` with `.verify(image:PIL.Image, n_cells:int=1, hint:Verdict|None=None)->list[Verdict]` (length `n_cells`). `confidence_from_logprobs(content_tokens:list, value:bool)->float|None`.
- `prompts.py` holds the fixed system prompt (byte-identical across calls, for the prompt cache). For `n_cells=1` the schema is `{"abandoned": bool, "description": str}` with `abandoned` first. For `n_cells>1` it is `{"items": [{"cell": int, "abandoned": bool, "description": str}]}`. `hint`, used only by the GPU tier, adds one line with the edge model's answer.

The request sends the image as a base64 PNG `image_url` data URI, with `response_format` json_schema, `temperature=0`, `logprobs=True`, `top_logprobs=5`, `max_tokens=120`. It is retried once on a JSON validation error, the same way `redteam-framework/src/redteam/llm.py` does. Transport errors propagate. For each verdict value, `confidence_from_logprobs` finds the first content token whose stripped text is a non-empty prefix of `"true"` or `"false"` at the position of that item's `abandoned` value. It sums the probabilities of the `top_logprobs` alternatives that prefix `true` and those that prefix `false`, and returns the chosen side's share. If only the chosen side appears, it returns that probability. If logprobs are absent, it returns `None`. `latency_ms` is wall time. `server_timings` is the response's `timings` field when llama-server includes it, otherwise `None`.

- [ ] **Step 1: Write the failing tests** with a fake OpenAI client that returns canned `choices[0].message.content` and `choices[0].logprobs.content`:
  - `test_single_verdict_and_confidence`: content `{"abandoned": true, ...}`, chosen token `"true"` with p=0.9 and alternative `"false"` with p=0.1, gives `confidence ≈ 0.9`.
  - `test_split_token_true`: the value is split as `"tr"`,`"ue"` with the alternatives at the `"tr"` position; the confidence comes from that first position.
  - `test_missing_logprobs_gives_none`.
  - `test_tiled_returns_n_verdicts_in_cell_order`: the items come back out of order and are returned sorted by cell, each with its own confidence.
  - `test_request_shape`: an image `image_url` data URI, `logprobs=True`, `temperature=0`, and the system prompt identical across two calls.
  - `test_invalid_json_retried_once_then_raises`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_vlm.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `vlm: OpenAI-compatible client with logprob confidence`.

### Task 6: Cascade decision

**Files:**
- Create: `src/edgewatch/cascade.py`
- Test: `tests/test_cascade.py`

**Interfaces:**
- Consumes: `VlmClient.verify`, `Verdict`.
- Produces: `decide(edge_verdict:Verdict, crop:PIL.Image, gpu:VlmClient|None, cutoff:float, timeout_s:float)->tuple[bool, str, Verdict|None, float]`, returning `(alert, decided_by, gpu_verdict, network_ms)`.

The rules:
- If `edge_verdict.confidence` is not `None` and ≥ `cutoff`, the result is `(edge.abandoned, "edge", None, 0)`.
- Otherwise the case is escalated, with `hint=edge_verdict`. On success the result is `(gpu.abandoned, "escalated", gpu, ms)`.
- If the GPU tier is missing, raises, or exceeds `timeout_s`, the result is `(True, "unverified", None, ms)`. This fails towards alerting, because the candidate already passed the temporal rule.

- [ ] **Step 1: Write the failing tests:** `test_confident_edge_decides`, `test_low_confidence_escalates_and_gpu_is_final` (edge says True at 0.6, GPU says False, so the alert is False and `decided_by` is `escalated`), `test_none_confidence_escalates`, `test_gpu_timeout_raises_unverified_alert` (a fake that sleeps past the timeout returns within `timeout_s + 0.5` s with `(True,"unverified")`), `test_gpu_error_raises_unverified_alert`, `test_no_gpu_configured_is_unverified`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_cascade.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Enforce the timeout with the OpenAI client's `timeout` and also a `concurrent.futures` deadline.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `cascade: edge-first decision with GPU escalation and autonomy`.

### Task 7: Verifier worker, pipeline and `run` CLI

**Files:**
- Create: `src/edgewatch/worker.py`, `src/edgewatch/pipeline.py`, `src/edgewatch/cli.py`
- Test: `tests/test_worker.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1–6.
- Produces: `VerifierWorker(edge:VlmClient, gpu:VlmClient|None, settings:Settings, log:EventLog, crops_dir:Path|None)` with `.submit(candidate, frame)->None` (never blocks), `.start()`, and `.close(drain:bool=True)`. The worker thread takes up to `max_tile` pending candidates. It tiles them when there are more than one, otherwise sends a single crop, calls `edge.verify` once, then runs `decide` per candidate on its single crop. It writes one `Event` per candidate with timings `crop_ms`, `edge_ms`, `network_ms`, `total_ms` (from submit to log). When `submit` meets a full queue (`queue_max`), it writes an `Event` with `decided_by="overflow"`, `alert=True` and `edge=None` straight away.
- Produces: `run_source(source:str|int, clip_id:str, settings, detector:PersonDetector, worker, person_every_n:int=3)->None`. The frame loop reads with `cv2.VideoCapture`. The time is `CAP_PROP_POS_MSEC/1000` for files and `time.monotonic()` from start for an int camera index. It calls `StaticRegionDetector`, calls the person detector every `n` frames (reusing the last result in between), calls `UnattendedTracker`, and submits each candidate.
- CLI: `edgewatch run --source <path|cam-index> --clip-id ID --log runs/<name>/events.jsonl [--crops-dir ...] [--no-gpu] [--full-frame] [--no-tile]`. The last two are the ablation switches and are recorded in a `runs/<name>/run.json` along with the settings, tier models, host and date.

- [ ] **Step 1: Write the failing tests** with fake VLM clients and fake detector:
  - `test_batches_pending_into_one_tiled_call`: 3 candidates submitted while the worker is paused give one `edge.verify` call with `n_cells=3` and 3 events.
  - `test_no_tile_flag_calls_per_candidate`.
  - `test_full_queue_emits_overflow_event`: with `queue_max=1` and the worker not started, 2 submits give one `overflow` event logged with `alert=True`, and `submit` returns in under 50 ms.
  - `test_times_are_video_time` (pipeline): a synthetic 10 fps video file written with `cv2.VideoWriter` in tmp shows an object dropped at 2 s with `unattended_s=3`. The candidate `t` is ≈ 2 + `static_s` + 3 within ±0.5 s, even with an artificial 50 ms delay per frame.
  - `test_run_json_records_settings_and_host`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_worker.py tests/test_pipeline.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Smoke test on the laptop.** Run `edgewatch run --source 0 --clip-id webcam --log runs/smoke/events.jsonl --no-gpu` against a local `llama-server` serving SmolVLM-500M-Instruct GGUF (`scripts/serve.sh`, below). Leave a bag in view for 30 s or more and confirm that one event is logged. Record the result in the commit message.
- [ ] **Step 6: Commit** `pipeline: verifier worker, frame loop, run CLI` and add `scripts/serve.sh <gguf> <mmproj> <port>` (wraps `llama-server -m ... --mmproj ... --port ... -c 4096`).

### Task 8: Dataset register, ground truth and scene folds

**Files:**
- Create: `data/LICENSES.yaml`, `data/DATASETS.md`, `src/edgewatch/data/__init__.py`, `src/edgewatch/data/gt.py`, `src/edgewatch/data/adapters.py`, `src/edgewatch/data/folds.py`
- Test: `tests/test_gt.py`, `tests/test_folds.py`, `tests/fixtures/` (small files in the real formats)

**Interfaces:**
- `data/LICENSES.yaml`: one entry per dataset with `name`, `url`, `terms_url`, `terms_summary`, `redistribution: allowed|forbidden|unknown`, `checked_on`. `unknown` is treated as forbidden. Fill it in from the datasets' own pages during this task. `DATASETS.md` gives manual download steps into `data/raw/<dataset>/`. Note that AVSS 2007 i-LIDS needs a Home Office licence: it is optional and skipped if absent.
- Normalised ground truth `data/work/gt.csv`, columns exactly: `dataset,clip_id,scene_id,event_t_s,x,y,w,h`, one row per abandonment event. The box is the object at the moment of abandonment. `scene_id` groups all camera views and clips of one physical scene (PETS 2006: one scene per scenario, all 4 views together).
- Produces: `load_gt(path)->list[GtEvent]`, `adapters.convert(dataset:str, raw_dir:Path)->list[GtEvent]` for `pets2006`, `aboda`, `cdnet_iom` and optionally `avss2007`. `folds.make_folds(scene_ids:list[str], k:int, seed:int)->dict[str,int]` (scene to fold).
- First inspect the downloaded annotation files. Write each adapter against the real format and copy a trimmed real sample into `tests/fixtures/`. If a dataset gives only an event time and no box, take the box from the first frame's static region (Task 2) nearest the annotated location, and note this in `DATASETS.md`.

- [ ] **Step 1: Write the failing tests.** `test_<dataset>_adapter_parses_fixture` (for each adapter, the expected rows from the fixture). `test_folds_group_scenes` (every scene in exactly one fold, the same seed giving the same mapping). `test_folds_balanced` (fold sizes differ by at most 1 scene). `test_unknown_licence_is_forbidden`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_gt.py tests/test_folds.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement**, plus the CLI `edgewatch gt --raw data/raw --out data/work/gt.csv --folds data/work/folds.json`.
- [ ] **Step 4: Run.** Expected: PASS. Run the CLI on the real downloads and paste the event and scene counts per dataset into `DATASETS.md`.
- [ ] **Step 5: Commit** `data: licence register, ground-truth adapters, scene folds`.

### Task 9: Candidate extraction and labelling

**Files:**
- Create: `src/edgewatch/data/candidates.py`
- Test: `tests/test_candidates.py`

**Interfaces:**
- Consumes: `StaticRegionDetector`, `UnattendedTracker`, `OnnxPersonDetector`, `context_crop`, `full_frame`, `GtEvent`, folds.
- Produces: `label(candidate:Candidate, gt:list[GtEvent], settings)->bool`. It is positive when some event on the same clip has `candidate.box.iou(gt_box) ≥ match_iou` (or the candidate's centre lies inside the GT box) and `gt.event_t_s ≤ candidate.t ≤ gt.event_t_s + unattended_s + event_window_s`.
- Produces: `extract(clip_path, clip_id, settings, detector)->list[(Candidate, frame)]` (the watcher only, no VLM).
- CLI: `edgewatch candidates --gt data/work/gt.csv --folds data/work/folds.json --out data/work/candidates/` writes `candidates.jsonl` (rows: `Candidate` + `label` + `scene_id` + `fold` + `crop_path` + `full_path`) and the crop and full-frame PNGs. It also writes `watcher_recall.json`: per dataset, the share of GT events matched by at least one candidate, with `n`.

- [ ] **Step 1: Write the failing tests.** `test_label_positive_on_overlap_and_time`, `test_label_negative_before_event`, `test_label_negative_other_clip`, `test_label_negative_far_box`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_candidates.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Then run the CLI on the real data and record the positive and negative counts per fold in `DATASETS.md`.
- [ ] **Step 5: Commit** `data: candidate extraction and labelling`.

### Task 10: Teacher descriptions and SFT export

**Files:**
- Create: `src/edgewatch/train/__init__.py`, `src/edgewatch/train/sft_data.py`
- Test: `tests/test_sft_data.py`

**Interfaces:**
- Consumes: `candidates.jsonl`, `VlmClient` (GPU tier as teacher), `prompts`.
- Produces: `teacher_describe(client, crop, label:bool)->str`. It asks the GPU model for a one-line description given the known label, so the label always comes from ground truth and never from the teacher.
- Produces: `to_sft_row(candidate_row, description)->dict` in the chat format the SmolVLM processor accepts: `{"images":[crop_path], "messages":[system, user(<image> + fixed instruction), assistant(json.dumps({"abandoned":label,"description":description}))]}`. The assistant JSON is identical in key order to what `prompts.py` asks for.
- CLI: `edgewatch sft-data --candidates ... --out data/work/sft/` writes `fold_<k>_train.jsonl` (all folds except k) and `spotcheck.csv` (a random 10% with columns `crop_path,label,description,ok`) for manual review. Rows marked `ok=no` are dropped on re-export with `--spotcheck spotcheck.csv`.

- [ ] **Step 1: Write the failing tests.** `test_label_comes_from_gt_not_teacher` (the fake teacher text says "not abandoned", the GT label is True, so the assistant JSON has `abandoned: true`). `test_fold_k_excludes_fold_k_scenes`. `test_spotcheck_rejections_dropped`. `test_assistant_json_key_order`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_sft_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Run it for real with the GPU server up, and review `spotcheck.csv` (manual step for the author).
- [ ] **Step 5: Commit** `train: teacher descriptions and SFT export`.

### Task 11: Per-fold LoRA fine-tune and GGUF conversion

**Files:**
- Create: `src/edgewatch/train/lora.py`, `scripts/train_folds.sh`, `scripts/to_gguf.sh`
- Test: `tests/test_lora_collate.py` (skipped unless `transformers` is installed)

**Interfaces:**
- Produces: `train(fold:int, sft_dir:Path, base:str="HuggingFaceTB/SmolVLM-500M-Instruct", out:Path, epochs:int=3, lr:float=1e-4, r:int=16, seed:int=0)->Path` (the merged HF model dir). Loss covers assistant tokens only. LoRA targets the language model's attention and MLP projections, and the vision encoder stays frozen. Hyperparameters are defaults the builder may tune: record the final values in `models/fold_<k>/train.json`.
- `scripts/to_gguf.sh <merged_dir> <out_dir>` runs llama.cpp `convert_hf_to_gguf.py` twice (the model at `--outtype f16`, and with `--mmproj` for the projector), then `llama-quantize` to `Q4_K_M` and `Q8_0`. The fold models go to `models/fold_<k>/`. The base 256M, 500M and ~2B SmolVLM models are fetched as GGUF into `models/base/` (from ggml-org where available, otherwise converted the same way).
- `scripts/train_folds.sh` loops k = 0..`n_folds-1`.

- [ ] **Step 1: Write the failing test.** `test_collate_masks_non_assistant_tokens`: on a tiny two-row batch using the real processor from the local HF cache (skipped if unavailable), labels are -100 everywhere except the assistant span.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_lora_collate.py -v`. Expected: FAIL, or SKIP when the train extra is absent.
- [ ] **Step 3: Implement** `lora.py` and the scripts.
- [ ] **Step 4: Run the test.** Expected: PASS. Then run `scripts/train_folds.sh` and `scripts/to_gguf.sh` on the laptop (manual). Confirm that each `models/fold_<k>/` has `Q4_K_M` and `mmproj` files and that `scripts/serve.sh` answers one crop.
- [ ] **Step 5: Commit** `train: per-fold LoRA fine-tune and GGUF conversion` (code only, no weights).

### Task 12: Metrics

**Files:**
- Create: `src/edgewatch/eval/__init__.py`, `src/edgewatch/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `prf(preds:list[bool], labels:list[bool])->dict` with `precision`, `recall`, `f1`, `tp`, `fp`, `fn`, `tn`, `n_pos`, `n`, `precision_ci`, `recall_ci` (Wilson 95%) and `f1_ci` (scene-level bootstrap, 1000 resamples, seeded). A `scene_ids` argument is required for the bootstrap.
  - `per_event(events:list[Event], gt:list[GtEvent], settings)->dict`, the same keys for end-to-end alerts. A GT event counts as detected if an `alert=True` event matches it under Task 9's `label` rule. An alert matching no GT event is a false positive.
  - `cutoff_curve(edge_conf:list[float|None], edge_pred, gpu_pred, labels, grid=np.arange(0,1.0001,0.05))->list[dict]` with `cutoff`, `escalation_rate`, `f1` per point.
  - `cv_cutoff(rows, folds)->dict` chooses the cutoff maximising F1 on the other folds, applies it to each held-out fold, and returns the pooled result plus the per-fold chosen cutoffs.
  - `calibration(conf, correct, bins=10)->dict` with the per-bin counts and accuracy, and `ece`.

- [ ] **Step 1: Write the failing tests** with exact values on tiny hand-made inputs: `test_prf_counts` (preds `[T,T,F,F]`, labels `[T,F,T,F]`: precision 0.5, recall 0.5). `test_wilson_ci_known_value` (5 out of 10 gives about (0.237, 0.763) to 3 dp). `test_bootstrap_deterministic_with_seed`. `test_per_event_alert_matches_gt`. `test_unmatched_alert_is_fp`. `test_cutoff_zero_never_escalates_cutoff_one_always`. `test_none_confidence_counts_as_escalated`. `test_cv_cutoff_never_uses_heldout_fold` (the held-out fold's own labels changed leaves its chosen cutoff unchanged). `test_ece_perfect_calibration_zero`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `eval: metrics with CIs, cutoff CV, calibration`.

### Task 13: Offline evaluation runner and Pi benchmark

**Files:**
- Create: `src/edgewatch/eval/run.py`, `src/edgewatch/eval/bench.py`, `src/edgewatch/hostinfo.py`
- Test: `tests/test_eval_run.py`, `tests/test_bench.py`

**Interfaces:**
- Produces: `hostinfo.host()->dict` (see Global Constraints).
- Produces: `evaluate(candidates_jsonl, config:EvalConfig, client:VlmClient, out:Path)->Path`. `EvalConfig(name, model_label, quant, input:Literal["crop","full"], tiled:bool, fold:int|None)`: when `fold` is set, only that fold's held-out rows are scored. Predictions are cached in `runs/eval/<config.name>/preds.jsonl` (one row per candidate: id, verdict, confidence, latency_ms, server_timings, host), and a rerun skips ids already present. When `tiled` is set, the held-out candidates are grouped in fours by clip and time order.
- Produces: `bench(client, crops:list[Path], n:int, server_pid:int|None, power_w:float|None)->dict`. It returns latency p50/p95, the `server_timings` split (prompt vs predicted ms where available; if the image encode is reported separately, keep it separate), peak RSS of `server_pid` sampled every 100 ms with psutil, `power_w` or `"not measured"`, and `host`.
- CLI: `edgewatch eval --config <name> ...` and `edgewatch bench --crops data/work/candidates/ --n 50 --server-pid <pid> [--power-w 6.1]`. The configs to run (README matrix) are the Q4_K_M models: base 256M crop, base 500M crop, base ~2B crop, fine-tuned 500M crop (per fold, pooled), fine-tuned 500M full, fine-tuned 500M tiled, fine-tuned 500M Q8_0 crop, GPU 7B crop, and FP16 500M crop on the laptop. The ~2B model runs on a 50-candidate Pi sample for latency, and its accuracy is run on the laptop at Q4_K_M, labelled as such.

- [ ] **Step 1: Write the failing tests:** `test_eval_resumes_from_cache` (a second run makes 0 client calls), `test_fold_filter_scores_heldout_only`, `test_tiled_groups_of_four_by_clip`, `test_bench_records_host_and_not_measured_power`, `test_bench_percentiles` (fake latencies 1..100 give p50 = 50.5 and p95 = 95.05).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_eval_run.py tests/test_bench.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `eval: offline runner with cache, Pi benchmark`.

### Task 14: Report

**Files:**
- Create: `src/edgewatch/eval/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `runs/eval/*/preds.jsonl`, `runs/bench/*.json`, `runs/e2e/*/events.jsonl` with `run.json`, `data/work/gt.csv`, `watcher_recall.json`.
- Produces: `build_report(runs_dir, out_md:Path, out_json:Path)`. It writes these tables: per-candidate accuracy per config (with n and CIs), per-event end-to-end accuracy for the cascade, edge-only and GPU-only, watcher recall, the cutoff curve with the CV-chosen cutoff, calibration (ECE and a reliability table), Pi latency, RAM and power, and the ablation deltas. A missing source shows "not yet run". A bench result whose host is not `aarch64` never fills a Pi cell: it goes to a "laptop" column. Every run also writes `quality_vs_speed.png` (matplotlib), accuracy against Pi p50 latency per model size. CLI: `edgewatch report --runs runs/ --out runs/report.md` (also writes `runs/report.json`).

- [ ] **Step 1: Write the failing tests:** `test_missing_runs_say_not_yet_run`, `test_x86_bench_never_in_pi_column`, `test_counts_and_ci_present_for_every_accuracy_cell`, `test_power_not_measured_rendered`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `eval: report generator`.

### Task 15: Replay page

**Files:**
- Create: `src/edgewatch/replay.py`, `replay/site/index.html`, `replay/site/app.js`, `replay/site/style.css`, `replay/site/README.md` (HF Space front matter: `sdk: static`)
- Test: `tests/test_replay.py`

**Interfaces:**
- Consumes: the e2e `events.jsonl` files, `data/LICENSES.yaml`, the clip paths, and the report JSON.
- Produces: `build_replay(e2e_dir, licenses, clips_index, out=replay/site)`. For each clip, if its dataset has `redistribution: allowed`, it cuts an excerpt with ffmpeg around the alerts (from 10 s before the first candidate to 10 s after the last; H.264, 640 px wide, no audio) into `media/`. It copies the event crops and writes `data/clips.json`: per clip, `video` (or `null`), `dataset`, `citation`, and `events` (`t`, `box`, `decided_by`, `alert`, the edge and GPU verdicts, timings). Events of non-allowed clips stay out of the page's video list but still count in `data/summary.json`, which holds the headline numbers taken from the report JSON.
- The page plays each clip with alert markers at `t`, colour-coded by `decided_by` (edge, escalated, unverified, overflow) and drawn on the video at `box`. A click opens a panel with the crop, both answers, confidences and timings. An "About these numbers" panel shows the summary, the Pi and laptop hosts, the small-test-set caveat with counts, and a link to the recorded video (URL from `summary.json`, set in Task 16). Each clip has its citation and a research-use note. CLI: `edgewatch replay --e2e runs/e2e --report runs/report.json --out replay/site`.

- [ ] **Step 1: Write the failing tests:** `test_forbidden_dataset_has_no_video` (and ffmpeg is never called for it), `test_unknown_licence_treated_forbidden`, `test_clips_json_schema` (keys exactly as above), `test_excerpt_window_bounds`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_replay.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the builder and the static page.
- [ ] **Step 4: Run.** Expected: PASS. Open `replay/site/index.html` via `python -m http.server` with a fixture build and check playback, markers and the detail panel (manual, or with the run skill).
- [ ] **Step 5: Commit** `replay: static replay page and builder` (no media).

### Task 16: Pi deployment, real runs, recorded video, README

This task is mostly manual on the author's hardware. The deliverable is the published numbers.

**Files:**
- Create: `scripts/pi_setup.sh`, `edge-vlm-monitor/README.md`
- Modify: root `README.md` (project 3 row: link the code, set the status)

- [ ] **Step 1:** Write `scripts/pi_setup.sh` for 64-bit Raspberry Pi OS. It installs the system packages and ffmpeg, builds llama.cpp natively for ARM CPU (`cmake -B build -DGGML_NATIVE=ON && cmake --build build -j4 --target llama-server`), creates the venv, and installs the package. Run it on the Pi and confirm `llama-server --version`.
- [ ] **Step 2:** On the Pi, for each fold k, serve `models/fold_<k>/` Q4_K_M with `scripts/serve.sh`. Run `edgewatch eval` for the fold configs, then run `edgewatch run` end to end over that fold's held-out clips with the laptop GPU server up. Logs go to `runs/e2e/fold_<k>/`. Repeat one fold with `--no-gpu` for the edge-only comparison.
- [ ] **Step 3:** Run `edgewatch bench` on the Pi for each model size and quantization, with a USB-C power meter reading passed as `--power-w` if one is available.
- [ ] **Step 4:** Run the laptop configs (GPU 7B alone, FP16 500M, ~2B accuracy).
- [ ] **Step 5:** Run `edgewatch report` and `edgewatch replay`, and publish `replay/site` as a static HF Space (manual; the author's account).
- [ ] **Step 6:** Record the real-hardware video: Pi with a camera, the laptop GPU tier on the LAN, a bag left in view, an alert appearing (one Pi-decided and one escalated), and the laptop unplugged to show an `unverified` alert. Put the link in `summary.json` and the README.
- [ ] **Step 7:** Write `edge-vlm-monitor/README.md` with an architecture diagram, demo GIF, how to run, the report tables copied from `report.md` (real runs only), the trade-offs (crop vs full, tiling, quantization, model size, cascade cutoff), the small-test-set caveat with counts, dataset citations and licence notes, and a statement that the model is private. Update the root README row for project 3.
- [ ] **Step 8:** Run the full test suite (`.venv/bin/pytest`). Expected: all pass. Commit `edge-vlm-monitor: Pi deployment, results, README`.
