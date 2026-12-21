# EdgeWatch: abandoned-object monitor with edge/GPU escalation

A Raspberry Pi 5 watches a camera. A classical watcher finds objects that someone left behind. A small 4-bit vision-language model (VLM) on the Pi checks each candidate. Only the low-confidence cases go over the LAN to a larger VLM on a laptop GPU. If that laptop is unreachable, the Pi raises the alert itself, marked `unverified`.

This is a portfolio project, not a security product. Every number must come from a real run. Nothing has been run on the target hardware yet, so the results section below says "not yet run".

demo GIF: after the first real run

## Architecture

```mermaid
flowchart LR
    CAM[Camera / video clip] --> W[Watcher<br/>dual background model<br/>+ person detector]
    W -->|candidate| Q[Bounded queue]
    W -.->|queue full| OV[overflow alert]
    Q --> E[Edge VLM on the Pi<br/>4-bit GGUF, llama-server]
    E --> C{Cascade<br/>confidence from<br/>verdict logprobs}
    C -->|confident| EV[(Event log<br/>JSONL)]
    C -->|low or unknown| G[GPU VLM on the laptop<br/>llama-server over LAN]
    G -->|final verdict| EV
    G -.->|down or timeout| UV[unverified alert]
    OV --> EV
    UV --> EV
    EV --> R[report.md / report.json]
    EV --> P[Static replay page]
```

## How it works

1. **Watcher.** A dual background model (a long-term and a short-term one) finds new static regions. A small person detector and tracker (YOLOX-Nano, ONNX) checks whether an owner is near. A static object with no person within a radius for longer than the unattended threshold becomes a candidate. One object fires once. An owner who returns resets the clock.
2. **Queue.** Candidates go to a bounded queue drained by a background worker, so the watcher never blocks. A candidate that cannot be queued becomes an `overflow` alert. It is never dropped silently.
3. **Edge verifier.** The worker cuts a context crop around the candidate and asks the edge VLM, through an OpenAI-compatible `llama-server`, for a short JSON verdict (`abandoned`, `description`). Several pending candidates can be tiled into one grid image and checked in one call. Confidence comes from the token log-probabilities of the verdict, not from a number the model writes.
4. **Escalation.** Below the cutoff, or when confidence is unknown, the crop goes to the larger VLM on the laptop. Its verdict is final.
5. **Edge autonomy.** If the GPU tier is down, slow or returns junk, the Pi alerts anyway, marked `unverified`. The edge never depends on the GPU.
6. **Event log.** Every decision is a JSONL `Event`, with `decided_by` one of `edge`, `escalated`, `unverified`, `overflow`. All times are video time from the frame timestamp (a live camera uses a monotonic clock). The log feeds the evaluation report and the replay page.

Both tiers are reached only through the `openai` SDK against local `llama-server` instances. There are no hosted APIs. Settings come from environment variables: `EDGE_LLM_BASE_URL`, `EDGE_LLM_MODEL`, `GPU_LLM_BASE_URL`, `GPU_LLM_MODEL`, `LLM_API_KEY`, and `EDGE_CUTOFF` for the cascade cutoff (default 0.8; `edgewatch run --cutoff` overrides it).

## Install and tests

Laptop or any dev machine:

```
cd edge-vlm-monitor
uv venv --python 3.11
uv pip install -e ".[dev]"          # add ,train on the laptop for fine-tuning
.venv/bin/pytest -q
```

The tests are offline (fakes, no network, no real models or datasets).

Raspberry Pi 5 (64-bit Raspberry Pi OS): `scripts/pi_setup.sh` installs the system packages, builds `llama-server` and `llama-quantize` natively, creates `.venv`, installs the package and fetches the person model. `LLAMA_CPP_DIR` defaults to `$HOME/llama.cpp`.

## Reproducing the results

Nothing below has been run yet. Each step is meant to be run in order. Do not copy any number into this README unless it came from `runs/report.md`. Steps run on the laptop unless marked **[Pi]**. Run `source .venv/bin/activate` from `edge-vlm-monitor/` first.

### A. Setup

1. **[Pi]** `scripts/pi_setup.sh`, then `$LLAMA_CPP_DIR/build/bin/llama-server --version`. Add `$LLAMA_CPP_DIR/build/bin` to `PATH`, because `scripts/serve.sh` calls plain `llama-server`.
2. **Laptop:** build llama.cpp with CUDA (`cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-server llama-quantize`) and `export LLAMA_CPP_DIR=<checkout>`. `uv pip install -e ".[dev,train]"`. `scripts/fetch_person_model.sh`.
3. Check ffmpeg is installed on both (`ffmpeg -version`).

### B. Datasets and ground truth

1. Download into `data/raw/<dataset>/` (gitignored), following `data/DATASETS.md`: `pets2006`, `aboda`, `cdnet_iom`. `avss2007` is optional and needs a Home Office i-LIDS licence.
2. **Verify each ground-truth adapter against the real files.** The adapters were written from assumed formats, because the dataset sites were unreachable when they were built. Open the real annotation files for PETS 2006 (XML structure, `fps`, abandoned state and luggage class), ABODA (whether per-video annotation files exist at all and what they contain) and CDnet (`groundtruth/`, `temporalROI.txt`). Fix the adapter in `src/edgewatch/data/adapters.py` wherever the real format differs, and adjust `tests/fixtures/` to match.
3. Fill in `data/aboda_scenes.yaml` (video to physical location, for example `video3: location_a`). Videos filmed in the same place must share a scene, or scenes leak across folds. Then pick the ABODA frame rate if the `.avi` cannot give one: `--fps N`.
4. `edgewatch gt --raw data/raw --out data/work/gt.csv --folds data/work/folds.json [--fps N]`. Read the output: any `!! ... ASSUMED` line means event times are guessed. Check the scene and event counts per dataset, and record them in `data/DATASETS.md` (its Counts section is "not yet run").
5. **Review the CDnet boxes by eye.** The CDnet event time and box are derived from the ground-truth masks (the last frame's largest moving component), and may include a person. Compare each `cdnet_iom` row in `data/work/gt.csv` with the frames and correct the CSV or the adapter. Check the fold count: `folds.json` can have fewer folds than `n_folds` when there are few scenes.
6. **Check `data/LICENSES.yaml`.** Read each dataset's actual terms and update `redistribution` (`allowed` or `forbidden`), `terms_summary` and `checked_on`. Every entry is `unknown` today, and `unknown` is treated as forbidden. Footage reaches the replay page only for `allowed` datasets.

### C. Candidates and training data

1. `edgewatch candidates --gt data/work/gt.csv --folds data/work/folds.json --raw data/raw --out data/work/candidates/ --person-model models/yolox_nano.onnx`. Note the positive and negative counts per fold and the watcher recall per dataset. If a fold has no positives, stop and fix the data before going on.
   **Check the label window on the real data.** A candidate is positive when it matches a GT box and `event_t_s - unattended_s <= t <= event_t_s + unattended_s + event_window_s`. Look at the spread of `t - event_t_s` for the candidates that matched:
   ```
   python -I - <<'PY'
   import json
   from edgewatch.config import Settings
   from edgewatch.data.candidates import _matches
   from edgewatch.data.gt import load_gt
   from edgewatch.schemas import Candidate
   s, gt = Settings(), load_gt("data/work/gt.csv")
   for line in open("data/work/candidates/candidates.jsonl"):
       r = json.loads(line)
       c = Candidate.model_validate({k: r[k] for k in ("id", "clip_id", "t", "box", "frame_index")})
       for g in gt:
           if _matches(c, g, s):
               print(f"{g.dataset} {g.clip_id} t - event_t_s = {c.t - g.event_t_s:+.1f} s")
   PY
   ```
   If the offsets bunch against either edge of the window, the GT times or the window are off; fix them before training.
2. Start the GPU teacher: `scripts/serve.sh <gpu-7b.gguf> <gpu-7b-mmproj.gguf> 8081` (Qwen2.5-VL 7B class). Then `GPU_LLM_BASE_URL=http://localhost:8081/v1 edgewatch sft-data --candidates data/work/candidates/candidates.jsonl --out data/work/sft/`. It writes `fold_<k>_train.jsonl` per fold and the sheet `data/work/sft/spotcheck.csv`.
3. **Spot-check review.** Open `data/work/sft/spotcheck.csv`, look at each sampled crop against the teacher description, and mark `ok=no` for bad ones. Re-run the `sft-data` command with `--spotcheck data/work/sft/spotcheck.csv` added, so rejected rows are dropped.

### D. Fine-tune and convert (laptop GPU)

1. `scripts/train_folds.sh data/work/sft models` (venv active). It trains one LoRA model per fold into `models/fold_<k>/`.
2. For each fold: `LLAMA_CPP_DIR=$LLAMA_CPP_DIR scripts/to_gguf.sh models/fold_<k>/merged models/fold_<k>/gguf`. This writes `model-f16.gguf`, `model-Q4_K_M.gguf`, `model-Q8_0.gguf` and `mmproj-f16.gguf`.
3. **Check HF vs llama.cpp parity on one fold, before any eval.** Compare fold k's merged HF model with the same fold's own f16 GGUF, so only the runtime differs:
   - HF side: load `models/fold_<k>/merged` with the processor saved next to it. It carries the training image settings (`do_image_splitting=False`, `longest_edge` 512: one 512 px crop is one tile of 64 image tokens, not 16 tiles plus a global view). Prompt it with `SYSTEM_PROMPT` and `user_text(1)` from `edgewatch.prompts`, greedy decoding.
   - Server side: `scripts/serve.sh models/fold_<k>/gguf/model-f16.gguf models/fold_<k>/gguf/mmproj-f16.gguf 8081`, queried with `edgewatch.vlm.VlmClient.verify`.
   - On the same 20 or so crops from `data/work/candidates/crops/`, compare per crop the verdict and the confidence (on the HF side, the probability share of `true` vs `false` at the verdict token, the same rule as `confidence_from_logprobs`). If the llama-server log shows the image token count per request, check that it is 64.
   - **Check the chat template.** `scripts/serve.sh` passes `--jinja`, so the server renders the model's own template. POST the same system and user messages to the server's `/apply-template` endpoint (`curl -s localhost:8081/apply-template -H 'Content-Type: application/json' -d '{"messages": [...]}'`) and compare the returned `prompt` with `processor.apply_chat_template(messages, add_generation_prompt=True)` from the merged dir. Only the image placeholder may differ.
   A systematic verdict disagreement, confidences further apart than f16 rounding explains, another image token count or another prompt means the server does not see what training saw, and the GGUF numbers are not trustworthy until it is fixed.
4. Base models: `scripts/fetch_base_gguf.sh` (to `models/base/`). ggml-org publishes only Q8_0 and f16 for SmolVLM 256M and 500M, so make the Q4_K_M files yourself. Download the f16 GGUF and mmproj for each (`SmolVLM-256M-Instruct-f16.gguf`, `SmolVLM-500M-Instruct-f16.gguf`, from `ggml-org/SmolVLM-256M-Instruct-GGUF` and `ggml-org/SmolVLM-500M-Instruct-GGUF`), then:
   `$LLAMA_CPP_DIR/build/bin/llama-quantize models/base/SmolVLM-500M-Instruct-f16.gguf models/base/SmolVLM-500M-Instruct-Q4_K_M.gguf Q4_K_M` (same for 256M).
   The ~2B base (SmolVLM-Instruct) is published as Q4_K_M already. The 7B GPU model and its mmproj you fetch yourself.
5. **Copy to the Pi** (replace `pi@pi5.local` and the remote project path). Everything the Pi-side steps read must be there, and paths in `candidates.jsonl` are relative to its directory, so keep the layout:
   ```
   R=pi@pi5.local:edge-vlm-monitor
   rsync -av --exclude '*f16*' models/base/ $R/models/base/
   for k in 0 1 2 3; do rsync -av models/fold_$k/gguf/ $R/models/fold_$k/gguf/; done   # one per fold actually trained
   rsync -av data/work/candidates/ $R/data/work/candidates/    # candidates.jsonl + crops/ + full/ (E, F)
   rsync -av data/work/gt.csv data/work/folds.json $R/data/work/
   ```
   For the end-to-end runs (G), also copy the held-out clips (from the list in G) into the same `data/raw/<dataset>/...` layout on the Pi, e.g. `rsync -av --relative data/raw/pets2006/<clip>.avi $R/` (a CDnet clip is the whole `<video>/input/` directory). The `scripts/fetch_person_model.sh` model is fetched by `pi_setup.sh`.

### E. Eval configs (per candidate)

Each `edgewatch eval` scores one configuration against a running server. `--tier edge` reads `EDGE_LLM_BASE_URL` (default `http://localhost:8080/v1`), `--tier gpu` reads `GPU_LLM_BASE_URL` (default `http://laptop.local:8081/v1`). Results land in `runs/eval/<config>/`. Labels are what `edgewatch report` joins on: the report expects `ft-500m` (Q4_K_M, crop, single) as the edge row and `gpu-7b` as the GPU row (change with `--cascade-edge` / `--cascade-gpu`).

1. **Fine-tuned, per fold k [Pi].** Serve the fold's model: `scripts/serve.sh models/fold_<k>/gguf/model-Q4_K_M.gguf models/fold_<k>/gguf/mmproj-f16.gguf 8080`. Then:
   `edgewatch eval --config ft-500m-crop-single-f<k> --model-label ft-500m --quant Q4_K_M --input crop --fold <k> --trained-fold <k> --tier edge`
   Each fold's eval must hit the server serving that fold's model. The command checks that the served model name contains `fold_<k>` (use `--skip-model-check` only for an aliased server, and note it). Stop the server before serving the next fold. Ablations on the same server: `--input full` (name `ft-500m-full-single-f<k>`) and `--tiled` (name `ft-500m-crop-tiled-f<k>`), with the same `--fold`/`--trained-fold`.
2. **Base models [Pi].** For each of SmolVLM-256M (Q8_0, Q4_K_M), 500M (Q8_0, Q4_K_M) and ~2B (Q4_K_M): serve it on 8080 with `scripts/serve.sh <model>.gguf <mmproj>.gguf 8080`, then
   `edgewatch eval --config base-500m-q4-crop-single --model-label base-500m --quant Q4_K_M --input crop --tier edge`
   The mmproj for the base models is the matching `mmproj-SmolVLM-<size>-Instruct-Q8_0.gguf` (`mmproj-SmolVLM-Instruct-Q8_0.gguf` for the ~2B) that `fetch_base_gguf.sh` put in `models/base/`; the same file serves Q8_0 and Q4_K_M. Use a distinct `--config` name, `--model-label` (`base-256m`, `base-500m`, `base-2b`) and `--quant` for each. If the ~2B model is too slow for the whole set on the Pi, run its Pi bench on a sample and its accuracy on the laptop at the same quantisation.
3. **GPU model [laptop].** Serve the 7B on 8081, then
   `GPU_LLM_BASE_URL=http://localhost:8081/v1 edgewatch eval --config gpu-7b-crop-single --model-label gpu-7b --quant Q4_K_M --input crop --tier gpu`
   (use the quant of the file you actually serve). The URL must be local so the report's local-host rule applies to these rows.
4. **FP16 500M baseline [laptop].** Serve the f16 base 500M on 8081, then
   `GPU_LLM_BASE_URL=http://localhost:8081/v1 edgewatch eval --config base-500m-fp16-crop-single --model-label base-500m --quant F16 --input crop --tier gpu`.
   Repeat for a fine-tuned fold's f16 file if you want the same comparison per fold (add `--fold`/`--trained-fold`).

### F. Pi benchmarks [Pi]

For each model size and quantisation that you served in E, with a local server on 8080 (the report puts a number in a Pi column only for an aarch64 host and a local server):

```
edgewatch bench --crops data/work/candidates/ --n 50 --server-pid $(pgrep -f llama-server | head -1) \
    --model-label ft-500m --quant Q4_K_M --power-w <meter reading> --out runs/bench/ft-500m-Q4_K_M.json
```

`--power-w` is the reading from an inline USB-C power meter during the run. Leave it out if you have no meter: power is then "not measured". Check that `--server-pid` is the server you are measuring.

### G. End-to-end runs

The live cascade must use the cutoff tuned by cross-validation, so the per-candidate report comes first.

1. **First report (laptop), for the cutoffs.** With every eval in E done, copy the Pi's results back (`rsync -av pi@pi5.local:edge-vlm-monitor/runs/ runs/`), then `edgewatch report --runs runs/ --data data/work --out runs/report.md`. Read the per-fold cutoffs:
   `python -I -c 'import json; print(json.load(open("runs/report.json"))["cascade"]["cv"]["per_fold_cutoffs"])'`
   Fold k's e2e runs use `per_fold_cutoffs[k]` (the key is the fold number as a string), never the median: the median was chosen with fold k's own labels in view. If the report says the CV cutoff is undefined (fewer than 2 folds) there is no tuned cutoff; say which cutoff you used and why.

The held-out clips of fold k are the clips whose scene `folds.json` maps to k. List them:

```
python -I - <<'PY'
import json, sys
from edgewatch.data.gt import load_gt
from edgewatch.data.clips import clip_source
k = 0  # fold
folds = json.load(open("data/work/folds.json"))
seen = set()
for g in load_gt("data/work/gt.csv"):
    if folds[g.scene_id] == k and g.clip_id not in seen:
        seen.add(g.clip_id)
        print(g.dataset, g.clip_id, clip_source(g.dataset, g.clip_id, "data/raw"))
PY
```

(Clips with no ground-truth event are not listed here. Add negative clips by hand if you have them.)

2. **[Pi]** Serve fold k's model on 8080. Start the GPU tier on the laptop (7B on 8081, reachable as `laptop.local`; set `GPU_LLM_BASE_URL` if it is not).
3. For each held-out clip, one directory per clip, because `run.json` is written next to the log. `<c_k>` is `per_fold_cutoffs[k]` from step 1:
   ```
   mkdir -p runs/e2e/fold_<k>__<clip_id>
   edgewatch run --source <source> --clip-id <clip_id> --cutoff <c_k> --trained-fold <k> \
       --log runs/e2e/fold_<k>__<clip_id>/events.jsonl --crops-dir runs/e2e/fold_<k>__<clip_id>/crops
   ```
   `--trained-fold k` checks that the served model name contains `fold_<k>`, as eval does, and `run.json` records `served_models`, `trained_fold`, `model_check` and the cutoff. The report counts an e2e run in its headline only when the served model belongs to the clip's fold; any other run is listed as "fold unverified" and left out. Use `--skip-model-check` only for an aliased server: such a run is recorded as `skipped` and stays "fold unverified".
4. **Edge-only comparison, on every fold.** For each fold, with that fold's model still served, repeat step 3 with `--no-gpu` into `runs/e2e/nogpu_fold_<k>__<clip_id>/` (same `--cutoff` and `--trained-fold`), so edge-only and cascade are scored on the same clips. Order does not matter: the replay builder prefers a run with the GPU tier over an edge-only run of the same clip.
5. Do steps 2 to 4 for every fold, restarting the edge server with that fold's model each time.
6. **Webcam smoke test.** `mkdir -p runs/smoke && edgewatch run --source 0 --clip-id webcam-smoke --log runs/smoke/events.jsonl`. Leave a bag in view and check an alert appears. It is outside `runs/e2e` on purpose.

### H. Report and replay

1. **Copy results back to the laptop.** `edgewatch report` and `replay` must see the Pi runs and the laptop's `runs/eval/gpu-*` and FP16 configs together:
   `rsync -av pi@pi5.local:edge-vlm-monitor/runs/ runs/` (merges `runs/eval`, `runs/bench`, `runs/e2e`; the config and run names above do not collide). Also copy the Pi's `runs/e2e/*/crops` (included in that command) so replay can show crops.
2. **Report again**, now with the e2e runs: `edgewatch report --runs runs/ --data data/work --out runs/report.md [--cascade-edge ft-500m --cascade-gpu gpu-7b]`. Read `runs/report.md`; check the per-run table's `cutoff` column matches `per_fold_cutoffs` and no run is "fold unverified"; look at the skipped-input counts and any "not yet run" cells. Copy the tables you want into this README's results section, with their `n` and CI.
3. Record the video (section I), upload it, then `edgewatch replay --e2e runs/e2e --report runs/report.json --raw data/raw --gt data/work/gt.csv --out replay/site --video-url <url>`.
4. Preview with `python -m http.server -d replay/site`. Check that no footage appears for a dataset whose `redistribution` is not `allowed`. Each build deletes `replay/site/media/` first, so footage from an earlier build never survives a licence change.
5. Publish `replay/site` as a static Hugging Face Space (`sdk: static`, front matter is in `replay/site/README.md`). This uses your own account: create the Space, push the contents of `replay/site/` (without `media/` unless the licences allow it), and check the page loads. Put the Space URL in this README.

### I. Real-hardware video

Pi with a camera, the laptop GPU tier on the LAN. `edgewatch run --source 0 --clip-id demo-pi --log runs/demo/events.jsonl` (create `runs/demo` first). Record the screen or camera view showing:
1. a bag left in view and an alert decided by the Pi alone (`edge`);
2. a harder case that is escalated (`escalated`);
3. the laptop unplugged (or its server stopped) and a new alert arriving as `unverified` within the escalation timeout.

Upload the video, pass the link to `edgewatch replay --video-url`, and put it here. Then replace the demo GIF line at the top with a GIF cut from this video.

## Results

Not yet run. There are no numbers here by design.

| What | Status |
|---|---|
| Per-event accuracy (end to end), with n and 95% CI | not yet run |
| Per-candidate accuracy: base vs fine-tuned vs GPU vs cascade | not yet run |
| Watcher recall | not yet run |
| Cascade: share escalated, accuracy vs cutoff, alert latency with and without escalation | not yet run |
| Pi latency, peak RAM | not yet run |
| Pi power | not measured |
| Ablations: crop vs full, single vs tiled, quantisation, model size | not yet run |
| Real-hardware video | not yet recorded |

When the runs exist, the tables come from `runs/report.md`, and each states its count and a 95% confidence interval.

### Small test set

The datasets are public and small, and no staged recordings were made. After a split by scene, each held-out side holds few abandonment events. Accuracy figures therefore carry wide confidence intervals and should be read as indicative, not as a benchmark. Every figure is reported with its count `n` and a 95% CI. The cascade cutoff is tuned by cross-validation across scenes, not on one fixed validation split.

## Trade-offs

- **Context crop vs full frame.** A full frame shrunk to the model's input size loses detail on a small object. A crop with a margin keeps the object sharp and still shows nearby people, and needs fewer image tokens. The cost is that the crop only works as well as the watcher's box, and it drops far-away context. Both are ablation rows.
- **Tiling vs batching.** On a CPU, classic batching gains little. Tiling several crops into one image shares one prompt and one image encode, so it saves per-call overhead. The cost is a lower resolution per crop and a model that must report per cell, so one confused cell can affect the rest.
- **Quantisation.** A 4-bit model is smaller and faster on the Pi and fits in memory next to the server. It loses some accuracy against 8-bit and f16, which matters most for the small models. The quality-vs-speed chart shows the trade for each quantisation level.
- **Model size.** A 256M model is the fastest and the weakest, a ~2B model is the most accurate and slow on a Pi CPU. One size (500M) is fine-tuned. The others are compared as base models.
- **Cascade cutoff.** A high cutoff sends more candidates to the GPU. That raises accuracy and network use, and adds latency and dependence on the laptop. A low cutoff keeps more on the Pi and trusts a small, over-confident model more. The cutoff is tuned by cross-validation across scenes.
- **Fail towards alerting.** A missed abandoned bag costs more than a false alert, so every failure path ends in an alert: unknown confidence escalates, a down or slow GPU gives an `unverified` alert, a full queue gives an `overflow` alert, and an edge error gives an `unverified` alert. The price is more false alarms when the system is degraded. These are marked, so they can be counted separately.

## Datasets, licences, attribution

| Dataset | Source | Redistribution (`data/LICENSES.yaml`) |
|---|---|---|
| PETS 2006 | http://www.cvg.reading.ac.uk/PETS2006/data.html | unknown |
| ABODA | https://github.com/kevinlin311tw/ABODA | unknown |
| CDnet 2014 (intermittent object motion) | http://changedetection.net/ | unknown |
| AVSS 2007 i-LIDS AB (optional) | https://webspace.eecs.qmul.ac.uk/andrea/avss2007_d.html | unknown |

Cite each dataset as its own page requests:
- PETS 2006: http://www.cvg.reading.ac.uk/PETS2006/data.html
- ABODA: https://github.com/kevinlin311tw/ABODA
- CDnet 2014: http://changedetection.net/
- AVSS 2007 i-LIDS AB (Home Office licence required): https://webspace.eecs.qmul.ac.uk/andrea/avss2007_d.html

**Licence status: every dataset is `unknown`, and `unknown` is treated as forbidden.** Until the terms are checked and recorded, no dataset footage is redistributed: the replay page shows numbers only. Raw footage, crops, weights and GGUF files are never committed.

Person detector: YOLOX-Nano (ONNX), Megvii, [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX). Fetched by `scripts/fetch_person_model.sh`, not stored in the repo.

Base VLMs: SmolVLM (Hugging Face) via the ggml-org GGUF builds; the 7B-class GPU model is Qwen2.5-VL. Check their licences before reuse.

**The fine-tuned model is private and is not published.** There is no upload step anywhere in this repo. Only the method, the code and the results are public. This avoids publishing weights trained on footage whose terms are unverified.

## Known limitations

- **Dataset formats are assumed.** The PETS 2006, ABODA and CDnet adapters were written from the published descriptions, because the sites were unreachable. They have only been tested on hand-made fixtures that mirror those assumptions. They must be verified against the real downloads (section B). ABODA may have no per-video annotation file at all. CDnet has no event times, so its times and boxes are derived and `assumed_fps` (30 fps). Rows with `assumed_fps` times are flagged.
- **Hardware verification is deferred.** The Pi setup, the llama.cpp builds, the base Q4_K_M conversion, the HF vs llama.cpp preprocessing check, the fine-tuning, all evals, the Pi benchmarks, the end-to-end runs, the report, the replay publish and the video have not been run. This repo ships the code, offline tests and the checklist above.
- **Small test set** (see above).
- ABODA scene grouping is a manual file; with the default one-scene-per-video, scenes can leak across folds.
- The folds are not stratified by dataset.
- The host in an eval run is the client host. The report only puts numbers in a Pi column for an aarch64 host with a local server.
- Fine-tuned predictions on a clip always come from the model whose fold held that scene out. A mismatched server is rejected unless `--skip-model-check` is passed.
- **PETS 2006 scene = scenario**, so all views of one scenario share a fold. All PETS 2006 scenarios were filmed in the same station, so the scene split does not separate locations for this dataset.
- **Live `run` tiles by default, but the SFT data has only single-crop rows.** The fine-tuned model never saw a tiled grid in training. The single vs tiled ablation measures what that costs; use `--no-tile` if it costs too much.
- **The GPU per-candidate eval runs without the edge hint, while live escalation sends it.** The `gpu-7b` eval row and the cascade sweep built from it therefore measure the GPU tier without the hint the live cascade gives it.
