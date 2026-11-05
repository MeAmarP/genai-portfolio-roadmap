# 5. Fine-Tune & Align a Small Model End to End

> SFT · DPO · Evaluation — **Status: Planned**

Pick a domain task, generate synthetic data, then run supervised fine-tuning (SFT), then preference optimization (DPO), then evaluate against the base model and a strong API baseline. Publish the model, dataset card and a technical write-up on Hugging Face.

## Goals

- Show the full training lifecycle: data → SFT → preference data → DPO → eval → release.
- Produce a small model (≈1–3B parameters) that measurably beats its base model on the chosen task.
- Quantify how close it gets to a strong API model at a fraction of the inference cost.
- Release reproducible artifacts: configs, data cards, model card, eval scripts.

## Architecture outline

```mermaid
flowchart LR
    T[Task definition<br/>+ rubric] --> SG[Synthetic data generation<br/>teacher LLM]
    SEED[(Seed examples)] --> SG
    SG --> QF[Quality filtering<br/>dedup, judge score, rules]
    QF --> SFTD[(SFT dataset)]
    SFTD --> SFT[SFT: LoRA / full]
    BASE[Base model] --> SFT
    SFT --> M1[SFT model]
    M1 --> SAMP[Sample N responses]
    SAMP --> PREF[Rank: judge / rules<br/>-> chosen / rejected]
    PREF --> PD[(Preference dataset)]
    PD --> DPO[DPO]
    M1 --> DPO
    DPO --> M2[Aligned model]
    BASE --> EV[Eval harness]
    M1 --> EV
    M2 --> EV
    API[API baseline] --> EV
    EV --> R[Results + HF release]
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Task definition** | A narrow, checkable task (e.g. structured extraction from regulatory text, or SQL generation) with a scoring rubric. |
| **Synthetic data generator** | Teacher LLM expands seed examples; diversity prompts by topic and difficulty. |
| **Quality filter** | Dedup (MinHash), schema/format validation, judge scoring, contamination check vs. the test set. |
| **SFT trainer** | TRL `SFTTrainer` with LoRA/QLoRA; tracked hyperparameters. |
| **Preference builder** | Sample several completions from the SFT model; rank via rules + judge into chosen/rejected pairs. |
| **DPO trainer** | TRL `DPOTrainer`; β sweep. |
| **Eval harness** | Task metric on a held-out human-checked test set, plus general benchmarks to check for regression. |
| **Release** | Model card, dataset card, configs and eval results on Hugging Face Hub. |

## Planned structure

```
05-finetune-align-small-model/
├── task/               # task spec, rubric, seed examples, test set
├── data_gen/           # synthetic generation + filtering
├── training/
│   ├── sft/            # SFT configs + script
│   └── dpo/            # preference building + DPO
├── eval/               # harness, metrics, regression benchmarks
├── release/            # model / dataset cards
└── docs/
```

## Tech stack

Hugging Face Transformers · TRL · PEFT · Datasets · Accelerate · Weights & Biases or MLflow · lm-evaluation-harness · vLLM for fast sampling.

## Evaluation plan

| Model | Task score | General benchmark (regression) | Cost / 1k requests |
|-------|------------|-------------------------------|--------------------|
| Base | | | |
| SFT | | | |
| SFT + DPO | | | |
| API baseline | | | |

Plus: win-rate of SFT+DPO vs. SFT (pairwise judge), data ablations (filtered vs. unfiltered synthetic data).

## Milestones

- [ ] Choose task, write rubric and human-checked test set
- [ ] Baseline eval (base model + API)
- [ ] Synthetic data generation + filtering
- [ ] SFT run + eval
- [ ] Preference data + DPO run + eval
- [ ] Ablations and regression checks
- [ ] Hugging Face release + write-up

## Key trade-offs to document

- Synthetic data volume vs. quality filtering.
- LoRA vs. full fine-tuning on limited compute.
- DPO β and the risk of over-optimising toward the judge.
- Licensing of teacher-model outputs and base model.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment)
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
