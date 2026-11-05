# 3. On-Device Vision-Language Model

> Edge AI · Quantization — **Status: Planned** · Priority track

Quantize and deploy a small VLM (Qwen-VL / SmolVLM class) on a Jetson or Raspberry Pi to answer questions about live camera footage, with latency, memory, power and accuracy benchmarks against the full-precision baseline.

## Goals

- Fine-tune a small VLM for one target domain (e.g. workplace safety, retail shelves, or lab equipment).
- Run it fully on-device with no cloud calls.
- Answer natural-language questions about a live camera stream at usable latency.
- Publish an honest accuracy-vs-efficiency comparison across precisions and runtimes.

## Architecture outline

```mermaid
flowchart LR
    subgraph Training [Workstation / cloud GPU]
        D[(Domain dataset)] --> FT[QLoRA fine-tune]
        B[Base VLM] --> FT
        FT --> M[Merged FP16 model]
        M --> QZ[Quantize + convert<br/>GGUF / TensorRT / ONNX]
    end

    subgraph Device [Jetson Orin / Raspberry Pi 5]
        CAM[Camera] --> FS[Frame sampler<br/>+ preprocess]
        FS --> RT[Inference runtime<br/>llama.cpp / TensorRT-LLM / ORT]
        Q[User question] --> RT
        RT --> A[Answer + latency]
        MON[Telemetry: latency, RAM, power] --- RT
    end

    QZ --> RT
    A --> UI[Local web UI]
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Dataset** | Domain images + Q/A pairs (curated public data + synthetic captions), with a held-out test split. |
| **QLoRA fine-tune** | LoRA adapters on a 4-bit base; merge to FP16 for conversion. |
| **Conversion** | Export to GGUF (Q4_K_M, Q5_K_M, Q8_0) for llama.cpp; ONNX / TensorRT for Jetson. |
| **Frame sampler** | Picks frames on question or on scene change; resizes to model resolution. |
| **Inference runtime** | Swappable backends behind one interface so benchmarks compare like for like. |
| **Telemetry** | Time-to-first-token, tokens/s, peak RAM, power draw (tegrastats / USB power meter). |
| **Local UI** | Live video, question box, answer, and live metrics. |

## Planned structure

```
03-on-device-vlm/
├── data/               # dataset scripts (no raw data committed)
├── training/           # QLoRA config + scripts
├── export/             # GGUF / ONNX / TensorRT conversion
├── device/
│   ├── capture.py      # camera + frame sampling
│   ├── runtime/        # backend adapters
│   └── app.py          # local web UI
├── bench/              # benchmark harness + results
└── docs/
```

## Tech stack

Hugging Face Transformers · PEFT / bitsandbytes · llama.cpp · ONNX Runtime · TensorRT(-LLM) · OpenCV · FastAPI or Gradio for the local UI.

## Evaluation plan

Benchmark matrix: **{FP16 baseline, Q8, Q5, Q4} × {runtime} × {device}**.

- Accuracy on the domain test set (exact match / LLM-judge) and a general VQA subset to check regression.
- Time-to-first-token, tokens/s, end-to-end answer latency.
- Peak memory and average power per answer.
- Fine-tuned vs. base model on the domain task.

## Milestones

- [ ] Pick domain, model and device; assemble dataset
- [ ] Baseline accuracy of base model
- [ ] QLoRA fine-tune + eval
- [ ] Conversion to GGUF / ONNX / TensorRT
- [ ] On-device runtime + camera pipeline
- [ ] Benchmark matrix
- [ ] Demo video, write-up

## Key trade-offs to document

- Quantization level vs. accuracy drop.
- Image resolution / visual token count vs. latency.
- llama.cpp portability vs. TensorRT speed on Jetson.
- Frame-sampling strategy vs. responsiveness.

## Definition of done

- [ ] Live demo (Hugging Face Space or small cloud deployment) — plus a recorded on-device video
- [ ] Evaluation results with numbers, not just "it works"
- [ ] README with architecture diagram, demo GIF and trade-offs
- [ ] Blog post write-up, linked from the CV
