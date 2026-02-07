# ZeRO-Inference: Large Model Inference with Memory Offloading

> Run inference on 175B+ parameter language models using a single GPU by leveraging DeepSpeed ZeRO Stage 3 with CPU/NVMe offloading and 4-bit weight quantization.

## Overview

### What is this?

ZeRO-Inference lets you run text generation with massive language models (like BLOOM-176B, OPT-175B, or LLaMA-2-70B) on hardware that would normally be far too limited. It partitions model weights across GPU, CPU memory, and NVMe storage, loading only what's needed for each computation step.

### Why use this?

Large language models often require hundreds of gigabytes of memory — far more than a single GPU can hold. Without ZeRO-Inference, you'd need either a multi-GPU cluster with enough aggregate HBM, or a specialized inference framework that requires rewriting your model code. ZeRO-Inference works with standard HuggingFace models and requires no model code changes for weight offloading and quantization.

### When to use this?

This workflow is designed for **throughput-oriented batch inference** where you have limited GPU resources but need to run very large models. It is appropriate when:

- Your model exceeds available GPU memory (e.g., a 70B model on a 48GB GPU)
- You need batch generation throughput rather than single-request latency
- You want to use standard HuggingFace model implementations without modification
- You're benchmarking or evaluating large models on accessible hardware

**Example use cases:**
- Running BLOOM-176B inference on a single NVIDIA A6000 (48GB)
- Batch text generation with LLaMA-2-70B for evaluation purposes
- Benchmarking inference throughput across different offloading and quantization configurations
- Prototyping with large models before deploying to production infrastructure

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on A6000 48GB)
- DeepSpeed >= 0.10.3
- Sufficient CPU memory for the model you want to run (e.g., ~140GB for a 70B model with CPU offloading)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-deepspeedexamples-zero-inference.git
cd workflow-microsoft-deepspeedexamples-zero-inference
pip install -r requirements.txt
```

For KV cache offloading support, install the custom Transformers fork:
```bash
pip install git+https://github.com/tjruwase/transformers@kvcache-offload-cpu
```

### Basic Usage

Run OPT-1.3B with CPU offloading (fits on most GPUs):
```bash
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model facebook/opt-1.3b \
    --batch-size 1 \
    --cpu-offload
```

Run OPT-13B with 4-bit quantization and CPU offloading:
```bash
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model facebook/opt-13b \
    --batch-size 16 \
    --prompt-len 512 \
    --gen-len 32 \
    --cpu-offload \
    --quant_bits 4
```

---

## Project Structure

```
workflow-microsoft-deepspeedexamples-zero-inference/
├── README.md
├── requirements.txt
├── config/                          # DeepSpeed configuration templates
│   ├── ds_config_zero3_cpu.json     # ZeRO-3 with CPU offloading
│   ├── ds_config_zero3_nvme.json    # ZeRO-3 with NVMe offloading
│   └── ds_config_zero3_quant.json   # ZeRO-3 with 4-bit quantization
├── src/                             # Core implementation
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py                # Model config, tokenizer, DeepSpeed init
│   ├── inference/
│   │   ├── __init__.py
│   │   └── generator.py             # Generation loop with benchmarking
│   └── utils/
│       ├── __init__.py
│       ├── memory.py                # Memory estimation (model, cache, hidden)
│       ├── timing.py                # GPU-synchronized timers
│       ├── hooks.py                 # Forward hooks for prefill measurement
│       ├── benchmark.py             # Benchmark logging and filename gen
│       └── quantization.py          # Weight quantization config builder
├── scripts/
│   └── run_inference.py             # Main entry point (CLI)
├── benchmarks/                      # Pre-configured benchmark scripts
│   ├── run_opt13b_cpu.sh            # OPT-13B on CPU offload
│   ├── run_bloom176b_nvme.sh        # BLOOM-176B on NVMe offload
│   └── run_llama2_70b_cpu.sh        # LLaMA-2-70B on CPU offload
└── .gitignore
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the inference pipeline: model loading (`src/models/`), generation execution (`src/inference/`), and supporting utilities (`src/utils/`). Configuration templates live in `config/` for reference, while `benchmarks/` contains ready-to-run scripts for reproducing published results. The entry point in `scripts/` provides a clean CLI interface.

---

## Configuration

The inference pipeline is configured entirely through CLI arguments. Reference DeepSpeed JSON configs are provided in `config/` for documentation purposes — the script builds the config programmatically based on your CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model name or path | `facebook/opt-1.3b` |
| `--batch-size` | Total batch size across GPUs | `1` |
| `--prompt-len` | Input prompt length in tokens | `512` |
| `--gen-len` | Number of tokens to generate | `32` |
| `--cpu-offload` | Offload model weights to CPU memory | `false` |
| `--disk-offload` | Offload model weights to NVMe storage | `false` |
| `--offload-dir` | Directory for NVMe/disk offloading | `~/offload_dir` |
| `--quant_bits` | Weight quantization bits (4, 8, or 16) | `16` (no quantization) |
| `--quant_group_size` | Quantization group size | `64` |
| `--kv-offload` | Offload KV cache to CPU memory | `false` |
| `--pin-memory` | Pin CPU memory for faster transfers (0/1) | `0` |
| `--pin_kv_cache` | Pin KV cache in CPU memory | `false` |
| `--async_kv_offload` | Non-blocking KV cache copy | `false` |
| `--dummy` | Use dummy weights (for benchmarking) | `false` |
| `--loops` | Number of benchmark iterations | `3` |
| `--verbose` | Verbosity (0=quiet, 1=summary, 2=full) | `2` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Choose your offloading strategy:**

| Strategy | Flag | When to use |
|----------|------|-------------|
| CPU offload | `--cpu-offload` | Model fits in CPU RAM but not GPU |
| NVMe offload | `--disk-offload` | Model exceeds CPU RAM |
| Both + quantization | `--cpu-offload --quant_bits 4` | Maximum memory savings |

**2. Select quantization (optional):**

4-bit quantization reduces memory by ~4x and reduces PCIe transfer volume:
```bash
--quant_bits 4 --quant_group_size 64
```

**3. Enable KV cache offloading (optional):**

For large batch sizes, KV cache can dominate memory. Offload it to CPU:
```bash
--kv-offload --pin_kv_cache --async_kv_offload
```

> Note: KV cache offloading requires the [custom Transformers fork](https://github.com/tjruwase/transformers/tree/kvcache-offload-cpu).

**4. Run the inference:**
```bash
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model meta-llama/Llama-2-70b-hf \
    --batch-size 96 \
    --cpu-offload \
    --quant_bits 4 \
    --kv-offload
```

### Supported Model Families

| Model Family | Example | Notes |
|-------------|---------|-------|
| OPT | `facebook/opt-13b`, `facebook/opt-66b` | Includes 175B via config override |
| BLOOM | `bigscience/bloom-7b1`, `bigscience/bloom` | Full 176B supported |
| LLaMA 2 | `meta-llama/Llama-2-7b-hf`, `meta-llama/Llama-2-70b-hf` | Requires HF access token |
| Mixtral | `mistralai/Mixtral-8x7B-v0.1` | MoE architecture |

### Performance Tuning Tips

- **Pinned memory:** Using `--pin-memory 1` speeds up CPU-GPU transfers but reduces the maximum achievable batch size (pinned memory is limited). Test both with and without.
- **Batch size sweep:** Optimal throughput is not always at the maximum batch size. When CPU memory is under pressure, performance can degrade. Sweep batch sizes to find the optimum.
- **NVMe selection:** For disk offloading, faster NVMe drives (5000+ MB/s sequential read) yield better throughput.

---

## Performance Highlights

Benchmarked on a single NVIDIA A6000 GPU (48GB) with 252GB CPU memory, prompt length 512, generation length 32:

| Model | Configuration | Throughput (tokens/s) |
|-------|--------------|----------------------|
| OPT-30B | CPU offload + 4-bit quant | 22.74 |
| OPT-66B | CPU offload + quant + KV offload | 8.08 |
| OPT-175B | CPU offload + quant + KV offload | 2.26 |
| BLOOM-176B | CPU offload + quant + KV offload | 1.33 |
| LLaMA-2-70B | CPU offload | 24.05 |

---

## References

- [DeepSpeed ZeRO-Inference Blog](https://www.deepspeed.ai/2022/09/09/zero-inference.html)
- [DeepSpeed ZeRO-Inference Paper](https://arxiv.org/abs/2207.00032)
- [Microsoft DeepSpeedExamples Repository](https://github.com/microsoft/DeepSpeedExamples)
- [FlexGen: High-Throughput Generative Inference](https://arxiv.org/abs/2303.06865)

---

## License

This project is based on code from [Microsoft DeepSpeedExamples](https://github.com/microsoft/DeepSpeedExamples), licensed under the Apache License 2.0.
