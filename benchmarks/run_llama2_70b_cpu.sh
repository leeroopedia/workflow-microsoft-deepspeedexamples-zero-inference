#!/bin/bash
# Benchmark: LLaMA-2-70B with CPU offloading on a single GPU.
# Requires: ~140GB CPU memory.

set -euo pipefail

MODEL_NAME="meta-llama/Llama-2-70b-hf"
QB=4

echo "=== LLaMA-2-70B: CPU offload (bs=64) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size 64 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 1

echo ""
echo "=== LLaMA-2-70B: CPU offload + 4-bit quantization (bs=96) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size 96 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 1 \
    --quant_bits ${QB}

echo ""
echo "=== LLaMA-2-70B: CPU offload + KV offload (bs=96) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size 96 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 0 \
    --kv-offload

echo ""
echo "=== LLaMA-2-70B: CPU offload + quant + KV offload (bs=200) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size 200 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 0 \
    --kv-offload \
    --quant_bits ${QB}
