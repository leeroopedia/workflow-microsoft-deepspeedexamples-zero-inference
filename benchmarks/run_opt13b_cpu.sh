#!/bin/bash
# Benchmark: OPT-13B with CPU offloading on a single GPU.
# Suitable for GPUs with < 26GB VRAM.

set -euo pipefail

MODEL_NAME="facebook/opt-13b"
BATCH_SIZE=8
PROMPT_LEN=512
GEN_LEN=32

echo "=== OPT-13B: CPU offload ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size ${BATCH_SIZE} \
    --prompt-len ${PROMPT_LEN} \
    --gen-len ${GEN_LEN} \
    --cpu-offload

echo ""
echo "=== OPT-13B: CPU offload + 4-bit quantization ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size 16 \
    --prompt-len ${PROMPT_LEN} \
    --gen-len ${GEN_LEN} \
    --cpu-offload \
    --quant_bits 4

echo ""
echo "=== OPT-13B: CPU offload + KV cache offload ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --model ${MODEL_NAME} \
    --batch-size ${BATCH_SIZE} \
    --prompt-len ${PROMPT_LEN} \
    --gen-len ${GEN_LEN} \
    --cpu-offload \
    --kv-offload
