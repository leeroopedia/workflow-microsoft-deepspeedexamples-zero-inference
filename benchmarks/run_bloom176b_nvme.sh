#!/bin/bash
# Benchmark: BLOOM-176B with NVMe offloading on a single GPU.
# Requires: ~350GB disk space, 252GB+ CPU memory recommended.
# Uses dummy weights for benchmarking without downloading the full model.

set -euo pipefail

MODEL_NAME="bigscience/bloom"
OFFLOAD_DIR=/local_nvme/zero_offload
QB=4

mkdir -p ${OFFLOAD_DIR}

echo "=== BLOOM-176B: NVMe offload (bs=8) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --dummy \
    --model ${MODEL_NAME} \
    --batch-size 8 \
    --disk-offload \
    --gen-len 32 \
    --pin-memory 0 \
    --offload-dir ${OFFLOAD_DIR}

echo ""
echo "=== BLOOM-176B: CPU offload + 4-bit quantization (bs=4) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --dummy \
    --model ${MODEL_NAME} \
    --batch-size 4 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 0 \
    --offload-dir ${OFFLOAD_DIR} \
    --quant_bits ${QB}

echo ""
echo "=== BLOOM-176B: CPU offload + quant + KV offload (bs=24) ==="
deepspeed --num_gpus 1 scripts/run_inference.py \
    --dummy \
    --model ${MODEL_NAME} \
    --batch-size 24 \
    --cpu-offload \
    --gen-len 32 \
    --pin-memory 0 \
    --offload-dir ${OFFLOAD_DIR} \
    --quant_bits ${QB} \
    --kv-offload
