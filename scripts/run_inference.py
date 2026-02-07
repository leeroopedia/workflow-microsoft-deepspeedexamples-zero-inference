#!/usr/bin/env python3
"""
Run ZeRO-Inference: large model inference with memory offloading.

Launches text generation on models that exceed GPU memory by leveraging
DeepSpeed ZeRO Stage 3 with CPU/NVMe offloading and optional 4-bit
weight quantization.

Usage:
    deepspeed --num_gpus 1 scripts/run_inference.py --model facebook/opt-1.3b --cpu-offload
    deepspeed --num_gpus 1 scripts/run_inference.py --model facebook/opt-13b --cpu-offload --quant_bits 4
    deepspeed --num_gpus 1 scripts/run_inference.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import deepspeed
from deepspeed.accelerator import get_accelerator
import deepspeed.comm as dist
from packaging import version

from src.inference.generator import run_generation

assert version.parse(deepspeed.__version__) >= version.parse("0.10.3"), (
    "ZeRO-Inference with weight quantization and kv cache offloading is "
    "available only in DeepSpeed 0.10.3+, please upgrade DeepSpeed"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model options
    parser.add_argument(
        "--model", type=str, default="facebook/opt-1.3b",
        help="HuggingFace model name or path (supports OPT, BLOOM, LLaMA, Mixtral)",
    )
    parser.add_argument(
        "--dummy", action="store_true",
        help="Use dummy weights for benchmark purposes",
    )

    # Generation options
    parser.add_argument("--batch-size", type=int, default=1, help="Total batch size")
    parser.add_argument("--prompt-len", type=int, default=512, help="Prompt length in tokens")
    parser.add_argument("--gen-len", type=int, default=32, help="Number of tokens to generate")
    parser.add_argument("--loops", type=int, default=3, help="Number of benchmark iterations")

    # Offloading options
    parser.add_argument("--cpu-offload", action="store_true", help="Offload model weights to CPU")
    parser.add_argument("--disk-offload", action="store_true", help="Offload model weights to NVMe")
    parser.add_argument(
        "--offload-dir", type=str, default="~/offload_dir",
        help="Directory for NVMe offloading",
    )
    parser.add_argument(
        "--pin-memory", type=int, default=0,
        help="Pin CPU memory for faster transfers (0 or 1)",
    )

    # KV cache options
    parser.add_argument("--kv-offload", action="store_true", help="Offload KV cache to CPU")
    parser.add_argument("--pin_kv_cache", action="store_true", help="Pin KV cache in CPU memory")
    parser.add_argument(
        "--async_kv_offload", action="store_true",
        help="Use non-blocking copy for KV cache offloading",
    )

    # Quantization options
    parser.add_argument(
        "--quant_bits", type=int, default=16,
        help="Weight quantization bits (4, 8, or 16 for no quantization)",
    )
    parser.add_argument(
        "--quant_group_size", type=int, default=64,
        help="Quantization group size",
    )

    # Output options
    parser.add_argument("--log-file", type=str, default="auto", help="Log file path")
    parser.add_argument(
        "--verbose", type=int, default=2,
        help="Verbosity level (0=quiet, 1=summary, 2=full output)",
    )

    # Advanced options
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for distributed")
    parser.add_argument(
        "--use_gds", action="store_true",
        help="Use NVIDIA GPU DirectStorage for NVMe transfers",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    deepspeed.init_distributed()
    num_gpus_per_node = get_accelerator().device_count()
    num_nodes = dist.get_world_size() // num_gpus_per_node

    logger.info(
        "Starting ZeRO-Inference: model=%s, batch_size=%d, "
        "cpu_offload=%s, disk_offload=%s, quant_bits=%d",
        args.model, args.batch_size,
        args.cpu_offload, args.disk_offload, args.quant_bits,
    )

    run_generation(
        model_name=args.model,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        cpu_offload=args.cpu_offload,
        disk_offload=args.disk_offload,
        offload_dir=os.path.abspath(os.path.expanduser(args.offload_dir)),
        num_nodes=num_nodes,
        num_gpus_per_node=num_gpus_per_node,
        dummy=args.dummy,
        output_file=args.log_file,
        verbose=args.verbose,
        kv_offload=args.kv_offload,
        quant_bits=args.quant_bits,
        quant_group_size=args.quant_group_size,
        pin_kv_cache=args.pin_kv_cache,
        async_kv_offload=args.async_kv_offload,
        loops=args.loops,
        pin_memory=bool(args.pin_memory),
        use_gds=args.use_gds,
        local_rank=args.local_rank,
    )


if __name__ == "__main__":
    main()
