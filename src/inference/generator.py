"""Inference execution with batch generation, timing, and benchmarking.

Orchestrates the full inference pipeline: tokenization, optional KV cache
offloading, generation with timing hooks, and performance logging.
"""

import logging
import os
from typing import Optional

import torch
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from accelerate import init_empty_weights
from transformers import (
    OPTForCausalLM,
    BloomForCausalLM,
    LlamaForCausalLM,
    AutoModelForCausalLM,
)

from src.models.loader import get_model_config, get_tokenizer, get_ds_model
from src.utils.memory import meta_to_cpu, model_bytes, cache_bytes, hidden_bytes
from src.utils.timing import timers
from src.utils.hooks import add_model_hooks, remove_model_hooks
from src.utils.benchmark import write_benchmark_log, get_filename

logger = logging.getLogger(__name__)


def run_generation(
    model_name: str,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    cpu_offload: bool,
    disk_offload: bool,
    offload_dir: str,
    num_nodes: int,
    num_gpus_per_node: int,
    dummy: bool,
    output_file: str,
    verbose: int,
    kv_offload: bool,
    quant_bits: int,
    quant_group_size: int,
    pin_kv_cache: bool,
    async_kv_offload: bool,
    loops: int,
    pin_memory: bool = False,
    use_gds: bool = False,
    local_rank: int = 0,
) -> None:
    """Run batch text generation with ZeRO-Inference and log performance.

    This is the main entry point for the inference workflow. It:
    1. Loads the tokenizer and model configuration
    2. Optionally creates dummy weights for benchmarking
    3. Loads the model with DeepSpeed ZeRO-3
    4. Runs generation loops with timing instrumentation
    5. Computes and logs throughput/latency metrics

    Args:
        model_name: HuggingFace model name or path.
        batch_size: Total batch size across all GPUs.
        prompt_len: Length of input prompts in tokens.
        gen_len: Number of tokens to generate.
        cpu_offload: Enable CPU offloading of model weights.
        disk_offload: Enable NVMe offloading of model weights.
        offload_dir: Directory for NVMe/dummy weight storage.
        num_nodes: Number of compute nodes.
        num_gpus_per_node: Number of GPUs per node.
        dummy: Use dummy weights for benchmarking.
        output_file: Log file path, or "auto" for auto-generated name.
        verbose: Verbosity level (0=quiet, 1=summary, 2=full output).
        kv_offload: Enable KV cache CPU offloading.
        quant_bits: Weight quantization bits (4, 8, or 16).
        quant_group_size: Quantization group size.
        pin_kv_cache: Pin KV cache in CPU memory.
        async_kv_offload: Use non-blocking copies for KV offloading.
        loops: Number of benchmark iterations.
        pin_memory: Pin CPU memory for weight offloading.
        use_gds: Use NVIDIA GPU DirectStorage.
        local_rank: Local process rank for distributed inference.
    """
    config = get_model_config(model_name)
    tokenizer = get_tokenizer(model_name, config)

    # Optionally create dummy weights for benchmarking
    dummy_weights = None
    if dummy:
        filename = os.path.join(
            offload_dir, f"{model_name.replace('/', '-')}-hf-weights/"
        )
        if not os.path.exists(filename):
            logger.info("Creating dummy weights at %s", filename)
            with init_empty_weights():
                if config.model_type == "opt":
                    model = OPTForCausalLM(config)
                elif config.model_type in ["bloom", "bloom-7b1"]:
                    model = BloomForCausalLM(config)
                elif config.model_type == "llama":
                    model = LlamaForCausalLM(config)
                elif config.model_type == "mixtral":
                    model = AutoModelForCausalLM(config)
                else:
                    raise ValueError(f"Unexpected model type: {config.model_type}")
            model.save_pretrained(
                filename,
                state_dict=meta_to_cpu(model.state_dict(), torch.float16),
            )
        dummy_weights = filename

    # Load model with DeepSpeed ZeRO-3
    logger.info("Loading model with DeepSpeed ZeRO-3")
    with torch.no_grad():
        model = get_ds_model(
            model_name,
            cpu_offload,
            disk_offload,
            offload_dir,
            dummy_weights,
            quant_bits,
            quant_group_size,
            pin_memory=pin_memory,
            use_gds=use_gds,
        )

    # Prepare input prompts
    prompts = ["Paris is the capital city of"] * (batch_size // dist.get_world_size())

    def _batch_encode(prompts):
        input_tokens = tokenizer.batch_encode_plus(
            prompts,
            return_tensors="pt",
            padding="max_length",
            max_length=prompt_len,
        )
        for t in input_tokens:
            if torch.is_tensor(input_tokens[t]):
                input_tokens[t] = input_tokens[t].to(torch.cuda.current_device())
        return input_tokens

    input_tokens = _batch_encode(prompts)

    # Enable KV cache offloading if requested
    if kv_offload:
        model.set_kv_cache_offload(True, gen_len, pin_kv_cache, async_kv_offload)

    # Add timing hooks for prefill measurement
    add_model_hooks(model)

    def set_model_stage(model, stage):
        model.stage = stage

    # Run benchmark loops
    logger.info(
        "Starting benchmark: prompt_len=%d, gen_len=%d, batch_size=%d, loops=%d",
        prompt_len, gen_len, batch_size, loops,
    )

    generate_kwargs = dict(max_new_tokens=gen_len, do_sample=False)
    prefill_timings = []
    timer = timers("generate-forward")

    for i in range(loops):
        timer.start(sync_func=get_accelerator().synchronize)
        with torch.no_grad():
            set_model_stage(model, "prefill")
            output_ids = model.generate(**input_tokens, **generate_kwargs)
            prefill_timings.append(model.__duration__)
        timer.stop(sync_func=get_accelerator().synchronize)

    costs = timers("generate-forward").costs

    # Only rank 0 logs results
    if local_rank != 0:
        return

    # Compute metrics from the last iteration
    total_latency = costs[-1]
    prefill_latency = prefill_timings[-1]
    remove_model_hooks(model)

    prefill_throughput = batch_size * prompt_len / prefill_latency
    decode_latency = total_latency - prefill_latency
    decode_throughput = batch_size * (gen_len - 1) / max(decode_latency, 1e-10)
    num_generated_tokens = batch_size * gen_len
    total_throughput = num_generated_tokens / total_latency
    gpu_peak_mem = get_accelerator().max_memory_allocated(torch.device("cuda"))

    # Show generated text if verbose
    if verbose >= 2:
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        show_str = "Outputs:\n" + 70 * "-" + "\n"
        for i in [0, (len(outputs) - 1) // 2, len(outputs) - 1]:
            show_str += f"{i}: {outputs[i]}\n"
            show_str += 70 * "-" + "\n"
        print(show_str)

    # Determine output filename
    if output_file == "auto":
        filename = (
            get_filename(
                model_name, batch_size, prompt_len, gen_len,
                cpu_offload, disk_offload, num_nodes, num_gpus_per_node,
                kv_offload, quant_bits != 16,
            )
            + ".log"
        )
    else:
        filename = output_file

    # Write benchmark results
    _cache_size = cache_bytes(config, batch_size, prompt_len + gen_len)
    _hidden_size = hidden_bytes(config, batch_size, prompt_len + gen_len)
    log_str = write_benchmark_log(
        filename,
        model_bytes(config),
        _cache_size,
        _hidden_size,
        gpu_peak_mem,
        prefill_latency,
        prefill_throughput,
        decode_latency,
        decode_throughput,
        total_latency,
        total_throughput,
    )
    if verbose >= 1:
        print(log_str)

    logger.info("Generation complete. Results written to %s", filename)
