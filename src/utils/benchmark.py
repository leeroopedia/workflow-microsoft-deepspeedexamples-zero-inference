"""Benchmark logging and filename generation for performance measurement."""

from src.utils.memory import GB


def write_benchmark_log(
    filename: str,
    model_size: int,
    cache_size: int,
    hidden_size: int,
    gpu_peak_mem: int,
    prefill_latency: float,
    prefill_throughput: float,
    decode_latency: float,
    decode_throughput: float,
    total_latency: float,
    total_throughput: float,
) -> str:
    """Write benchmark results to a log file and return a summary string.

    Args:
        filename: Path to the output log file (results are appended).
        model_size: Model size in bytes.
        cache_size: KV cache size in bytes.
        hidden_size: Hidden state size in bytes.
        gpu_peak_mem: Peak GPU memory in bytes.
        prefill_latency: Time for the prefill phase in seconds.
        prefill_throughput: Prefill throughput in tokens/second.
        decode_latency: Time for the decode phase in seconds.
        decode_throughput: Decode throughput in tokens/second.
        total_latency: Total generation time in seconds.
        total_throughput: Total throughput in tokens/second.

    Returns:
        Formatted log string with all metrics.
    """
    log_str = (
        f"model size: {model_size/GB:.3f} GB\t"
        f"cache size: {cache_size/GB:.3f} GB\t"
        f"hidden size (p): {hidden_size/GB:.3f} GB\n"
        f"peak gpu mem: {gpu_peak_mem / GB:.3f} GB\t"
        f"prefill latency: {prefill_latency:.3f} s\t"
        f"prefill throughput: {prefill_throughput:.3f} token/s\n"
        f"decode latency: {decode_latency:.3f} s\t"
        f"decode throughput: {decode_throughput:.3f} token/s\n"
        f"total latency: {total_latency:.3f} s\t"
        f"total throughput: {total_throughput:.3f} token/s"
    )
    with open(filename, "a") as fout:
        fout.write(log_str + "\n")

    return log_str


def get_filename(
    model_name: str,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    cpu_offload: bool,
    disk_offload: bool,
    num_nodes: int,
    num_gpus_per_node: int,
    kv_offload: bool,
    weight_quantize: bool,
) -> str:
    """Generate a descriptive benchmark log filename.

    Args:
        model_name: HuggingFace model name (e.g., "facebook/opt-13b").
        batch_size: Batch size used for inference.
        prompt_len: Input prompt length in tokens.
        gen_len: Number of tokens to generate.
        cpu_offload: Whether CPU offloading was enabled.
        disk_offload: Whether disk/NVMe offloading was enabled.
        num_nodes: Number of compute nodes.
        num_gpus_per_node: GPUs per node.
        kv_offload: Whether KV cache offloading was enabled.
        weight_quantize: Whether weight quantization was enabled.

    Returns:
        Filename string (without extension).
    """
    simple_name = model_name.split("/")[-1]
    filename = "ds-"
    filename += f"{simple_name}-bs{batch_size}-prompt{prompt_len}-gen{gen_len}-"
    filename += f"n{num_nodes}x{num_gpus_per_node}-"
    if cpu_offload:
        filename += "cpu"
    elif disk_offload:
        filename += "disk"
    else:
        filename += "gpu"
    if kv_offload:
        filename += "-kv_offload"
    if weight_quantize:
        filename += "-w_quant"

    return filename
