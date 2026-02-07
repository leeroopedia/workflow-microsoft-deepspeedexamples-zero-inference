"""Model configuration and loading with DeepSpeed ZeRO Stage 3.

Handles model configuration retrieval, tokenizer setup, and DeepSpeed
engine initialization with ZeRO-3 offloading and weight quantization.
"""

import gc
import logging
from typing import Optional

import torch
import deepspeed
from deepspeed.accelerator import get_accelerator
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    BloomForCausalLM,
    OPTForCausalLM,
    LlamaForCausalLM,
)
from transformers.integrations.deepspeed import HfDeepSpeedConfig

from src.utils.memory import GB
from src.utils.quantization import get_quant_config

logger = logging.getLogger(__name__)


def get_model_config(model_name: str) -> AutoConfig:
    """Load model configuration, with special handling for OPT-175B.

    OPT-175B is not available on HuggingFace, so we load the OPT-66B
    config and override dimensions to match the 175B architecture.

    Args:
        model_name: HuggingFace model name or path.

    Returns:
        Model configuration object.
    """
    if "175b" in model_name:
        config = AutoConfig.from_pretrained("facebook/opt-66b")
        config.hidden_size = 12288
        config.word_embed_proj_dim = 12288
        config.ffn_dim = 12288 * 4
        config.num_attention_heads = 96
        config.num_hidden_layers = 96
    else:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    if "bloom" in model_name:
        config.model_type = "bloom"

    return config


def get_tokenizer(model_name: str, config: AutoConfig) -> AutoTokenizer:
    """Load tokenizer with appropriate padding configuration.

    For OPT-175B, falls back to the OPT-66B tokenizer since 175B
    is not publicly available.

    Args:
        model_name: HuggingFace model name or path.
        config: Model configuration (used to check model_type).

    Returns:
        Configured tokenizer with left padding and pad_token set.
    """
    if config.model_type == "opt":
        tokenizer = AutoTokenizer.from_pretrained(
            model_name.replace("175b", "66b"),
            padding_side="left",
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_ds_model(
    model_name: str,
    cpu_offload: bool,
    disk_offload: bool,
    offload_dir: str,
    dummy_weights: Optional[str],
    bits: int,
    group_size: int,
    pin_memory: bool = False,
    use_gds: bool = False,
) -> torch.nn.Module:
    """Initialize a model with DeepSpeed ZeRO Stage 3.

    Builds a DeepSpeed configuration with ZeRO-3 optimization, optional
    CPU/NVMe offloading, and optional 4-bit weight quantization. Then
    loads the model and wraps it with the DeepSpeed engine.

    Args:
        model_name: HuggingFace model name or path.
        cpu_offload: Offload model weights to CPU memory.
        disk_offload: Offload model weights to NVMe storage.
        offload_dir: Directory for NVMe offloading.
        dummy_weights: Path to dummy weights for benchmarking, or None.
        bits: Quantization bits (4, 8, or 16 for no quantization).
        group_size: Quantization group size.
        pin_memory: Pin CPU memory for faster transfers.
        use_gds: Use NVIDIA GPU DirectStorage for NVMe transfers.

    Returns:
        DeepSpeed-wrapped model in eval mode.

    Raises:
        ValueError: If the model type is not supported.
    """
    config = get_model_config(model_name)
    hidden_size = config.hidden_size
    deepspeed.init_distributed("nccl")

    if getattr(config, "torch_dtype", None) is None:
        dtype = torch.float16
    else:
        dtype = config.torch_dtype

    # Build DeepSpeed ZeRO-3 config
    ds_config = {
        "fp16": {"enabled": dtype == torch.float16},
        "bf16": {"enabled": dtype == torch.bfloat16},
        "zero_optimization": {
            "stage": 3,
            "stage3_prefetch_bucket_size": 2 * hidden_size * hidden_size,
            "stage3_param_persistence_threshold": hidden_size,
            "stage3_max_live_parameters": 2 * hidden_size * hidden_size,
        },
        "steps_per_print": 2000,
        "train_batch_size": 1,  # Overridden by caller if needed
        "wall_clock_breakdown": False,
    }

    # Optional weight quantization
    if bits == 4:
        quant_config = get_quant_config(config, bits=bits, group_size=group_size)
        ds_config.update(quant_config)

    # CPU offloading
    if cpu_offload:
        ds_config["zero_optimization"]["offload_param"] = dict(
            device="cpu", pin_memory=pin_memory
        )

    # NVMe disk offloading
    if disk_offload:
        if config.model_type == "bloom":
            buffer_count = 3 if use_gds else 5
            buffer_size = 8 * GB if use_gds else 9 * GB
        elif config.model_type == "mixtral":
            buffer_count = 10
            buffer_size = 1 * GB
        else:
            buffer_count = 5
            buffer_size = 2 * GB

        ds_config["zero_optimization"]["offload_param"] = dict(
            device="nvme",
            pin_memory=pin_memory,
            nvme_path=offload_dir,
            buffer_count=buffer_count,
            buffer_size=buffer_size,
        )
        ds_config["aio"] = {
            "block_size": 1048576 * 16,
            "queue_depth": 64,
            "thread_count": 8,
            "use_gds": use_gds,
            "single_submit": False,
            "overlap_events": True,
        }

    # Signal HuggingFace to use DeepSpeed for model initialization
    dschf = HfDeepSpeedConfig(ds_config)

    get_accelerator().empty_cache()
    gc.collect()

    # Load model based on architecture type
    logger.info("Loading model %s with dtype=%s", model_name, dtype)
    model_source = dummy_weights or model_name

    if config.model_type in ["bloom", "bloom-7b1"]:
        model = BloomForCausalLM.from_pretrained(model_source, torch_dtype=dtype)
    elif config.model_type == "opt":
        model = OPTForCausalLM.from_pretrained(model_source, torch_dtype=dtype)
    elif config.model_type == "llama":
        model = LlamaForCausalLM.from_pretrained(model_source, torch_dtype=dtype)
    elif config.model_type == "mixtral":
        model = AutoModelForCausalLM.from_pretrained(model_source, torch_dtype=dtype)
    else:
        raise ValueError(f"Unexpected model type: {config.model_type}")

    model = model.eval()

    # Initialize DeepSpeed engine
    ds_engine = deepspeed.initialize(model=model, config_params=ds_config)[0]
    ds_engine.module.eval()
    model = ds_engine.module

    logger.info("Model loaded successfully. Config: %s", model.config)
    return model
