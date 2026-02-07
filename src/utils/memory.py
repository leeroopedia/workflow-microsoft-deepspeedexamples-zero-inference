"""Memory estimation utilities for model and KV cache sizing."""

import torch
from typing import Any

KB = 1 << 10
MB = 1 << 20
GB = 1 << 30
T = 1e12


def model_bytes(config: Any) -> int:
    """Estimate model size in bytes based on configuration.

    Calculates the memory footprint of a transformer model by summing
    the sizes of self-attention, MLP, layer norm, and embedding parameters.

    Args:
        config: HuggingFace model configuration with hidden_size,
                num_hidden_layers, and vocab_size attributes.

    Returns:
        Estimated model size in bytes (assuming FP16 / 2 bytes per param).
    """
    h = config.hidden_size
    return 2 * (config.num_hidden_layers * (
        # self-attention
        h * (3 * h + 1) + h * (h + 1) +
        # mlp
        h * (4 * h + 1) + h * 4 * (h + 1) +
        # layer norm
        h * 4) +
        # embedding
        config.vocab_size * (h + 1))


def cache_bytes(config: Any, batch_size: int, seq_len: int) -> int:
    """Estimate KV cache size in bytes.

    Args:
        config: HuggingFace model configuration.
        batch_size: Number of sequences in the batch.
        seq_len: Total sequence length (prompt + generated tokens).

    Returns:
        Estimated KV cache size in bytes.
    """
    return 2 * batch_size * seq_len * config.num_hidden_layers * config.hidden_size * 2


def hidden_bytes(config: Any, batch_size: int, seq_len: int) -> int:
    """Estimate hidden state size in bytes.

    Args:
        config: HuggingFace model configuration.
        batch_size: Number of sequences in the batch.
        seq_len: Total sequence length.

    Returns:
        Estimated hidden state size in bytes.
    """
    return batch_size * seq_len * config.hidden_size * 2


def meta_to_cpu(container: Any, dtype: torch.dtype = None) -> Any:
    """Convert meta tensors to CPU tensors (empty, for dummy weight creation).

    Recursively converts meta-device tensors in a nested container
    (tensor, tuple, or dict) to empty CPU tensors.

    Args:
        container: A tensor, tuple of tensors, or dict of tensors.
        dtype: Optional dtype override for the output tensors.

    Returns:
        Container with the same structure but CPU tensors.

    Raises:
        ValueError: If the container type is not supported.
    """
    if isinstance(container, torch.Tensor):
        return torch.empty(*container.shape, dtype=dtype or container.dtype)
    elif isinstance(container, tuple):
        return tuple(meta_to_cpu(x, dtype) for x in container)
    elif isinstance(container, dict):
        return dict((k, meta_to_cpu(v, dtype)) for k, v in container.items())
    else:
        raise ValueError(f"Invalid type: {type(container)}")
