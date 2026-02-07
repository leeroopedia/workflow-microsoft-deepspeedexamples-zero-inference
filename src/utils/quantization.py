"""Weight quantization configuration for ZeRO-Inference."""

from typing import Any


def get_quant_config(
    model_config: Any, bits: int = 4, group_size: int = 64
) -> dict:
    """Build a DeepSpeed weight quantization config dict.

    Generates the configuration for on-the-fly quantized initialization,
    where model weights are quantized during `from_pretrained` loading.

    Args:
        model_config: HuggingFace model configuration (unused in current
                      implementation but available for model-specific tuning).
        bits: Number of quantization bits (4 or 8).
        group_size: Number of weights per quantization group.

    Returns:
        DeepSpeed config dict with weight_quantization settings.
    """
    quant_config = {
        "weight_quantization": {
            "quantized_initialization": {
                "num_bits": bits,
                "group_size": group_size,
                "group_dim": 1,
                "symmetric": False,
            }
        }
    }
    return quant_config
