"""Forward hooks for measuring prefill and decode latency separately."""

import time
import torch.nn as nn


def add_model_hooks(model: nn.Module) -> None:
    """Attach timing hooks to measure prefill latency.

    Registers forward pre-hook and post-hook on the model. During the
    "prefill" stage, the hooks record wall-clock time (with CUDA sync)
    to measure the first-token latency. After prefill completes, the
    stage switches to "decode" and hooks become no-ops.

    Args:
        model: The model to instrument. Must have a `stage` attribute
               set to "prefill" before the first forward pass.
    """
    import torch

    def start_time_hook(module: nn.Module, input) -> None:
        if hasattr(module, "stage") and module.stage == "decode":
            return
        elif hasattr(module, "stage") and module.stage == "prefill":
            torch.cuda.synchronize()
            module.__start_time__ = time.time()

    def end_time_hook(module: nn.Module, input, output) -> None:
        if hasattr(module, "stage") and module.stage == "decode":
            return
        elif hasattr(module, "stage") and module.stage == "prefill":
            torch.cuda.synchronize()
            module.__duration__ = time.time() - module.__start_time__
            module.stage = "decode"

    if not hasattr(model, "__start_time_hook_handle__"):
        model.__start_time_hook_handle__ = model.register_forward_pre_hook(
            start_time_hook,
        )

    if not hasattr(model, "__end_time_hook_handle__"):
        model.__end_time_hook_handle__ = model.register_forward_hook(
            end_time_hook,
        )


def remove_model_hooks(model: nn.Module) -> None:
    """Remove timing hooks and clean up hook-related attributes.

    Args:
        model: The model from which to remove hooks.
    """
    if hasattr(model, "__start_time_hook_handle__"):
        model.__start_time_hook_handle__.remove()
        del model.__start_time_hook_handle__
    if hasattr(model, "__end_time_hook_handle__"):
        model.__end_time_hook_handle__.remove()
        del model.__end_time_hook_handle__
    if hasattr(model, "stage"):
        del model.stage
    if hasattr(model, "__duration__"):
        del model.__duration__
