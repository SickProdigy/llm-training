"""Explicit initialization of FP16 loss scaling before optimizer preparation."""
from __future__ import annotations

import math
import struct

from .data import DataError


def fp16_initial_scale(config):
    if "fp16_initial_scale" not in config:
        return None
    value = config["fp16_initial_scale"]
    if config["dtype"] != "fp16" or config.get("cpu_smoke", False):
        raise DataError("fp16_initial_scale requires a CUDA FP16 configuration")
    if type(value) not in (int, float):
        raise DataError("fp16_initial_scale must be a positive finite FP32-representable number")
    try:
        scale = struct.unpack("f", struct.pack("f", value))[0]
    except (OverflowError, struct.error):
        scale = math.inf
    if not math.isfinite(scale) or scale <= 0:
        raise DataError("fp16_initial_scale must be a positive finite FP32-representable number")
    return scale


def configure_fp16_scaler(trainer, config, *, torch_module=None):
    """Replace only an unused single-process CUDA scaler; resume loads its state later."""
    scale = fp16_initial_scale(config)
    if scale is None:
        return {"policy": "default"}
    accelerator = trainer.accelerator
    old = accelerator.scaler
    state = getattr(accelerator, "state", None)
    if (accelerator.num_processes != 1 or accelerator.device.type != "cuda"
            or accelerator.mixed_precision != "fp16" or old is None or not old.is_enabled()
            or getattr(state, "fsdp_plugin", None) is not None
            or getattr(state, "deepspeed_plugin", None) is not None):
        raise DataError("Explicit FP16 scaling requires one CUDA process with an enabled FP16 scaler")
    if (getattr(trainer, "optimizer", None) is not None
            or getattr(accelerator, "_optimizers", None) != []
            or not hasattr(old, "_scale") or old._scale is not None):
        raise DataError("Configure FP16 scaling before scaler use or optimizer preparation")
    if torch_module is None:
        import torch as torch_module
    recipe = {"init_scale": scale, "growth_factor": old.get_growth_factor(),
              "backoff_factor": old.get_backoff_factor(), "growth_interval": old.get_growth_interval()}
    selected = torch_module.amp.GradScaler("cuda", enabled=True, **recipe)
    if not selected.is_enabled() or selected.get_scale() != scale:
        raise DataError("Requested FP16 scaler initialization was not effective")
    accelerator.scaler = selected
    return {"policy": "explicit-initial-scale", **recipe,
            "previous_initial_scale": old.get_scale(),
            "scope": "Initial policy only; trainer restores checkpoint scaler state on resume"}
