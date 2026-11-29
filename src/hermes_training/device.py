"""Small device prerequisite; deliberately not model-fit qualification."""
from __future__ import annotations

import gc
import time

from .data import DataError


def optimizer_probe(torch, device, dtype):
    """Exercise selected-dtype matmul/backward plus FP32 AdamW state updates.

    CPU is used only by the software test. The public device check requires CUDA.
    No pretrained weights, network, data, checkpoint or global RNG change.
    """
    parameter = torch.nn.Parameter(torch.full((64, 64), 0.01, device=device, dtype=torch.float32))
    inputs = torch.full((32, 64), 0.125, device=device, dtype=dtype)
    before = parameter.detach().clone()
    optimizer = torch.optim.AdamW([parameter], lr=0.001)
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = inputs @ parameter.to(dtype)
        if prediction.dtype != dtype:
            raise DataError("Device probe did not execute the selected matrix dtype")
        loss = prediction.float().square().mean()
        if not torch.isfinite(loss).item():
            raise DataError("Device probe produced non-finite loss")
        loss.backward()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise DataError("Device probe produced missing/non-finite gradients")
        optimizer.step()
        if not torch.isfinite(parameter).all().item():
            raise DataError("Device probe produced non-finite weights")
        losses.append(loss.item())
    if torch.equal(before, parameter.detach()):
        raise DataError("Device probe optimizer did not update weights")
    return {"optimizer_steps": 2, "finite_loss_gradient_weights": True,
            "parameter_updated": True, "losses": losses,
            "matrix_dtype": str(dtype), "optimizer_parameter_dtype": str(parameter.dtype)}


def check_device(dtype="bf16", *, torch_module=None):
    """Run on the intended idle training PC; no fallback to production CPU/RAM."""
    if dtype not in {"bf16", "fp16", "fp32"}:
        raise DataError("Unsupported device-check dtype")
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            raise DataError("Install the pinned training environment on the training PC first") from exc
    torch = torch_module
    if not torch.cuda.is_available():
        raise DataError("CUDA is unavailable; device check does not fall back to CPU")
    if dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise DataError("Device check requires native BF16 support, not BF16 emulation")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    selected = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    started = time.monotonic()
    try:
        result = optimizer_probe(torch, torch.device("cuda", device), selected)
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        report = {"device_prerequisite_passed": True,
                  "training_hardware_qualified": False, "model_fit_tested": False,
                  "pretrained_weights_loaded": False,
                  "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                  "device_index": device, "device_name": props.name,
                  "compute_capability": [props.major, props.minor],
                  "device_total_bytes": total, "free_bytes_after_probe": free,
                  "dtype": dtype, "seconds": time.monotonic() - started, **result,
                  "scope": "Tiny selected-dtype matmul/backward/AdamW prerequisite only; exact model/LoRA/context/batch/save-resume peak fit still required"}
    except RuntimeError as exc:
        raise DataError("CUDA device prerequisite failed; no model was loaded: " + str(exc)) from exc
    finally:
        # Drop this probe's optimizer/tensors before the real loader. Never reset
        # device-wide statistics, flush another process or change its services.
        gc.collect()
        torch.cuda.empty_cache()
    return report
