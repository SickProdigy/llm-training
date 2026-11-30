"""Explicit process-local selection of a qualified TRL loss implementation."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
from pathlib import Path

from .data import DataError

SUPPORTED_TRL = "1.19.0"
SUPPORTED_KERNEL_SHA256 = "64dc966dfbb4ddc730a089fdebb204b9cf37b984eb56c35fb2b641739b6e8074"
_torch_selected = False


def configure_chunked_loss_backend(policy="auto"):
    """Select pinned Torch tiles without editing installed vendor files.

    The TRL default remains unchanged unless explicitly requested. Its private
    switch is bound to an exact version and source hash. A process that selected
    Torch cannot later claim the default policy; use a fresh process instead.
    Repeated Torch selection for initial/resumed runs has a stable identity.
    """
    global _torch_selected
    if policy not in ("auto", "torch"):
        raise DataError("chunked_loss_backend must be auto or torch")
    if policy == "auto":
        if _torch_selected:
            raise DataError("Start a fresh process before switching from Torch loss to auto")
        return {"policy": "auto", "selection": "Unmodified TRL default"}
    version = importlib.metadata.version("trl")
    if version != SUPPORTED_TRL:
        raise DataError("Explicit Torch loss requires the qualified TRL version")
    module = importlib.import_module("trl.kernels.chunked_logprob")
    with Path(module.__file__).open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    if fingerprint != SUPPORTED_KERNEL_SHA256:
        raise DataError("TRL loss source differs from the qualified Torch fallback")
    if (type(getattr(module, "_TRITON_AVAILABLE", None)) is not bool
            or not callable(getattr(module, "_use_triton", None))):
        raise DataError("Qualified TRL loss selector is unavailable")
    module._TRITON_AVAILABLE = False
    _torch_selected = True
    return {"policy": "torch", "trl": version,
            "kernel_source_sha256": fingerprint,
            "selection": "TRL built-in Torch forward/backward tiles",
            "vendor_files_changed": False}
