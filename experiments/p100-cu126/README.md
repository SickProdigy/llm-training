# P100 CUDA 12.6 candidate stack

Status: **metadata resolution only, not a qualified training environment**.
This separate project preserves a reproducible alternative to the main
CUDA13.2/BF16 stack. No packages from it have been installed or run on the GPU.
The main `pyproject.toml`, `uv.lock`, configs and CPU-smoke environment remain
unchanged. See [actual evidence](../../reports/p100-cu126-stack-metadata.json).

Pinned candidate:

- PyTorch2.14.0+cu126 from the explicit official CUDA12.6 index.
- CUDA toolkit12.6.3 and cuDNN9.10.2.21 selected by the Torch wheel metadata.
- bitsandbytes0.49.0 for a potential separately qualified NF4/FP4 route.
- Existing Transformers5.24.1, TRL1.19.0, PEFT0.22.0, Accelerate1.16.0 and
  Datasets5.2.0 pins retained.
- Python3.12; actual qualification target is Linuxx86-64/P100, not every
  platform represented in the resolver's lock.

The candidate resolves78packages and passes the relocated lock check. Official
wheel URL/SHA-256 and metadata hashes are recorded. Resolution fetched metadata,
not model weights or an installed CUDA environment.

## Why this is worth qualifying

The [PyTorch packaging notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
identifies2.14as the last prebuilt CUDA12.6/Pascal release. The actual2.14CUDA12.6
wheel pins cuDNN9.10.2.21; its [support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/support-matrix.html)
includes Pascal/CUDA12.6 and the observed535driver meets its stated minimum.
Pascal is deprecated in that cuDNN version but has not yet been removed.
Do not substitute a newer cuDNN just because its package name still says CUDA12.

The [bitsandbytes0.49installation matrix](https://huggingface.co/docs/bitsandbytes/v0.49.0/installation)
lists NF4/FP4 on CC6.0 and `sm60` in Linux CUDA11.8–12.6 targets. This does not
extend to its `LLM.int8()` path, which requires CC7.5. P100 cannot natively run
BF16; a prospective run needs explicit FP16 compute and independently checked
numerical behavior. This is a P100 candidate, not a proposed Blackwell/5080
stack.

## Current limits and next gates

The existing runner rejects `quantization`, so installing bitsandbytes would
not silently enable QLoRA. It also hashes the root dependency lock in run
contracts. Alternate-lock selection must be explicit and content-pinned before
using this stack with that runner; never report an alternate-stack run as
covered by the main lock.

Before real training, qualify an isolated installation and its compiled GPU
targets; capture fresh full production/Codex/model/runtime state; pass the tiny
FP16 device prerequisite; then measure actual architecture-specific forward,
backward, optimizer, save/resume and peak memory behavior. Keep unqualified
Triton/FlashAttention/torch.compile paths out of a Pascal eager-reference
qualification. Driver minor compatibility has [feature/PTX limits](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
that actual kernels must test.

No claim is made that unquantized9Btraining fits16GB, that a4096-token training
window behaves like98k inference, or that NF4 supports our model/training/export
path merely because it appears in a hardware table. QLoRA loader, contract,
resume and exact-base export need their own validation. The eight-component
corpus and unseen behavioral evaluation still need further work.

Read-only resolution check from repository root:

```sh
UV_CACHE_DIR=artifacts/p100-stack-metadata-20261129/uv-cache \
  .venv/bin/uv lock --project experiments/p100-cu126 --check \
  --python /path/to/python3.12 --no-build
```

This command does not qualify CUDA or install the environment. No training
command is supplied here while the gates above remain incomplete.
