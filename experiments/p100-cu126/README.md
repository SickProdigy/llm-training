# P100 CUDA 12.6 candidate stack

Status: **metadata resolution only, not a qualified training environment**.
This separate project preserves a reproducible alternative to the main
CUDA13.2/BF16 stack. No packages from it have been installed or run on the GPU.
The main `pyproject.toml`, `uv.lock`, configs and CPU-smoke environment remain
unchanged. See the [initial metadata evidence](../../reports/p100-cu126-stack-metadata.json)
from commit81825ed and the [integrated79-package software receipt](../../reports/explicit-dependency-lock-software.json).
The earlier78-package snapshot is historical; current identity comes from
the integrated lock and its recorded SHA-256.

Pinned candidate:

- PyTorch2.14.0+cu126 from the explicit official CUDA12.6 index.
- CUDA toolkit12.6.3 and cuDNN9.10.2.21 selected by the Torch wheel metadata.
- bitsandbytes0.49.0 for a potential separately qualified NF4/FP4 route.
- Existing Transformers5.24.1, TRL1.19.0, PEFT0.22.0, Accelerate1.16.0 and
  Datasets5.2.0 pins retained.
- Python3.12; actual qualification target is Linuxx86-64/P100, not every
  platform represented in the resolver's lock.

The standalone metadata probe originally resolved78packages. The integrated
candidate now resolves79packages, including the local training CLI as an
editable dependency, and passes its frozen lock check. Official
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
not silently enable QLoRA. The runner now supports explicit, content-pinned alternate lock selection.
It checks the installed core training-package versions, including Torch CUDA
build tags, before importing the training libraries. Qualification commands
use this project without injecting the main `train` extra. See the
[actual software checks](../../reports/explicit-dependency-lock-software.json).
This corrects lock attribution; it does not qualify CUDA or enable QLoRA.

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


## Explicit lock selection

An experimental config selects both `dependency_lock_file` and
`dependency_lock_sha256`. Paths must name a repository-local regular `uv.lock`
with an adjacent project, without traversal or symlink redirection. A changed
lock or installed core-package mismatch stops before model loading. Omitting
both fields retains the main lock; providing only one is rejected.

```json
{
  "dependency_lock_file": "experiments/p100-cu126/uv.lock",
  "dependency_lock_sha256": "31a5c275d4445e4646f00b4c70fd2e7a8516d59a89267c0b1a3e92b2ea08b989"
}
```

These fields supplement a complete config; the fragment is not a runnable
model config. A prospective P100 config must explicitly choose FP16 instead
of the unchanged BF16 model defaults. No such GPU run has been qualified.
Run/resume contracts carry lock identity/hash and actual core versions;
qualification plans preserve that identity, while merge receipts/export
plans retain the training lock and merge receipts record actual merge-library
versions. Old checkpoints whose trainer/contract differs are not silently
resumed under the changed runner.

The new lock is metadata-resolved only. The new optimizer/save/resume check
uses the existing CPU PyTorch2.15 environment and a tiny random fixture, not this
PyTorch2.14/CUDA12.6 candidate. The negative test deliberately selects this candidate
under the wrong installed CPU stack and confirms rejection before any
training-library import or CUDA/model call.
