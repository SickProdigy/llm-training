# P100 CUDA 12.6 candidate stack

Status: **bounded pretrained Qwen4B FP16 and standalone NF4 optimizer/save/resume pass;
longer pilots and agent-quality improvement remain unqualified**.
This separate project preserves a reproducible alternative to the main
CUDA13.2/BF16 stack. Its packages are now installed in a separate ignored
environment. Physical kernel prerequisites and the bounded pretrained FP16 run summarized below pass. A subsequent standalone full-model NF4 two-update qualification also passes; longer pilots and its merge/export path remain unqualified.
The main `pyproject.toml`, `uv.lock`, configs and CPU-smoke environment remain
unchanged. See the [initial metadata evidence](../../reports/p100-cu126-stack-metadata.json)
from commit81825ed and the [integrated79-package software receipt](../../reports/explicit-dependency-lock-software.json).
The earlier78-package snapshot is historical; current identity comes from
the integrated lock and its recorded SHA-256. The subsequent
[installed-library receipt](../../reports/p100-cu126-installed-libraries.json)
records actual compiled-target and dynamic-library inspection.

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
wheel URL/SHA-256 and metadata hashes are recorded. The initial resolution fetched metadata only. A subsequent isolated install
now provides the candidate libraries; neither stage downloaded model weights.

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

Installation and compiled-target inspection now pass without GPU access.
The CPU model/tokenizer/optimizer path now passes under this actual stack.
Before real training, capture fresh full production/Codex/model/runtime state; pass the tiny
FP16 device prerequisite; then measure actual architecture-specific forward,
backward, optimizer, save/resume and peak memory behavior. Keep unqualified
Triton/FlashAttention/torch.compile paths out of a Pascal eager-reference
qualification. Driver minor compatibility has [feature/PTX limits](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
that actual kernels must test.

No claim is made that unquantized9Btraining fits16GB, that a4096-token training
window behaves like98k inference, or that NF4 supports our model/training/export
path merely because it appears in a hardware table. QLoRA loader, contract,
resume and exact-base export need their own validation. The bounded standalone
NF4 loader/resume validation now passes below; its export path remains pending.
The current ten-component corpus and unseen behavioral evaluation still need
further work.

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
of the unchanged BF16 model defaults. Tiny physical FP16 probes pass; pretrained-model GPU runs remain unqualified.
Run/resume contracts carry lock identity/hash and actual core versions;
qualification plans preserve that identity, while merge receipts/export
plans retain the training lock and merge receipts record actual merge-library
versions. Old checkpoints whose trainer/contract differs are not silently
resumed under the changed runner.

The earlier optimizer/save/resume receipt used the main CPU PyTorch2.15
environment. A separate [actual candidate CPU check](../../reports/p100-cu126-cpu-model-qualification.json)
now passes with Torch2.14.0+cu126, the Qwen hybrid architecture and real
tokenizer. This is a tiny random-model check, not pretrained/GPU training. The negative test deliberately selects this candidate
under the wrong installed CPU stack and confirms rejection before any
training-library import or CUDA/model call.


## Actual installation and binary inspection

Measured allocation including portable Python and the candidate cache is
6.82GiB, under ignored `artifacts/p100-cu126-install-20261129` in this training
repository. Approximately871GiB remained free. These are training libraries,
not model weights in the owner's llama.cpp model directory. The main `.venv`
still reports Torch2.15.0+cpu and the main lock hash is unchanged.

The candidate uses portable CPython3.12.16 from uv's pinned20261124catalog.
An isolated C11 helper runs that interpreter directly: runc, network disabled,
no GPU nodes, repository/environment read-only, only inspection reports
writable,3GiBmemory/noextra swap and temporary HOME. It verifies actual
Torch2.14.0+cu126/CUDA12.6/cuDNN91002, compiled Torch `sm_60`, and an actual
`sm_60`cubin in `libbitsandbytes_cuda126.so`. The latter dynamically loads and
exports FP16 NF4 quantize/dequantize entry points. NVIDIA cuobjdump12.6.77 was
verified against the official redistributable SHA-256 and inspects the binary
without CUDA hardware. No model/optimizer or GPU math was executed.

Cold imports/teardown outlasted the outer180-second observer. The same probe
was followed to its exact Docker `die` event, exit0 and removal; it was not
restarted. The timeout receipt and original logs/events remain preserved.
Do not classify that observation timeout as a kernel failure or model score.

The private installer, launchers and inspection source are retained beside
the environment. To reproduce in another isolated directory, install this
project's frozen dependencies with explicit `UV_PROJECT_ENVIRONMENT`,
`UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR`, leaving the main environment intact.
Use `uv python install cpython-3.12.16-linux-x86_64-gnu --no-bin` and
`uv sync --project experiments/p100-cu126 --frozen --python PORTABLE_PYTHON`.
Preserve source/lock hashes, actual package versions, the no-GPU boundary and
terminal status; do not infer device qualification from installation success.


## Actual candidate CPU architecture check

The candidate interpreter executed a tiny random Qwen3.5 hybrid using the
actual pinned Qwen4B tokenizer and all eight reviewed components. Seven
records train, the unchanged Auto Buddy development-loss record evaluates.
All source IDs/labels survive trainer processing and collation; reference
rendering is unchanged. The longest training record is3,811tokens within the
4,096limit, and was an actual optimizer batch.

The job performs two optimizer steps, saves both checkpoints and adapters,
resumes checkpoint1to step2, and evaluates again. Independent artifact
inspection verifies finite optimizer states at steps1and2, all eight adapter
tensors changing between them, and final adapter equality to the resumed
checkpoint2. An optional late snapshot watcher refused to guess at an already
completed initial result: no uninterrupted-versus-resumed equality is claimed
for this candidate, and no run was replayed just to obtain that observation.

The offline runc helper has no GPU nodes/network/swap, a12GiBmemory bound and
two CPUs. It completed in316.7seconds including cold imports/setup, exited0
without OOM and was removed after terminal-state capture. That duration and
memory cap describe a CPU software fixture, not actual P100performance or
real-model fit. Metadata/library inspection alone is no longer the only
evidence; physical FP16/NF4/device prerequisites subsequently pass below.

`scripts/cpu_smoke.py` accepts explicit `--dependency-lock-file` and
`--dependency-lock-sha256`, plus fresh `--work-output` and `--report-output`
paths so a helper can keep the repository read-only and mount only a new
qualification subtree writable. Existing defaults remain the main lock and
standard artifact/report directories; existing reports are not overwritten.
The completed candidate command is retained in
`artifacts/p100-cu126-install-20261129/cpu-model-qualification/launch.json`.
Its raw checkpoints/report remain there; the sanitized receipt is linked above.


## Physical P100 kernel qualification (2026-11-30)

[Physical receipt](../../reports/p100-cu126-gpu-kernel-qualification.json). The isolated CUDA12.6 stack now passes three
actual P100 stages: two FP16 matmul/backward/FP32 AdamW updates; two tiny
random Qwen3.5 hybrid updates with FP16 base and FP32 adapters; and two NF4
linear updates with input backward and FP32 low-rank adapters. Losses,
gradients and weights were finite. All eight Qwen adapter tensors and both
NF4 adapter tensors changed. No pretrained weights loaded.

Torch peak allocated/reserved was17,797,120/23,068,672bytes for these tiny
probes only; this does not estimate full-model fit. Ordinary Hermes and
llama.cpp were reserved after idle checks and restored with the original
model alias and98,304context. The offline helper exited0 and was removed.
All23models, templates, profiles/credentials, pending owner work, stage
volume and full Codex runtime passed preservation checks. Model storage
retained164.11GiB and Docker root110.41GiB free, above the100GiB floor.

This supersedes earlier pending status for tiny physical kernels only.
Pretrained4B/9B loading, intended-context/batch optimizer and save/resume
peak GPU/host memory fit remain unqualified. The runner still rejects
quantization: standalone NF4 math does not enable QLoRA. No production
driver/config change or agent-quality improvement is claimed.


## Full checkpoint loader and next diagnostic gate

The pinned pretrained Qwen4B checkpoint now loads and places entirely on
the P100 with FP16 base and FP32 adapters. The subsequent full-window
OOM remains an [inconclusive training-fit diagnostic](../../reports/qwen35-4b-full-window-diagnostic.json):
its extra `on_train_begin` callback omitted explicit recursive training mode.
The [CPU audit](../../reports/qualification-probe-mode-audit.json) reproduces
that hazard and validates the new mode/checkpoint guard. No pretrained
optimizer step, save/resume or agent-quality improvement has passed. The next
physical run must record correct modes, not interpret the old OOM as final fit.


## Qualified Torch loss prerequisite

[Physical FP16/FP32 Torch tiled-loss/input-gradient checks](../../reports/p100-cu126-loss-kernels.json)
now pass against a dense reference on the P100. The default Triton attempt
failed at a generated shared-object mapping on `noexec` `/tmp`; actual
Pascal Triton kernel support remains unproven. A new explicit
`chunked_loss_backend: "torch"` config policy selects the exact qualified
TRL1.19.0 source without changing vendor files. Policy, vendor identity and
selector source enter the run contract; resume/merge/export retain identity.
[79tests and actual CPU optimizer/resume/merge](../../reports/chunked-loss-backend-software.json)
pass. Full pretrained GPU training fit and useful specialization remain pending.


## Corrected full-window result

The [mode-corrected full4096forward/backward](../../reports/qwen35-4b-corrected-backward.json)
now passes on the real pretrained4Bmodel. The subsequent first optimizer
attempt has nonfinite gradients and is stopped before any update. This
passes a memory/backward prerequisite, not optimizer/save/resume training
qualification. An explicit lower `fp16_initial_scale: 128` is now a guarded
prospective policy; [86tests and CPU-default regression](../../reports/fp16-scale-software.json)
pass, but its actual CUDA effect remains untested. Retest in a fresh artifact
subtree, record the effective scaler and checkpoint state, and preserve
all original failure/observer receipts. No QLoRA or agent-quality claim.


## Bounded pretrained configuration passes (2026-11-30)

[Actual P100 qualification](../../reports/p100-qwen35-4b-bounded-training.json):
correct training/checkpoint modes, GPU-only FP16 base/FP32 LoRA,4096-token
full-window backward, two finite optimizer updates and checkpoint1resume2
pass. All64adapter tensors change and the resumed result exactly matches
the initial uninterrupted result. Optimizer steps and scaler growth counters
restore correctly. The helper exits0naturally and all owner/Codex/models
and storage reserves pass restoration/preservation.

The [portable reference config](qwen35-4b-fp16-lora.json) selects this lock,
FP16, pinned Torch loss and explicit initial scale128. The measured run used
a hash-pinned local snapshot of the same upstream revision; the reference
uses its public model ID. Generate a fresh qualification plan on the actual
receiving PC. Its100-step pilot duration has not been qualified by a two-step
run; broader reviewed data and independent quality evaluation remain required.
Main root configs and production settings are unchanged.

Peak Torch allocated/reserved memory is13.21/14.82GiB. An allocator retry
warning was observed live; the old controller archived stdout only, so an
aggregate stderr-warning count is unavailable. No uncaught CUDA OOM or
container OOM kill occurred. The tested bounded recipe works, with modest
headroom; no other context/model/GPU or long-run guarantee follows. Future
controllers must preserve stderr as well as stdout.


## Bounded full4B NF4 training qualification — December 1

[Actual P100 receipt](../../reports/p100-qwen4b-nf4-training-qualification.json):
248 text modules use NF4/double quantization with FP16 compute;64rank16
adapter tensors stay FP32. Vision and the language head remain outside4bit
conversion. At4096tokens/batch1/accumulation4/seed3407/initial scale128, two
finite optimizer updates and a separate-process checkpoint1-to-2 resume pass.
Adapters, full optimizer and scaler states match exactly. All64adapters change;
frozen parameter and NF4 quantization-state fingerprints remain unchanged.
Original numeric masks and actual collation are checked before optimization.
An extra all-supervised4096-token backward with disclosed EOS padding passes
after optimizer state allocation; it does not add an optimizer update.

The first attempt was rejected before an update because installed TRL1.19
unconditionally casts quantized-model adapters to BF16. The standalone helper
captures original FP32 adapters before constructing SFTTrainer and restores
those exact bytes before optimizer creation. Merely upcasting rounded BF16
would lose the original initialization. A CPU control executes that exact
installed cast AST and verifies64exact restorations plus rejection controls;
the subsequent actual full-model GPU run passes the FP32 guard. No installed
package or main trainer was patched.

Peak Torch allocation is11.12GiB; worst reservation is15.25GiB during resume.
This is limited headroom, not a larger-model/context or long-run guarantee.
Aggregate sampled study RAM stays below8GiB with zero swap; every observed
filesystem retains100GiB. Original services,23models, staged volume, owner
changes and independent Hermes-Codex pass restoration/preservation. A separate
CPU weights-only checkpoint audit independently confirms adapter, full
optimizer and scaler equality and step1-to-2 changes.

The retained HDD environment is preserved. A separate7.22GB runtime cache on
the faster drive passes all29,177file bytes and1,054symlink checks. Read-only
child mounts at the original environment/interpreter paths preserve absolute
symlinks; actual Python and TorchCUDA storage-device checks pass. CPU import
preflight takes11.25seconds, but this is not a matched cold-storage benchmark.
No new model or package was downloaded for this qualification.

Reproduction uses the [loader-policy example](qwen35-4b-nf4-loader.example.json)
with the exact verified local checkpoint, prepared data, template and source
pins, followed by fresh CPU admission via `qualify_qwen4b_nf4_loader.py`.
Under a qualified idle-GPU supervisor, the standalone entry point is:

```sh
/path/to/qualified/python -B scripts/qualify_qwen4b_nf4_training.py \
  /path/to/verified-loader-policy.json /path/to/passed-admission \
  /path/to/fresh-qualification-output --phase suite
```

This command exercises the fixed bounded recipe. Its suite starts distinct
initial/resume processes; it requires fresh output and does not enable a
portable training mode. Main `hermes-train train` still rejects quantization.
A longer pilot needs a validated portable recipe, separately qualified NF4
merge/GGUF lineage, broader complete demonstrations and fresh independent
base-versus-adapter evaluation. No agent-quality improvement is established.


### NF4-to-dense export mechanism control

[The tiny random Qwen2 control](../../reports/p100-nf4-dense-export-control.json)
passes exact expected changes to all8adapter-target weights, all other saved
weights unchanged, exact buffer preservation and exact saved-reload logits.
Quantized-versus-dequantized adapter logits pass the prospectively fixed
0.05maximum absolute difference/0.999minimum cosine bounds (observed0.0004883
and0.99999982). This is a mechanism check, not a pretrained4B or GGUF export.

The route unloads LoRA, dequantizes the base, casts parameters to FP16 while
preserving buffers, reloads the adapter into ordinary dense LoRA, then performs
safe merge. Direct bitsandbytes LoRA merge would requantize. The first fixture
failed exact reload because `Module.half()` rounded two nonpersistent rotary
buffers that are rebuilt at reload. Original failure/source/artifacts remain
preserved; CPU controls establish the cause, and the corrected GPU run keeps
the original exact checks and numerical bounds. No installed package changed.

The standalone source is `scripts/qualify_nf4_export.py`; it requires the pinned
cu126 stack and isolated operator-owned P100 reservation. Future large exports
must use separately storage-admitted `artifacts` space on the slower drive;
the fast runtime cache is not spare room for full merged checkpoints. Maintain
100GiB on every filesystem. Actual4B lineage/export qualification remains next.


### Actual trained unmerged GGUF adapter

[The CPU packaging receipt](../../reports/p100-qwen4b-native-lora-export.json)
passes for the real two-update adapter. The portable explicit-path helper and
original operator wrapper produce the same12,588,256-byte file/SHA256. All64
FP32 matrices, shapes, architecture, adapter type and alpha32 match exactly.
All32target shapes also match the retained original-source Q6 control. Its
EOS248046/PAD248044 and embedded template match the trained tokenizer.

```sh
/path/to/qualified/python -B scripts/export_qwen35_lora_gguf.py \
  /path/to/trained-adapter /path/to/base-HF-config \
  /path/to/pinned-llama.cpp /path/to/fresh-adapter-output
```

This standalone helper supports the current64-tensor/rank16/Qwen3.5recipe
and pins converter abca692 by default. It applies the converter's documented
class `no_mtp` flag before invoking the unchanged adapter converter. Output is
FP32 and requires the100GiB storage floor. The caller supplies local base
configuration; no base weights or models are downloaded. Native backend
application and quality remain unqualified. The retained Q6 pairing uses the
original unquantized source before Q6 conversion, a distinct deployment lineage
from dequantizing the frozen NF4 training base.

The real paired-HF qualifier in `scripts/qualify_qwen4b_nf4_export.py` remains
experimental: it saved a9.08GB dequantized base but failed unchanged live
unmerged-versus-FP16-merged logits at0.01absolute/relative tolerance. No merged
checkpoint or separate reload pass is claimed. Two later numeric diagnostics
were censored by a900-second cold-load deadline and an explicit operator stop;
neither supplies a numerical verdict. All source/artifacts, failure receipts
and service restoration/preservation remain recorded. The new unmerged export
does not turn that failed merged-HF check into a pass.

## Experimental main-runner NF4 mode

The [portable main-runner recipe](../../docs/p100-nf4-training.md) now passes actual two-update/separate-process-resume qualification on the P100, with exact adapter/optimizer/scaler equality and94repository tests. The standalone historical controls remain unchanged. Allocator retries recovered in both main-runner phases; no long-run or agent-quality result follows. Dense NF4 merge/export remains unqualified.
