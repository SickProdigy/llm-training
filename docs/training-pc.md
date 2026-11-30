# Qualify the actual training PC

The production P100 inference server is not the selected training machine. Its working inference stack stays unchanged. Inventory the dedicated friend/workstation PC first; GPU model names and VRAM estimates do not qualify a pretrained training run.

## Inventory and device prerequisite

On an idle, dedicated training PC with the pinned training environment installed:

```bash
uv run --frozen --extra train hermes-train hardware
uv run --frozen --extra train hermes-train check-device --dtype bf16
```

`hardware` is read-only inventory. `check-device` actively allocates tiny tensors on the current CUDA device: a32x64 input and64x64 parameter, two selected-dtype matrix/backward operations and two FP32 AdamW updates. It requires finite loss, gradients and weights, and an actual parameter change. It downloads no weights and reads no training data. It does not select a CPU fallback, alter services or reset device-wide memory statistics. Use `CUDA_VISIBLE_DEVICES` on that training PC to select the intended GPU before starting Python.

The BF16 route requires native support using `including_emulation=False`; [PyTorch's documented API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html) otherwise defaults to including emulation. FP16/FP32 are explicit diagnostic options, not automatically substituted training configurations. Any changed dtype needs its own declared model/training qualification.

A passing report contains `device_prerequisite_passed=true` but deliberately keeps `training_hardware_qualified=false`, `model_fit_tested=false` and `pretrained_weights_loaded=false`. A missing CUDA runtime, unsupported native BF16, kernel error, non-finite result or ineffective update stops the command. A CPU-only software test exercises the math implementation; it is not a GPU pass.

The training runner repeats this prerequisite before tokenizer/model loading on every non-CPU invocation, including resume. Separate `device-prerequisite-*.json` receipts retain each invocation's device/runtime evidence. CPU pipeline smokes skip the CUDA prerequisite. A failed prerequisite never reaches pretrained model loading. A separate [actual resume negative check](../reports/device-resume-contract-negative.json) changes only the device-source hash in a copied tiny CPU run contract and confirms rejection before tokenizer/model loaders, preserving the original completed smoke.

## Full-model qualification remains separate

Before a useful training run, bind the exact model revision, dependency lock, tokenizer/template, reviewed dataset split, LoRA targets/rank, dtype, sequence length, batch/accumulation and checkpoint policy. On the actual idle training PC, a bounded model-specific qualification must demonstrate:

1. Exact loader and model/adapter construction on the intended device, with no unintended CPU offload.
2. Finite forward/backward and actual adapter optimizer updates at the intended context and batch, preserving the reviewed labels.
3. Successful save and resume with optimizer/RNG state and the same run contract.
4. Measured GPU peak and available headroom during training and save/resume, plus host RAM/swap and output/cache disk reserves. Preserve at least100GiB free; real-model configs budget additional admission headroom.
5. A clean terminal job and retained reproducible receipts. No OOM, failed kernel or estimate-only result is a qualification.

The tiny device command establishes none of those full-model fit claims. Existing tiny random-model CPU/save/resume/GGUF smokes also establish software mechanics only. Compatible training hardware and the full-model bounded run are still pending. Do not start the actual pretrained pilot on the shared P100 while production inference is running, or present an unmeasured16GB/8GB GPU as fitting a specific pretrained training setup.

## Generate a bounded loader/save/resume plan

On the actual training PC, after the reviewed bundle verifies:

```bash
uv run --frozen hermes-train qualification-plan \
  configs/qwen35-4b-lora.json \
  data/private/handoffs/curated-components-with-recovery-20261129/prepared \
  artifacts/qualification/qwen35-4b-001
```

This command only writes `bounded-config.json` and `plan.json`. It validates the prepared split, binds the source config/data hashes and preserves at least100GiB free plus small plan-write headroom. It refuses an existing output. It needs no training packages, CUDA or model download.

The bounded config retains the original model revision, dtype, training context, adapter targets/rank, batch/accumulation and other settings. Only `max_steps=2` and `save_steps=1` differ. The plan contains explicit argv for the device prerequisite, initial two-step run and resume from its own `checkpoint-1`. It propagates synthetic-data opt-in only when the validated manifest is synthetic. The real trainer still enforces its higher configured cache/output admission reserves and exact resume binding. Generate a fresh plan on each machine; the argv uses that machine's absolute paths.

Inspect the plan and execute its commands only on the intended idle training PC. Preserve the first invocation's logs and `training-result.json` before the resume invocation updates current outputs. Check the optimizer/checkpoint/adapter evidence and record GPU placement, GPU/host peaks, swap and disk reserve separately. This plan is not an automated hardware qualification or memory recorder. Two sampled optimizer steps do not prove worst-batch/full-window headroom; perform that separate measurement before a longer pilot. Neither generating the plan nor completing a tiny device check can set `training_hardware_qualified=true`.

[Planner software evidence](../reports/qualification-plan-software.json):64tests pass and an actual CLI plan was generated/inspected without importing PyTorch, downloading weights or executing any planned command. This is deliberately separate from the existing tiny CPU optimizer/save/resume evidence and still does not qualify a training GPU.


### Actual Qwen 4B tokenizer audit (2026-11-29)

The pinned upstream Qwen3.5-4B template has no generation blocks. All six
approved components failed assistant-mask admission with that default; see
`reports/qwen35-default-template-negative.json`. The Qwen config now pins
`templates/qwen35-assistant-loss.jinja`, derived from the exact upstream
851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a template (Apache-2.0).
Only assistant content, tool calls and the end marker are targets; role
headers and reasoning remain excluded. Inference rendering is unchanged.

`reports/qwen35-tokenizer-mask-audit.json` records real tokenizer counts for
all six components (maximum 3743/4096), offset checks and 12 additional
rendering cases. This is tokenizer qualification, not a Qwen optimizer,
GPU-fit or model-quality result. The subsequent CPU optimizer/save/resume check with this actual tokenizer
also passed; see below. Actual pretrained-model/GPU qualification remains pending.

Reproduce with a local tokenizer-only snapshot in
`artifacts/qwen35-4b-tokenizer-reference`: download only `chat_template.jinja`,
`config.json`, `merges.txt`, `tokenizer.json`, `tokenizer_config.json`,
`vocab.json` and `LICENSE` from the exact revision above. No weight files.
Run `CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python
scripts/audit_qwen35_tokenizer.py PATH_TO_APPROVED_JSONL` from this repository.
The script regenerates the sanitized positive audit report; private records
remain local. Preserve the separately recorded default-template negative.


### Qwen tokenizer CPU optimizer and resume (2026-11-29)

`scripts/cpu_smoke.py` now accepts an explicit `--template-family qwen35`;
it verifies the tokenizer snapshot against the committed file hashes before
loading it and compares the selected loss template against that original.
The existing MiMo smoke commands retain their template selection.

The completed run used a tiny random Qwen3.5 hybrid architecture, CPU FP32,
all six approved components at a 4096-token limit, five training records and
one development-loss record. It completed two optimizer steps, saved adapters
and both checkpoints, then restored checkpoint 1 and completed step 2.
Source tokens/labels survived processing and collation in both invocations.

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/uv run --frozen --no-sync python scripts/cpu_smoke.py \
  --architecture qwen35 --tag actual-qwen-tokenizer-20261129 \
  --tokenizer-path artifacts/qwen35-4b-tokenizer-reference --template-family qwen35 \
  --data data/private/curated-localai-chunk-20261129/components-with-localai.jsonl \
  --holdout nicotine-autobuddy-idempotency-settings-development --max-length 4096
```

Use a fresh tag when reproducing; existing work directories are never overwritten.
`reports/cpu-smoke-qwen35-actual-qwen-tokenizer-20261129.json` records the run.
An additional inspection in `reports/qwen35-real-tokenizer-optimizer-audit.json`
checked all eight saved optimizer states at steps 1 and 2, their finite values,
and all eight adapter tensors changing between those steps. The final adapter
was copied privately after the uninterrupted run and before resumed training
completed; comparing those tensors against the resumed final adapter gave
maximum absolute error 0.0. Private snapshots/checkpoints remain ignored.

This proves software mechanics using real token IDs, not pretrained Qwen
quality, full-model memory fit, CUDA kernels or an unseen behavioral result.
The six-component corpus remains too narrow to establish useful specialization.


### Actual Qwen tokenizer export qualification (2026-11-29)

The tiny resumed adapter above was merged into its exact random FP32 base
with PEFT safe merge, converted with pinned llama.cpp
`abca6920035ed77c1d80eaf23d066e9d3a7c5b23` (`b12723`) using F16 and
`--no-mtp`, then quantized with Q6_K. All 26 tensors were retained:
14 Q6_K, 11 F32 and one Q8_0 fallback for a tiny tensor. This does not imply
a full real model would have the same size or tensor mix. F16 and Q6 files
are about 267 MB and 116 MB respectively, stored under the ignored smoke
artifact directory, outside the owner's retained model directory.

The GGUF's embedded template exactly matches the selected Qwen assistant-loss
template; all six reviewed tool histories render identically to the original
upstream template using the HF renderer. The CPU-only llama.cpp binary
loaded the Q6 GGUF, rendered a single plain conversation and generated one
token with zero GPU layers, a 2 GiB virtual-memory cap and a 60-second timeout.
It exited cleanly. This is not native tool-call or behavioral evaluation.

From the same repository environment, the export commands are:

```sh
.venv/bin/hermes-train merge WORK/run WORK/export/merged
.venv/bin/python artifacts/llama.cpp-b12723/convert_hf_to_gguf.py \
  WORK/export/merged --outfile WORK/export/model-f16.gguf --outtype f16 --no-mtp
artifacts/llama.cpp-b12723/build/bin/llama-quantize \
  WORK/export/model-f16.gguf WORK/export/model-Q6_K.gguf Q6_K 2
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/audit_qwen35_export.py WORK PATH_TO_APPROVED_JSONL
```

Replace WORK with a fresh completed tiny Qwen smoke directory. The audit
checks the converter revision, CPU build flags, merge-receipt hashes, embedded
template, source-conversation rendering and bounded runtime. It preserves
its runtime log by refusing to overwrite it; use a fresh work directory for a
new audit. The sanitized result is
`reports/gguf-export-qwen35-real-tokenizer.json`; private checkpoints, weights
and runtime logs remain ignored. No production service or default changed,
and no pretrained-model/GPU qualification or agent improvement is claimed.


### P100 alternative discovered in metadata review (2026-11-29)

The existing cu132/BF16 stack still rejects the P100. That finding is specific
to the declared stack, not a conclusion that every P100 fine-tuning route is
impossible. A separate [CUDA12.6 candidate](../experiments/p100-cu126/README.md)
now resolves with official PyTorch2.14.0+cu126, cuDNN9.10.2.21 and
bitsandbytes0.49.0 while retaining the existing other training-library pins.
The actual read-only inventory remains P10016GB/driver535.261.03.

[Metadata and resolution receipt](../reports/p100-cu126-stack-metadata.json).
That initial metadata review did not install packages or execute a loader or
CUDA kernels. The subsequent isolated installation and binary inspection are
recorded below; tiny physical GPU prerequisites subsequently pass in the final section, no pretrained weights have loaded, and the
root lock/config and production driver remain unchanged.
Actual FP16/Pascal/kernel/memory qualification remains required. Explicit alternate-lock attribution and installed core-package checks are
now implemented; the [software receipt](../reports/explicit-dependency-lock-software.json)
includes a cold-process mismatch rejection and a real tiny CPU resume/merge.
Quantized training remains rejected until separately implemented/qualified. This option is worth
qualifying before treating purchase of another GPU as necessary.


### Bind the selected environment to the run

For an alternate stack, provide both the repository-relative lock path and
its exact SHA-256 in the complete model config. The runner rejects incomplete
pins, modified locks, redirected paths and installed core packages outside
that lock, including a wrong Torch CUDA build. Checks precede optional
training-library imports. Default configs still use root `uv.lock`.

`qualification-plan` uses the selected project's frozen environment for its
device, initial and resume commands. Alternate plans omit `--extra train`,
which would reselect the root CUDA13stack. The current CUDA12experiment
includes the local CLI as an editable base dependency without requesting
its root training extras. Run/resume contracts and merge/export metadata
retain actual lock identity; merge-library versions are reported separately.
A new prospective P100 FP16 plan was generated against the actual eight-record
prepared dataset without executing it. Hardware/model fit remains unqualified.


### CUDA12candidate installed and inspected (2026-11-29)

The [installed-library receipt](../reports/p100-cu126-installed-libraries.json)
now supersedes metadata-only status for installation and binary inspection.
Actual Torch and bitsandbytes binaries expose Pascal `sm_60` targets; the
CUDA12.6bitsandbytes library dynamically loads with FP16/NF4symbols, and
actual cuDNN reports91002. Inspection ran offline with no GPU nodes. This
is not CUDA execution, architecture training or measured model fit.

All candidate Python/packages/cache live under
`artifacts/p100-cu126-install-20261129` (6.82GiBmeasured, approximately871GiBfree).
The main CPU environment, lock, model configs, production services and driver
were untouched. The [candidate CPU model/optimizer check](../reports/p100-cu126-cpu-model-qualification.json)
now passes with the real Qwen tokenizer and eight reviewed records. Next
capture fresh production/Codex/models/runtime before any physical
GPU prerequisite or model-fitting job. QLoRA remains explicitly unsupported
by the runner until its separate implementation/qualification.


The alternate-stack CPU run proves real model-loading, source/mask preservation,
optimizer/checkpoint/resume API compatibility with Torch2.14.0+cu126. It uses
FP32 and a tiny random hybrid, so it does not qualify P100FP16, NF4, real4B/9B
weights or memory fit. The actual CUDA-flavoured package ran entirely without
GPU access. Main-stack70tests also pass. The optional adapter snapshot missed
its observation window and refused to make an equality claim; actual step
states, finite updates and final-versus-resumed-checkpoint equality were checked.


## Physical P100 kernel qualification (2026-11-30)

[Physical receipt](../reports/p100-cu126-gpu-kernel-qualification.json). The isolated CUDA12.6 stack now passes three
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


### Pinned Qwen4B pretrained staging and cache admission (2026-11-30)

[Staging receipt](../reports/qwen35-4b-pretrained-staging.json). Both pretrained
weight shards from revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
(9,319,828,096bytes total) pass published LFS SHA-256 and SSD read-back checks.
The model index also binds to its pinned Git blob. Tokenizer/config/license
files retain the previously audited reference. This is not training evidence.

The private SSD snapshot is under the llama.cpp checkout's
`.git/hermes-mimo-local-20261127/p100-qwen4b-training-stage-20261130/snapshot`,
separate from production `models/`. It retained155.4GiB free. The installed
training environment and output/cache remain under this training repository's
ignored `artifacts/` on the larger rotational disk. Source SSD weights mount
read-only into qualification helpers. The initial complete HDD shard remains
preserved after an intentional storage migration; no production model moved.

Set `HF_HOME` to a writable qualification cache on the admitted output disk,
not a small `/tmp` tmpfs. The first actual helper failed the140GiB cache guard
before loading pretrained weights because of that incorrect mapping. Its
nonzero exit and full successful restoration remain separate evidence. A
subsequent no-GPU helper verifies the corrected mount, write access and floors:
about866GiB output/cache and155GiB SSD. Model, context, dtype and adapter
settings do not change to bypass that guard. Full model fit remains pending.


### Full pretrained loader and diagnostic-mode guard (2026-11-30)

[Actual attempt](../reports/qwen35-4b-full-window-diagnostic.json): pinned
pretrained Qwen4B weights load and place entirely on the P100, with
4,539,265,536 frozen FP16 parameters and3,145,728FP32 LoRA parameters. No
CPU offload. A4096-token synthetic memory backward diagnostic then fails
CUDA allocation in eager attention before any optimizer/save/resume.

That failure does **not** prove the intended checkpointed training cannot fit.
The extra callback ran in `on_train_begin`, before the normal training step's
recursive `model.train()`, and did not establish/record child training modes.
Loaded eval children can remain inside a training PEFT wrapper. Activation
checkpointing depends on both checkpointing and training mode. Preserve the
original OOM; qualify the corrected diagnostic separately.

Before an extra training-memory backward, call
`hermes_training.qualification.prepare_backward_diagnostic(model)` and retain
its checkpoint-module observations. It recursively sets training mode and
refuses an uncheckpointed measurement. Its receipt is a mode prerequisite,
not model-fit evidence.74unit tests pass including mixed wrapper/child mode,
no-checkpoint and ineffective training-mode regression cases. All original
services,23models/templates/profiles/owner work/full Codex state were restored
and verified after the actual attempt. No model-quality result is claimed.

[Actual CPU callback/guard audit](../reports/qualification-probe-mode-audit.json)
reproduces a training PEFT root with21eval children, including checkpointed
blocks, at `on_train_begin`; the guard switches all children to training.
It stops deliberately before any optimizer or GPU work. Reproduce in a
prepared CPU environment with a fresh output:

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/audit_training_probe_mode.py artifacts/new-probe-mode-audit
```

This actual fixture uses main CPU Torch2.15, not the candidate CUDA2.14
stack. Trainer/PEFT mode mechanics and the guard pass here; a fresh physical
qualification must record the corrected modes under the selected stack.


### Explicit chunked-loss backend (2026-11-30)

The [physical P100 loss check](../reports/p100-cu126-loss-kernels.json) passes
TRL's built-in Torch tiled forward/input-backward in FP16 and FP32 against
a dense FP32 reference. FP16 maximum log-probability error is0.000332 and
input-gradient error0.000039 in the tiny tested case. This is a kernel
prerequisite, not full-model memory, optimizer or quality qualification.

The default Triton route failed while loading its generated shared object
from the helper's `noexec` `/tmp`. It did not establish whether the actual
Pascal Triton kernel works. Retain that setup failure separately.

A prospective config can explicitly select:

```json
{ "chunked_loss_backend": "torch" }
```

This is a fragment, not a runnable model config. The runner requires exact
TRL1.19.0 and the physically checked kernel-source SHA-256 before selecting
its existing Torch tile routines. Installed vendor files remain unchanged;
selection is process-local. The default `auto` policy remains TRL's default.
A process that selected Torch must start fresh before requesting `auto`;
repeated Torch selection supports initial/resumed training. Unknown policy,
version, source or selector fails explicitly. No QLoRA capability is added.

Run contracts bind the selected backend and selector source; merge receipts
and export plans retain the training backend. Old contracts/checkpoints are
not rewritten to fit the changed runner. The [software receipt](../reports/chunked-loss-backend-software.json)
records79passing tests, actual tiny random CPU optimizer/save/resume, finite
Adam steps1/2, adapter changes, exact-base safe merge and backend-preserving
export planning. It performs no new GGUF conversion or model-quality test.

The fresh CPU fixture is reproducible with a new tag in the prepared CPU
environment:

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python scripts/cpu_smoke.py \
  --tag new-torch-loss-smoke --chunked-loss-backend torch
```

Next run the corrected full-model memory probe with explicit training mode,
this selected backend, the same4096context/rank16/batch/accumulation, and
fresh preservation/terminal receipts. Its fit remains unqualified.


### Corrected full-window backward and FP16 scaling (2026-11-30)

The [corrected actual P100 attempt](../reports/qwen35-4b-corrected-backward.json)
records zero eval children,58active training/checkpoint modules and explicit
Torch loss selection. Its4096-token forward/backward passes with finite
gradients: loss4.0340,55.68seconds,13.21GiBpeak Torch allocation and14.82GiB
reservation. This includes a conservative synthetic full-window diagnostic,
not an admitted training example. An allocator retry warning is retained;
long-run memory stability is not established.

The first actual optimizer-attempt gradient guard then fails on nonfinite
gradients. No optimizer step or checkpoint completes. The probe aborts before
testing ordinary scaler recovery, and did not record its exact initial scale.
Treat this as an incomplete numerical qualification, not a capacity failure.
Auxiliary `nvidia-smi` telemetry also failed while the helper was still running;
the controller forcibly removed that exact helper and restored all owner
services/models/Codex/work. No natural helper terminal exit was captured.
Future controllers must retain telemetry errors and poll the same job.

A prospective CUDA FP16 config may now explicitly request:

```json
{ "fp16_initial_scale": 128 }
```

This fragment is a proposed numerical adjustment, not a qualified model
config. The helper replaces only an enabled, unused single-process CUDA FP16
scaler before optimizer preparation. It preserves the scaler's growth/backoff
policy. BF16/FP32/CPU configs, invalid values, sharded plugins, used scalers
and prepared optimizers are rejected. Omission retains the normal default.
Run contracts pin precision-helper source and config; per-invocation receipts
record requested/effective initialization, and checkpoint scaler restoration
still belongs to the trainer. Merge/export metadata retain the requested
initial scale.

[Software evidence](../reports/fp16-scale-software.json):86tests pass and a
fresh actual CPU FP32 optimizer/checkpoint/resume regression passes without a
scaler. This does not qualify the explicit CUDA128policy. A fresh physical
run must measure the effective optimizer scaler, finite updates and restored
scaler state, keeping4096context/rank16/accumulation4 unchanged.


### Bounded P100 training configuration passes (2026-11-30)

The [fresh scale128run](../reports/p100-qwen35-4b-bounded-training.json)
completes real pretrained GPU-only Qwen4B FP16 LoRA: full4096forward/backward,
two updates with all64gradients finite/no AMP skips, checkpoint save, and
resume from1to2. Adam state counters1/2and scaler128/growth counters1/2
are verified; resumed scaler counter2and all64final adapter tensors match
the uninterrupted result exactly. Source IDs/labels survive processing and
collation. Its7train/1development-loss records remain a tiny reviewed corpus,
not unseen behavioral evaluation.

The exact helper exits0naturally, is removed, and original owner services,
all23models/templates/profiles/work, stage volume and full Codex runtime
are restored and verified. About153.58GiB model-disk and110.81GiB Docker-root
space remain. Peak Torch allocated/reserved memory is13.21/14.82GiB; sampled
container memory peaks near10.3GiB during setup. A live allocator retry
warning occurred without an uncaught OOM. The archived stdout-only log cannot
establish total stderr warning counts; future captures must retain both
streams. Auxiliary telemetry failure at process exit was retained and the
same helper was polled to actual exit0, rather than stopped or replayed.

The [complete reference profile](../experiments/p100-cu126/qwen35-4b-fp16-lora.json)
pins the upstream revision, experimental lock, FP16/Torch loss/initial128,
rank16/batch1/accumulation4and4096window. The measured run used its verified
local snapshot. Generate a new qualification plan and bind actual paths on
any receiving machine; root cu132/BF16 is a different route. This bounded
configuration is qualified for execution. Longer pilots, useful adaptation,
other models/GPUs, real trained GGUF export and native Hermes behavior still
need their own evidence. No production model is promoted.


### Real pretrained adapter export (2026-11-30)

The actual two-update P100 qualification adapter now passes CPU safe merge,
pinned b12723 text-only F16 conversion and Q6_K quantization. Both exports
retain all378tensor names, EOS248046 and the selected template bytes. The
3,464,052,608-byte Q6 file loads with tensor checking and produces one token
at1024context in a CPU-only helper. See the [sanitized receipt](../reports/qwen35-4b-real-export.json).
Owner inference and Codex runtime records stayed unchanged throughout export
and runtime checks; helpers exited0and were removed. Both storage reserves
remain above100GiB. Native tool behavior, GPU large-context fit and matched
base/adapter/GGUF quality comparisons remain pending. This supersedes older
statements that real trained export is pending, without qualifying a useful agent.
