# Hermes tool training

Specialize a capable instruction checkpoint for the owner's local coding and configured-Gitea workflow, then measure whether it improves real Hermes tasks. This project contains data checks, pinned training configurations, a resumable LoRA runner and export planning. No real model has been trained. Six reviewed coding/forge/diagnostic component seed examples are prepared privately; a broader coding dataset is still needed.

The original three-component handoff and its byte-identical local relocation check are preserved. The four-component bundle is preserved. The five-component bundle is preserved. The current six-component bundle revalidates source approvals and exact splits; the suite now passes64 tests, including exclusion of the reserved behavioral family. No data is uploaded and no training starts. [Original handoff evidence](reports/data-handoff.json), [current publication component](reports/curated-publication-component.json).

## Current status

- A different [Local AI chunk-budget coding demonstration](reports/curated-localai-component.json) now has both independent original/red/fixed controls and five actual native Hermes tool calls. The expert-authored local task adds a meaningful regression and one-line repair, passing84tests +6subtests. It fits3,423tokens with507supervised targets; no teacher model was called. The verified six-component bundle contains5training records across2families and1unchangedAuto-Buddy loss-evaluation record. This is not an autonomous/full-Gitea win or an unseen behavioral score.
- A fifth [source-bound error-recovery diagnostic component](reports/curated-recovery-component.json) retains an actual denied scratch write, a successful retry inside the permitted checkout and actual reproduction execution. It fits3,588tokens with2,181supervised targets, adds no independent task family and claims no repaired code, passing regression or publication. The new private bundle validates as4API training records /1Auto Buddy loss-evaluation record; prior snapshots remain unchanged. No model was called or trained.
- The fresh Arr Requests comparison is complete: MiMoQ6 repairs the initial local load/admission problem (10/10), but applies neither followup, finishes12/15behavior and falsely claims commit/push; actual fork branches remain at baseline with no issue/commit/PR. Retained27B makes no changes and fails one native-load precondition in each phase after repeated reads. Both preserve/restore/clean and pass independent remote audits. This adds no unattended winner or positive data; the entire Arr family and children remain excluded. [Completed comparison](https://gitea.rcs1.top/sickprodigy/llama.cpp/src/branch/main/evaluations/2026-11-27-mimo-local-training/arr-native-comparison.md).
- The MiMo Q6 main-reasoning comparison is complete and neither arm passes. Unrestricted main retains 15/16 final behavior and real publication in 63.13 coding minutes, with inaccurate docs/root-cause claims. The 2,048 main arm takes 132.76 minutes, times out twice, leaves an final plugin that cannot load (0/16) and publishes nothing. Strict model/owner/runtime/Codex preservation, restoration, actual forge readback and exact cleanup pass both. Identical auxiliary requests twice consume 8,192 output tokens without visible summary text; capped main reasoning does not fix that separate lane. The entire family remains excluded from SFT/loss. [Completed comparison and limits](https://gitea.rcs1.top/sickprodigy/llama.cpp/src/branch/main/evaluations/2026-11-27-mimo-local-training/autospam-reasoning-comparison.md).
- The fresh four-model Announcer comparison is complete: MiMo Q6/Q8 and Mellum Thinking finish at9/12behavior checks, retained Vibe at4/12final local checks. Mellum completes all native followups and actual issue/fork/three-commit/PR publication in23.53coding minutes, but captures a queue-time setting instead of honoring the live switch and still permits individual callback replay. MiMo Q8 adds no observed precision benefit. No reliable unattended default is selected; the owner Vibe profile stays unchanged. All23models, original services and separate Codex state are preserved, with100GiB reserves. [Full results and comparison limits](https://gitea.rcs1.top/sickprodigy/llama.cpp/src/branch/main/evaluations/2026-11-27-mimo-local-training/fresh-announcer-comparison.md). The entire reserved family remains excluded from training/loss data.
- A separate checkpoint component study found structured summaries still inventing completed work; a paired evidence-index test did not qualify a faithful route. The [review guide](docs/trajectory-review.md#match-completion-claims-to-actual-receipts) now distinguishes proposed, staged, no-op, written and verified actions and keeps user intent separate from actor hypotheses. This is review guidance, not new training data or a model improvement.
- Data validation and task-family splits have behavioral tests. The included examples are explicitly synthetic documentation fixtures, not evidence of model success.
- Six explicitly curated demonstrations preserve actual calls/results with authored context and summaries: the five earlier API/forge/diagnostic components plus a separate expert-authored Local AI local repair with a meaningful red/green regression. Their3,488/1,269/860/2,842/3,588/3,423-token conversations fit the starting window. Four API components and one Local AI component train; the unchanged Auto Buddy component remains in loss evaluation. These are seed data, not full autonomous workflow wins or evidence that fine-tuning helps. [Original scope](reports/curated-forge-components.json), [publication and actual encoding](reports/curated-publication-component.json).
- The training entrypoint passed real CPU optimizer/save/resume smokes on tiny random GPT-2 and Qwen3.5 hybrid models. A second Qwen3.5 smoke also passed under the frozen CPU dependency lock. These are software checks; the friend's GPU, real checkpoint fit and real training data are not qualified yet.
- The current faithful-data Qwen3.5 smoke passed optimizer/save/resume, exact-base merge, F16 GGUF conversion, Q6_K quantization and actual CPU single-turn chat-template loading with a real tokenizer. This qualifies the software path on a tiny random model, not a useful trained checkpoint or P100 agent behavior. `export-plan` itself only prints commands.
- Existing production VibeForged and Hermes-Codex remain separate. This repository never changes their settings.

## Quick start: data tooling only

Use Python 3.11–3.13 and uv 0.13.10. Work in this checkout on Linux, WSL2 or a compatible Python environment. No training dependencies or model weights are needed for these commands:

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -v
uv run --frozen hermes-train hardware
uv run --frozen hermes-train validate examples/illustrative.jsonl --allow-synthetic
uv run --frozen hermes-train prepare examples/illustrative.jsonl data/prepared/example --holdout example-heldout --allow-synthetic
uv run --frozen hermes-train plan configs/qwen35-4b-lora.json data/prepared/example
```

The current Debian inference server has a [recorded P100 hardware inventory](reports/local-inference-hardware.json). A [fresh documented compatibility check](reports/local-training-stack-eligibility.json) rejects it for the pinned cu132 training stack before any training: the observed driver is535.261.03 and Pascal support was removed from CUDA13. The production CUDA12 inference path remains separate. Inventory and qualify the actual training PC; a P100 training attempt requires a separately pinned compatible stack.

`hardware` is an inventory report, not proof that the model can train. Run it on the actual training PC. Share GPU name/VRAM, RAM, OS and driver; no tokens or private files are needed.

The [training-PC qualification guide](docs/training-pc.md) adds an active `check-device --dtype bf16` prerequisite for an idle dedicated training GPU. It verifies tiny selected-dtype CUDA math/backward and optimizer updates, requires native BF16 and downloads no model weights. The runner repeats it before non-CPU model loading and keeps separate receipts. A device pass explicitly does not qualify full-model fit, context, LoRA save/resume or actual training hardware. No CUDA check has been run on the production P100.

## CPU pipeline qualification

The dependency lock separates `cpu-smoke` (official CPU wheels) from `train` (official CUDA 13.2 wheels on Linux/Windows). These extras are mutually exclusive. The actual friend GPU/driver must support the selected CUDA build; Linux/WSL2 is the intended GPU job environment. No production CUDA runtime is upgraded by this project.

```bash
uv sync --frozen --extra cpu-smoke
uv run --frozen --extra cpu-smoke python scripts/cpu_smoke.py --architecture qwen35 --tag my-smoke
```

The script creates a tiny random checkpoint locally, performs real optimizer updates, saves adapters/checkpoints and resumes from step 1 to step 2. No pretrained weights or GPU are used. A repeated tag is rejected to preserve evidence. Sanitized receipts are under `reports/`; they establish software mechanics, not model quality.

The smoke also accepts a reviewed `--data` JSONL with an explicit `--holdout` task family and `--max-length` up to4,096. `--tokenizer-path` selects an already-downloaded tokenizer; the same exact-rendering/masked-loss checks apply to the selected rows. Reports distinguish synthetic fixtures from reviewed input while still labeling the model as tiny and random. The corrected runner's real-tokenizer Qwen and generic completion smokes now pass on their separate inputs.

The updated [real-tokenizer Qwen smoke](reports/cpu-smoke-qwen35-faithful-curated.json) and [completion-mode GPT-2 smoke](reports/cpu-smoke-faithful-completion.json) pass optimizer/save/resume with exact source correspondence. An earlier structured-Dataset run passed mechanics but inserted null fields into tool arguments and schemas. Original JSON is now tokenized before Arrow sees it; only numeric token IDs and explicit masked labels enter Datasets. The runner compares every prepared token/label row and its actual collated batch with that source encoding before optimization. [Counterexample and fix evidence](reports/structured-dataset-audit.json).

## Collect real data first

Keep raw logs under ignored `data/private/`; do not commit conversations containing credentials, personal data or private source. Curate visible assistant actions, exact advertised tool schemas, tool replies and final responses. Do not extract hidden reasoning or promote a failed trace because it ends with a confident answer.

Use a capable teacher or successful reviewed agent trace, subject to the source/model terms. A human/operator must independently inspect the actual patch, original tests, meaningful regression tests, resulting forge objects and final claims. Correct recovery from temporary API failures belongs in the examples. A useful failed attempt can supply context for a corrected trajectory, but unsuccessful final behavior does not become an approved positive example.

Each record follows `examples/illustrative.jsonl`: stable ID, task family, source kind and permission/license, conversation, tool schemas, approval bound to the ID, source/permission metadata, task family, conversation and tools SHA-256, and review-check evidence hashes. Compute the approval hash with `hermes_training.data.digest(payload(record))` only **after** reviewing that payload. The validator verifies the attestation format and binding; it does not independently verify the external evidence contents or guarantee privacy. Secret screening rejects common patterns and is not automatic anonymization.

The example tool schemas are illustrative, not an export of the installed Hermes tool registry. Real data must use the actual pinned registry and profile for that trace. Arguments must be decoded JSON objects, not strings. Complete call/result linkage, declared tools, argument schemas and final completion are checked. Nonempty reasoning fields and assistant reasoning delimiters are rejected; review must also exclude reasoning that is not explicitly marked. Synthetic records require explicit opt-in and label resulting prepared data as smoke-only.

## Held-out evaluation

Split by repository/bug family before creating assistant-turn samples. Renamed versions of the same task stay in the same group. Keep unseen project tasks separate from both training and model selection; repeated development cases cannot establish generalization. Duplicate conversations and identical user tasks across groups are rejected; semantic duplicates still require review.

```bash
uv run --frozen hermes-train validate data/private/reviewed.jsonl
uv run --frozen hermes-train prepare data/private/reviewed.jsonl data/prepared/run-001 --holdout fresh-family-name
```

Prepared files have hashes and split provenance. Existing output is never overwritten. All assistant completions receive their preceding tool history. The generic completion mode expands assistant turns after splitting, masking the prompt. The Qwen4B/MiMo configs use assistant masks over whole conversations; user inputs and tool results are excluded. MiMo uses a content-pinned training template that renders identically to the selected inference reference while excluding role headers and reasoning delimiters from the targets. A strict actual-tokenizer preflight rejected an earlier macro-offset mask before any real fine-tuning. Overlong examples are rejected instead of silently truncating their results or answers.

Use the [evaluation protocol](docs/evaluation.md) for real before/after comparisons. Lower training/eval loss alone does not qualify a model for deployment.

Use [trajectory import and review](docs/trajectory-review.md) to stage real recorded tool histories. Imported candidates remain unapproved and cannot enter training until independent behavioral and provenance review passes.

The [actual-tokenizer audit](reports/real-trajectory-length.json) also finds that captured agent histories exceed the4,096-token starting training window; even one full native prompt/tool setup is about13k tokens. The runner now counts `input_ids` correctly and rejects oversized conversations before model-weight loading. Short complete demonstrations or a separately qualified longer training context are needed. Optimizer/resume smokes for this trainer change now pass with exact processed/collated source checks.

## Train on a qualified PC

Use `hermes-train qualification-plan CONFIG PREPARED OUTPUT` on the intended training PC to generate an explicit two-step/save/resume smoke configuration before a longer pilot. It writes a source/data-bound plan without importing training libraries, loading weights or claiming hardware qualification. [Commands and measurement requirements](docs/training-pc.md#generate-a-bounded-loadersaveresume-plan).

The first method is unquantized BF16 LoRA on an instruction checkpoint, with short complete tasks and a 4,096-token training window. That training window does not validate 98k inference behavior. Configurations pin original model revisions and start conservatively at rank 16, batch 1 and attention projection adapters. They are starting configurations, not measured fit or accuracy results.

Unsloth's Qwen3.5 guide lists approximate BF16 LoRA requirements of 10 GB for 4B and 22 GB for 9B, and advises against QLoRA for this family because of quantization differences. Those are implementation-specific estimates, not a guarantee for this TRL runner. Actual peak memory and kernels must be measured. A 16 GB GPU is a plausible 4B pilot; do not assume a 9B BF16 job fits. P100 inference is not evidence that the BF16 training stack supports Pascal.

```bash
uv sync --frozen --extra train
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train plan configs/qwen35-4b-lora.json data/prepared/run-001
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train train configs/qwen35-4b-lora.json data/prepared/run-001 artifacts/runs/run-001
```

An existing run requires an explicit checkpoint, matching config, data hashes, package versions, dependency lock, trainer source and device-prerequisite source:

```bash
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train train configs/qwen35-4b-lora.json data/prepared/run-001 artifacts/runs/run-001 --resume artifacts/runs/run-001/checkpoint-10
```

Checkpoints include optimizer and RNG state; two recent checkpoints are retained. The final adapter is under the run's `adapter/`, including its selected tokenizer/template. Training has no implicit CPU offload, telemetry reporter, hub push or forge credentials. Native BF16 and tiny CUDA math/optimizer prerequisites are checked before downloading weights. The supplied real-model configs require 140 GiB (4B) or 170 GiB (9B) free on each cache/output filesystem at admission, budgeting extra working space above the owner's 100 GiB reserve. These are conservative storage allowances, not VRAM estimates. This initial runner checks the floor at admission, not continuously during every framework allocation.

The [Compose job](compose.yaml) is an alternative for a dedicated friend/workstation GPU. Build its image on that machine, then use `docker compose run --rm train`. For a qualified background job use `docker compose run -d --name hermes-training-pilot train`, watch `docker logs -f hermes-training-pilot`, and inspect its exit status when done. On the existing shared Debian checkout, source is already server-local; rebuilding the image incorporates source changes. Never start this GPU job alongside the production P100 inference service.

## Export and test back on the P100

```bash
uv run --frozen hermes-train export-plan artifacts/runs/run-001 /path/to/compatible/llama.cpp artifacts/exports/run-001 --quant Q6_K
```

Use `hermes-train merge artifacts/runs/run-001 artifacts/exports/run-001/merged` in the training environment to merge the adapter into its exact original checkpoint with safe-merge checks. It refuses an existing output and records full hashes. The export-plan command prints the exact base revision, selected llama.cpp source revision and conversion/quantization argv; use that checkout's compatible conversion environment and keep its tokenizer/template. Store full hashes for merged weights and GGUF. Compare BF16/FP16 adapter behavior with the final quantized artifact, then check actual GPU/context fit and native Hermes tool history before scoring unseen coding/Gitea tasks. Qwen3.5 text-only exports use `--no-mtp`: ordinary training loaders do not preserve speculative draft heads. The tiny GGUF smoke uses the same pinned b12723 source as the inference backend; no production binary was replaced. Produce a matching baseline GGUF from the exact original checkpoint using the same conversion/quantization recipe and text-only/MTP policy; keep the retained publisher quant as a separate practical reference. Do not replace production merely because export succeeds. The [current tiny export/runtime smoke](reports/gguf-export-faithful-smoke.json) also verifies an actual CPU template load and token generation with the pinned source; this is still a random fixture, not a useful agent.

## Storage and portability

Git holds code, configs, the dependency lock, synthetic examples and sanitized reports. Ignored `artifacts/` holds HF downloads, checkpoints and exports; ignored `data/private/` holds reviewed/private source records. No GGUF, model tensor or raw session database belongs in Git. Use the [verified data handoff](docs/data-handoff.md) to carry the reviewed source and exact prepared split together. Transfer run directories and checkpoints separately when moving PCs. Point `HF_HOME` at the chosen fast local drive; an HDD can hold archives, but training I/O should be measured.

See [roadmap](docs/roadmap.md) and [primary sources](docs/sources.md). Model and teacher licenses/terms still apply to their respective weights, traces and derivative artifacts.
