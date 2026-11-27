# Hermes tool training

Specialize a capable instruction checkpoint for the owner's local coding and configured-Gitea workflow, then measure whether it improves real Hermes tasks. This project contains data checks, pinned training configurations, a resumable LoRA runner and export planning. It does not contain a trained model or a qualified real training dataset yet.

## Current status

- MiMo V2.6 Distill Qwen 9B is the next inference candidate. Public Q6 is being checked separately in the llama.cpp evaluation project before choosing a training checkpoint.
- Data validation and task-family splits have behavioral tests. The included examples are explicitly synthetic documentation fixtures, not evidence of model success.
- The optional training entrypoint is implemented but requires an optimizer/checkpoint/resume smoke on a qualified training environment. Neither the friend's hardware nor a real training run is qualified yet.
- Export currently produces a reviewable plan. Adapter merging and GGUF conversion are not claimed as tested exports.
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

`hardware` is an inventory report, not proof that the model can train. Run it on the actual training PC. Share GPU name/VRAM, RAM, OS and driver; no tokens or private files are needed.

## Collect real data first

Keep raw logs under ignored `data/private/`; do not commit conversations containing credentials, personal data or private source. Curate visible assistant actions, exact advertised tool schemas, tool replies and final responses. Do not extract hidden reasoning or promote a failed trace because it ends with a confident answer.

Use a capable teacher or successful reviewed agent trace, subject to the source/model terms. A human/operator must independently inspect the actual patch, original tests, meaningful regression tests, resulting forge objects and final claims. Correct recovery from temporary API failures belongs in the examples. A useful failed attempt can supply context for a corrected trajectory, but unsuccessful final behavior does not become an approved positive example.

Each record follows `examples/illustrative.jsonl`: stable ID, task family, source kind and permission/license, conversation, tool schemas, approval bound to the payload SHA-256, and review-check evidence hashes. Compute the approval hash with `hermes_training.data.digest(payload(record))` only **after** reviewing that payload. The validator verifies the attestation format and binding; it does not independently verify the external evidence contents or guarantee privacy. Secret screening rejects common patterns and is not automatic anonymization.

The example tool schemas are illustrative, not an export of the installed Hermes tool registry. Real data must use the actual pinned registry and profile for that trace. Arguments must be decoded JSON objects, not strings. Complete call/result linkage, declared tools, argument schemas and final completion are checked. Synthetic records require explicit opt-in and label resulting prepared data as smoke-only.

## Held-out evaluation

Split by repository/bug family before creating assistant-turn samples. Renamed versions of the same task stay in the same group. Keep unseen project tasks separate from both training and model selection; repeated development cases cannot establish generalization. Duplicate conversations and identical user tasks across groups are rejected; semantic duplicates still require review.

```bash
uv run --frozen hermes-train validate data/private/reviewed.jsonl
uv run --frozen hermes-train prepare data/private/reviewed.jsonl data/prepared/run-001 --holdout fresh-family-name
```

Prepared files have hashes and split provenance. Existing output is never overwritten. All assistant completions receive their preceding tool history, while user input, prior assistant turns and tool results are masked from the loss. Full trajectories are split before this expansion. Overlong examples are rejected instead of silently truncating their results or answers.

Use the [evaluation protocol](docs/evaluation.md) for real before/after comparisons. Lower training/eval loss alone does not qualify a model for deployment.

## Train on a qualified PC

The first method is unquantized BF16 LoRA on an instruction checkpoint, with short complete tasks and a 4,096-token training window. That training window does not validate 98k inference behavior. Configurations pin original model revisions and start conservatively at rank 16, batch 1 and attention projection adapters. They are starting configurations, not measured fit or accuracy results.

Unsloth's Qwen3.5 guide lists approximate BF16 LoRA requirements of 10 GB for 4B and 22 GB for 9B, and advises against QLoRA for this family because of quantization differences. Those are implementation-specific estimates, not a guarantee for this TRL runner. Actual peak memory and kernels must be measured. A 16 GB GPU is a plausible 4B pilot; do not assume a 9B BF16 job fits. P100 inference is not evidence that the BF16 training stack supports Pascal.

```bash
uv sync --frozen --extra train
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train plan configs/qwen35-4b-lora.json data/prepared/run-001
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train train configs/qwen35-4b-lora.json data/prepared/run-001 artifacts/runs/run-001
```

An existing run requires an explicit checkpoint, matching config, data hashes and package versions:

```bash
HF_HOME="$PWD/artifacts/hf" uv run --frozen --extra train hermes-train train configs/qwen35-4b-lora.json data/prepared/run-001 artifacts/runs/run-001 --resume artifacts/runs/run-001/checkpoint-10
```

Checkpoints include optimizer and RNG state; two recent checkpoints are retained. The final adapter is under the run's `adapter/`. Training has no implicit CPU offload, telemetry reporter, hub push or forge credentials. BF16 support is checked before downloading weights. Cache/output filesystems must each retain 100 GiB free at admission; reserve additional room for weights/checkpoints before starting a long job. This initial runner checks the floor at admission, not continuously during every framework allocation.

The [Compose job](compose.yaml) is an alternative for a dedicated friend/workstation GPU. Build its image on that machine, then use `docker compose run --rm train`. On the existing shared Debian checkout, source is already server-local; rebuilding the image incorporates source changes. Never start this GPU job alongside the production P100 inference service.

## Export and test back on the P100

```bash
uv run --frozen hermes-train export-plan artifacts/runs/run-001 /path/to/compatible/llama.cpp artifacts/exports/run-001 --quant Q6_K
```

This prints the exact base revision, selected llama.cpp source revision and conversion/quantization argv. Merge the adapter into that same original checkpoint with PEFT first; keep its tokenizer/template. Store full hashes for merged weights and GGUF. Compare BF16/FP16 adapter behavior with the final quantized artifact, then check actual GPU/context fit and native Hermes tool history before scoring unseen coding/Gitea tasks. Do not replace production merely because export succeeds.

## Storage and portability

Git holds code, configs, the dependency lock, synthetic examples and sanitized reports. Ignored `artifacts/` holds HF downloads, checkpoints and exports; ignored `data/private/` holds reviewed/private source records. No GGUF, model tensor or raw session database belongs in Git. Transfer the reviewed dataset plus its manifest, run directory and checkpoints separately when moving PCs. Point `HF_HOME` at the chosen fast local drive; an HDD can hold archives, but training I/O should be measured.

See [roadmap](docs/roadmap.md) and [primary sources](docs/sources.md). Model and teacher licenses/terms still apply to their respective weights, traces and derivative artifacts.

