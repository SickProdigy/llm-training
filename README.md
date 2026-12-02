# LLM training and evaluation

Fine-tune and evaluate self-hosted language models for coding workflows, personalized assistants and community knowledge applications. This repository provides reviewed-data validation, task-family splits, pinned training environments, resumable LoRA and GGUF export tooling. Hermes is the client used for the existing coding evaluations; the project is not limited to that client. No improved agent or replacement production model is established.

The public [GitHub repository](https://github.com/SickProdigy/llm-training) preserves the complete `hermes-tool-training` commit history. See the [SickGaming assistant direction](docs/sickgaming-assistant-roadmap.md) for community Q&A, current bot-command knowledge, owner preferences and the small Llama3.2 candidate track. The [llama.cpp repository](https://github.com/SickProdigy/llama.cpp) remains the serving/model-test companion.

## Current status — December 2

- **New candidate runtime:** [Nemotron Nano9B v2 Q5](reports/nemotron9b-q5-short-runtime.json) passes all57GPU layers at98,304loaded context and3/3short direct tool/result/history checks, with7,790MiB sampled GPU peak. The7.07GB public GGUF is verified in the fast serving-model directory. The [39-schema/long-context follow-up](reports/nemotron9b-context39-result.json) passes its three structured tool/history checks and returns all three markers from79,986tokens in498.62seconds, but fails its registered raw-JSON contract by adding Markdown fences. This is synthetic compatibility/retrieval, not representative long-document or coding accuracy. Native Hermes coding/forge quality and reasoning-on behavior remain untested. Production is restored, all24models preserved and helpers removed. No promotion or training-base change.

- **First specialization pilot:** [the prospectively fixed16-update Qwen4B NF4 pilot](reports/p100-nf4-pilot16-result.json) completes with64finite FP32adapter tensors and an exact-payload unmerged GGUF export. Allocator retries recovered twice. Original services/models and storage reserves are preserved. [Native q4KV application](reports/pilot16-q4kv-native-runtime.json) now passes all33GPU/98k context, measurable off/on/off adapter effect and3/3short tool-history checks, with4990MiB sampled GPU peak. The [matched native echo comparison](reports/pilot16-echo-comparison.json) is complete: base and step16adapter both leave source unchanged, add no tests or forge contribution, and retain baseline1/15behavior. Native task times are152.88and212.00seconds; both stop on repeated code-execution calls. No coding improvement is observed under these matched settings. No improved agent or SickGaming community model is established.
- **Completed fresh coding cohort:** [Nemotron versus Vibe](reports/localai-visible-response-comparison.json) leaves the baseline unchanged at 33/47 in both arms (244.18 and 157.31 seconds). Neither adds a regression, documentation or any forge contribution. Nemotron repeats literal searches; Vibe repeats web searches that fail because external DNS is blocked in the isolated actor network. Exact tasks and first requests were verified, and native core tools/MCP and representative CodeAct preflights passed. This advertised-web capability gap limits a clean comparison of web-enabled agents; it does not establish that Gitea was broken. Both final stops are accurate. All frozen inputs, 24 models, owner profiles and independent Codex are preserved; production is restored and helpers removed. No winner or promotion.
- **Completed sampler comparison:** the [remote-trigger repair cohort](reports/remote-trigger-sampler-comparison.json) has no full workflow pass. Deterministic Qwen4B reaches26/29in13.78minutes with failing new tests and overstated completion; publisher non-thinking Qwen leaves19/29unchanged in2.16minutes; MiMo9B reaches26/29in26.20minutes without regression tests or publication. Two native-valid MiMo global issue searches were rejected by the fixture scope. A future-only fix passes21controls and real read-only MCP transport; completed scores remain unchanged. Production and all useful models are restored/preserved. No winner is established.
- **Earlier model-search results:** [Mellum Thinking Q6](reports/booksearch-shape-mellum-result.json) stops after 18.90 minutes with 12/36 response-shape checks, an ineffective added test, no documentation change and no issue/fork/PR. Recorded malformed issue calls do not establish its claimed authentication failure. [The registered 35B arm](reports/booksearch-shape-35b-result.json) reaches 30/36 checks with genuine regression coverage and a personal fork/branch, but no docs, remote commit, issue or PR after 34.26 minutes. All 41 layers and 98,304 context fit on GPU; two automatic compression handoffs complete. Selection and configuration differences prevent an unbiased ranking.
- **Primary native-goal comparison:** [MiMo Q6](reports/booksearch-provider-shape-mimo-result.json) leaves baseline 12/36 unchanged with no publication. [Vibe Q4 is censored](reports/booksearch-provider-shape-vibe-interrupted.json) by an operator compression-lineage error; its interrupted 18/36 draft is not a completed model score. Neither conversation will be replayed for a better outcome.
- **Native supervision and context:** [actual actor workspace admission](reports/actor-workspace-qualification.json), [durable supervision](reports/supervised-episode-qualification.json) and [native migrated-goal CLI resume](reports/native-goal-migration-resume-integration.json) pass their recorded controls. Automatic mid-turn compression triggering was not reproduced in scripted fixtures. The [automatic-context comparison](reports/api-dispatch-expiry-comparison.json) and [retained-model extension](reports/api-dispatch-exploratory-comparison.json) found no full workflow winner. Infrastructure qualification is separate from model quality.
- **Bounded pretrained training passes:** [Qwen3.5-4B FP16 LoRA on P100](reports/p100-qwen35-4b-bounded-training.json) passes a 4,096-token forward/backward, two finite optimizer updates and checkpoint1-to-2 resume. All 64 adapter tensors change; resumed and uninterrupted adapters match exactly. The [separate cu126 profile](experiments/p100-cu126/qwen35-4b-fp16-lora.json) uses Torch tiled loss and initial FP16 scale128. Peak allocated/reserved memory is 13.21/14.82 GiB. Longer training, other hardware and useful specialization remain unproven; the main cu132/BF16 route remains separate.
- **Matched export mechanics pass:** [exact original base and two-update adapter](reports/qwen4b-matched-pair-GPU-qualification.json) both load all 33 layers at 98,304 context, peak 6,804 MiB, and pass synthetic tool-history compatibility. Long-marker formatting fails identically in both. [Matched-base export](docs/matched-base-export.md) records the corrected loader/converter controls; the earlier direct-conversion artifacts remain invalid controls. No agent-quality gain follows from successful export.
- **Training seed validated:** [twelve reviewed components](reports/curated-hydra-pickle-component.json) supply eleven training records across five families and one separate Auto Buddy development-loss record. They include unchanged local-code records, actual raw-MCP issue/fork/branch/commit/unmerged-PR calls, a read-only Git/account/upstream discovery component, and an independently verified Hydra exception-serialization repair with owner-profile tool descriptions; all fit 4,096 tokens with qualified MiMo/Qwen masks and the audited 39-tool schema. Interactive native episodes add clarify as tool40. This is a small component corpus, not a complete autonomous trajectory dataset. All fifteen reserved behavioral families and descendants stay excluded from SFT and loss; failed outcomes and hidden reasoning are not positives.
- **NF4 gate:** [the existing cu126/bitsandbytes0.49.0 tiny physical NF4 control](reports/p100-nf4-evidence-reconciliation.json) already passed forward/backward and two FP32 adapter updates. Six original evidence hashes were rechecked. The [separate-process checkpoint probe](reports/p100-nf4-checkpoint-qualification.json) now passes actual P100 two-step/one-step/resume comparisons with exact complete checkpoint equality. An instrumented CPU-only preflight passes before reservation; original failed startup/timeout evidence remains preserved. [The full4B NF4 loader](reports/p100-qwen4b-nf4-loader-qualification.json) now passes all-GPU placement,248quantized text modules and64FP32LoRA tensors at6.51GiB peak Torch allocation. [Full4096-token NF4 training qualification](reports/p100-qwen4b-nf4-training-qualification.json) now passes two finite updates and separate-process resume with exact64adapter/optimizer/scaler equality, plus an independent CPU artifact audit. Peak allocated/reserved GPU memory is11.12/15.25GiB; this leaves limited headroom. The [limited experimental main-runner NF4 mode](docs/p100-nf4-training.md) now passes two updates and exact separate-process resume on the actual P100. Both phases emitted recovered allocator retry warnings; longer-run stability is unproven. [Unmerged FP32 GGUF adapter packaging](reports/p100-qwen4b-native-lora-export.json) now preserves all64trained tensors exactly; [Native P100 application](reports/p100-qwen4b-native-lora-runtime.json) now passes all33GPU/98k context, off/on/off numerical effect and3/3short tool/history checks on the original-source Q6 control. This base differs from the effective NF4 training weights; agent quality is still pending. The paired merged-HF route failed its live-logit check and remains unqualified.
- **Software and preservation:** the last relevant full software run passed 94 tests. CPU optimizer/resume, real-token masks and merge/export controls have their own receipts. Completed GPU episodes pass restoration/preservation of all 23 models, profiles/credentials, owner edits, staging and independent Hermes-Codex. The active study temporarily reserves the inference GPU; it must restore the original default before grading. Every filesystem retains at least 100 GiB. No model promotion has occurred.

The registered 35B audit is complete. The verified faster runtime and bounded full4096-token NF4 optimizer/save-resume qualification now pass, including the TRL adapter-dtype correction and independent checkpoint audit. The portable NF4 mode and fixed16-update pilot now pass, with exact unmerged GGUF export; dense NF4 merge remains unqualified. The final adapter now passes q4KV native qualification. The two [fresh echo fixtures](reports/echo-matched-fixture-admission.json) share the exact same source commit and40blob hashes/modes; actor source access is read-only. Forge transport, integrated execution gating and both native actor profiles now pass admission. The matched original-source Q6 versus fixed16adapter echo comparison is complete without an observed coding gain; see the current report above. Publisher-recommended sampling on a fresh registered task is a follow-up lead, not a tested remedy. The current SickGaming community-assistant roadmap is a separate audience/data/evaluation track. Other PCs still need their own [hardware inventory and qualification](docs/training-pc.md).

See [repository migration and publication review](docs/repository-migration.md) for the new remote, retained compatibility names and privacy findings.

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

The current Debian inference server has a [recorded P100 hardware inventory](reports/local-inference-hardware.json). A [fresh documented compatibility check](reports/local-training-stack-eligibility.json) rejects it for the pinned cu132 training stack before any training: the observed driver is535.261.03 and Pascal support was removed from CUDA13. The production CUDA12 inference path remains separate. The separately pinned [CUDA12.6 experiment](experiments/p100-cu126/README.md) now passes the bounded P100 configuration above. Inventory and qualify each other training PC separately.

`hardware` is an inventory report, not proof that the model can train. Run it on the actual training PC. Share GPU name/VRAM, RAM, OS and driver; no tokens or private files are needed.

The [training-PC qualification guide](docs/training-pc.md) adds an active `check-device --dtype bf16` prerequisite for an idle dedicated training GPU. It verifies tiny selected-dtype CUDA math/backward and optimizer updates, requires native BF16 and downloads no model weights. The runner repeats it before non-CPU model loading and keeps separate receipts. A device pass explicitly does not qualify full-model fit, context, LoRA save/resume or actual training hardware. Physical FP16 checks and the bounded pretrained4B run now pass on the P100 with its separate experimental stack; production inference is restored afterward.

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

Before a current-profile pilot, compare the verified prepared corpus with a captured deployment request containing its actual tool schemas:

```sh
uv run --frozen python scripts/audit_tool_interface.py data/prepared/run-001 artifacts/deployment-request.json artifacts/interface-audit.json --require-compatible
```

This read-only gate rejects missing tool names or actual arguments rejected by the target schemas (exit2). It reports schema differences without rewriting historical calls. A pass does not establish tool semantics, token fit or native workflow quality. Keep captures and audit outputs private; the sanitized [seed audit](reports/owner-raw-mcp-interface-audit.json) includes compatible, incompatible-argument and strict-rejection controls.

The [actual-tokenizer audit](reports/real-trajectory-length.json) also finds that captured agent histories exceed the4,096-token starting training window; even one full native prompt/tool setup is about13k tokens. The runner now counts `input_ids` correctly and rejects oversized conversations before model-weight loading. Short complete demonstrations or a separately qualified longer training context are needed. Optimizer/resume smokes for this trainer change now pass with exact processed/collated source checks.

## Train on a qualified PC

Use `hermes-train qualification-plan CONFIG PREPARED OUTPUT` on the intended training PC to generate an explicit two-step/save/resume smoke configuration before a longer pilot. It writes a source/data-bound plan without importing training libraries, loading weights or claiming hardware qualification. [Commands and measurement requirements](docs/training-pc.md#generate-a-bounded-loadersaveresume-plan).

The main configs use unquantized BF16 LoRA on a compatible instruction checkpoint, with short complete tasks and a 4,096-token training window. That training window does not validate 98k inference behavior. Configurations pin original model revisions and start conservatively at rank16, batch1and attention projection adapters. The main BF16 configs remain unmeasured starting configurations. The separate P100 FP16 reference matches the bounded4B qualification; its actual test used a hash-pinned local snapshot of the same upstream revision. Generate a fresh bounded plan on the receiving PC before a longer run.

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

Checkpoints include optimizer and RNG state; two recent checkpoints are retained. The final adapter is under the run's `adapter/`, including its selected tokenizer/template. Training has no implicit CPU offload, telemetry reporter, hub push or forge credentials. The selected dtype and tiny CUDA math/optimizer prerequisites are checked before model weights; BF16 requires native support. Explicit P100 FP16 uses the separate lock/loss/scaler profile. The supplied real-model configs require 140 GiB (4B) or 170 GiB (9B) free on each cache/output filesystem at admission, budgeting extra working space above the owner's 100 GiB reserve. These are conservative storage allowances, not VRAM estimates. This initial runner checks the floor at admission, not continuously during every framework allocation.

The [Compose job](compose.yaml) is an alternative for a dedicated friend/workstation GPU. Build its image on that machine, then use `docker compose run --rm train`. For a qualified background job use `docker compose run -d --name hermes-training-pilot train`, watch `docker logs -f hermes-training-pilot`, and inspect its exit status when done. On the existing shared Debian checkout, source is already server-local; rebuilding the image incorporates source changes. Never start this GPU job alongside the production P100 inference service.

## Export and test back on the P100

```bash
uv run --frozen hermes-train export-plan artifacts/runs/run-001 /path/to/compatible/llama.cpp artifacts/exports/run-001 --quant Q6_K
```

Use `hermes-train merge artifacts/runs/run-001 artifacts/exports/run-001/merged` in the training environment to merge the adapter into its exact original checkpoint with safe-merge checks. It refuses an existing output and records full hashes. The export-plan command prints the exact base revision, selected llama.cpp source revision and conversion/quantization argv; use that checkout's compatible conversion environment and keep its tokenizer/template. Store full hashes for merged weights and GGUF. Compare BF16/FP16 adapter behavior with the final quantized artifact, then check actual GPU/context fit and native Hermes tool history before scoring unseen coding/Gitea tasks. Qwen3.5 text-only exports use `--no-mtp`: ordinary training loaders do not preserve speculative draft heads. The tiny GGUF smoke uses the same pinned b12723 source as the inference backend; no production binary was replaced. Produce a matching baseline GGUF from the exact original checkpoint using the same conversion/quantization recipe and text-only/MTP policy; keep the retained publisher quant as a separate practical reference. Do not replace production merely because export succeeds. The [current tiny export/runtime smoke](reports/gguf-export-faithful-smoke.json) also verifies an actual CPU template load and token generation with the pinned source; this is still a random fixture, not a useful agent.

## Storage and portability

Git holds code, configs, the dependency lock, synthetic examples and sanitized reports. Ignored `artifacts/` holds HF downloads, checkpoints and exports; ignored `data/private/` holds reviewed/private source records. No GGUF, model tensor or raw session database belongs in Git. Use the [verified data handoff](docs/data-handoff.md) to carry the reviewed source and exact prepared split together. Transfer run directories and checkpoints separately when moving PCs. Point `HF_HOME` at the chosen fast local drive; an HDD can hold archives, but training I/O should be measured.

See [roadmap](docs/roadmap.md) and [primary sources](docs/sources.md). Model and teacher licenses/terms still apply to their respective weights, traces and derivative artifacts.

The [new Book Search response-shape family](reports/booksearch-provider-shape-operator-qualification.json) is prospectively excluded from both training and loss, including descendants. All90tests pass. Operator baseline12/36/reference36/36 and seven negative controls qualified before actor exposure; the subsequent model results are summarized above. No training-data inclusion followed.

The [fresh native-goal comparison is prospectively registered](reports/booksearch-provider-shape-native-goal-registration.json) with1,925input hashes and both actual actor preflights passing. Goal mode uses100inner iterations/3goal turns and45minutes actor wall time. Subsequent completed and censored results are summarized above.

[MiMo native goal fails the fresh response-shape workflow](reports/booksearch-provider-shape-mimo-result.json): unchanged12/36, no authored tests/docs or forge publication. Native goal pauses as blocked despite correct repository metadata. [Vibe is interrupted by a driver compression-lineage error](reports/booksearch-provider-shape-vibe-interrupted.json); its partial18/36 is not a completed model score. Both arms restore and preserve correctly. No failed/held-out result is imported into training.

The [future goal-driver lineage correction](reports/native-goal-lineage-software-correction.json) passes8unit controls and read-only replay of saved metadata only (no model replay). Subsequent native migrated-goal resumption is qualified in the next receipt; automatic compression triggering was not reproduced in those scripted controls. The later 35B run completes two actual automatic handoffs, documented in its result.

[Native migrated-goal resumption and durable integration](reports/native-goal-migration-resume-integration.json) pass on scripted CPU endpoints, including a stale-pause race correction. Automatic compression triggering was not reproduced by those scripted controls; the later 35B run completes two actual automatic handoffs. No benchmark conversation is replayed.

[Retained MellumThinking/35BIQ3 exploratory arms](reports/booksearch-shape-exploratory-registration.json) are registered before new model exposure with explicit selection/driver confounds. The existing response-shape family exclusion applies. Subsequent Mellum results are recorded below; 35B subsequently reaches 30/36 without full publication; see its result above.

[Exploratory response-shape Mellum result](reports/booksearch-shape-mellum-result.json): 18.90 minutes, 12/36 independent checks, added test also passes baseline, no docs or forge publication. Malformed issue calls do not prove the claimed authentication failure. Preservation/restoration/cleanup pass; the registered 35B arm subsequently reaches 30/36 without completing publication. No promotion or failed/held-out training-data inclusion.

[NF4 evidence reconciliation](reports/p100-nf4-evidence-reconciliation.json): the original isolated cu126/bitsandbytes0.49.0 tiny physical NF4 forward/backward and two adapter updates already passed. Six original evidence hashes rechecked. Keep that stack. The subsequent checkpoint control now passes; pretrained quantized fit remains next. The optional0.50.2 wheel stays uninstalled. No full QLoRA or agent-quality qualification.
