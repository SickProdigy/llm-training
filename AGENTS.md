## Hermes-first sequencing

Hermes Agent is the primary harness. Prioritize suitable models/templates/settings/Gitea context and tools on P100. Research alternatives without automatically installing or switching; compare later only after documented Hermes/P100 limitations or unsuccessful planned candidates justify it. Deferred llama.cpp Gitea#7(Pi),#8(OpenCode),existing#2(OpenHands/SWE-Lego) are indexed at https://github.com/SickProdigy/llama.cpp/blob/main/docs/harness-alternatives.md . Read full issues with issue_read.get before changing bodies; list_issues returns summaries without body and must never be used as a body replacement source. Preserve existing research/status/acceptance details and comments.

## Persistent model issue tracking

The owner requests research/testing progress tracked in actual configured Gitea issues plus committed sanitized evidence. Read https://github.com/SickProdigy/llama.cpp/blob/main/docs/p100-candidate-tracker.md and docs/candidate-issues.json in llama.cpp for the mapping. Reuse model issues; update at material stage completion with report path, configuration/result/limits, next decision and commit SHA. llm-training Gitea #1 coordinates milestones; model-specific issues are in llama.cpp. GitHub mirrors do not imply mirrored issue numbers. Preserve failures and avoid per-poll comments. New candidates require triangulated evidence and explicit admission, not a popularity claim.

# Active coding-agent milestones — December 3, 2026

The owner defined the main target as a local harness, including Hermes if it qualifies, that works on code, tests and configured Gitea contributions with a Codex-like working loop, with little repeated instruction. Read https://github.com/SickProdigy/llm-training/blob/main/docs/coding-agent-milestones.md and https://github.com/SickProdigy/llama.cpp/blob/main/docs/coding-agent-research-20261203.md before new planning. Model preferences are not restrictions; community fine-tunes, alternate clients and better context/tool integration are in scope. Training is optional. Exact model/client selection remains open; use fresh prospectively registered tasks and milestone gates, preserve completed evidence and never replay scored tasks. This documentation/research update launches no GPU runs or services.

# Working on Hermes tool training

Keep this project separate from the owner's production Hermes/llama.cpp and Hermes-Codex. Never start a training job on the production GPU alongside inference. Qualify the actual training PC before a real run. Preserve the owner's 100 GiB storage floor.

Use native local checkout tools for code/tests and configured Gitea for forge operations. Keep raw/private traces, credentials, weights, adapters, caches and checkpoints out of Git. Use the ignored artifact/data directories. Never train on hidden reasoning, failed outcomes mislabeled as successes, or held-out grading answers.

Run `uv run --frozen python -m unittest discover -s tests -v` after relevant changes. Distinguish validator tests, CPU optimizer smokes, actual GPU training, GGUF export and native Hermes quality results. Dependency resolution alone does not qualify training. The included synthetic examples are pipeline fixtures, not real training data or evidence of model correctness.

Pin original checkpoints and dependency/model/tokenizer revisions. Keep the primary shared checkout on main; preserve pending work. For new claims use new independent tasks and honest before/after comparisons. Do not redownload retired models without a specific new rationale.

MiMo training masks must be verified with actual tokenizer offsets and byte-identical inference rendering. Generation blocks inside macros with untracked prefix text can mislabel headers. The qualified template inlines the assistant block and masks role/reasoning delimiters. Standard Qwen3.5 training loaders omit MTP draft heads; use the pinned converter's `--no-mtp` for normal text-decoder exports, then qualify the artifact separately.

NF4-to-dense export must unload the adapter before dequantization, then reload it onto ordinary dense LoRA layers for safe merge. Installed PEFT four-bit merge requantizes its result. Preserve nonpersistent rotary buffers when casting export parameters: `Module.half()` also rounds buffers absent from the saved checkpoint and can change reload logits. Verify saved weights, buffer identity and actual reload logits; the tiny mechanism control does not qualify a pretrained export or agent quality.

For the pinned Qwen3.5 unmerged adapter route, `scripts/export_qwen35_lora_gguf.py` supplies the documented converter no-MTP class flag and verifies the full FP32 adapter payload, shapes and GGUF metadata. Record the chosen base lineage explicitly: an original-source Q6 control differs from the dequantized effective NF4 training base. Packaging or shape compatibility does not establish native application or agent quality.

The native unmerged adapter control passes33/33GPU at98k with f16KV, deterministic off/on/off numerical effect and3/3short synthetic tool-history checks. This is a synthetic compatibility exception to owner production settings, not a quality result or production change. Preserve the original-source Q6 versus effective NF4 base distinction. Stream large-file hashes inside constrained workers.

The main runner now accepts only the explicit `nf4-p100-experimental` recipe with pinned cu126 lock, FP16 compute, exact Qwen4B revision/targets/template and one idle P100. Actual two-update/separate-process resume passes exact64FP32adapter/optimizer/scaler equality; allocator retries recovered in both phases. Keep broader pilots and quality claims separate. Main dense merge/base/export-plan commands reject NF4; use the separately qualified unmerged adapter route. See docs/p100-nf4-training.md.

Current reviewed data handoff is `data/private/handoffs/curated-components-discovery-owner-profile-20261201` (11components,10train/4families,1Auto-Buddy development-loss). Only a read-only Git/account/upstream discovery component was added; the prior10records and all12benchmark exclusions are unchanged. The terminal owner description overlay is explicitly sourced/disclosed; arguments/results and parameter schemas remain actual. No training has used the new bundle. See reports/current-mcp-discovery-component.json.

Latest reviewed handoff is `data/private/handoffs/curated-components-hydra-20261201`:12components,11train/5families,1Auto-Buddy development-loss. New `hydra-missingconfig-pickle-development` is training data, not an unseen test. Its exact upstream whole-errors-module/native red-green control passes28fixture tests, with attribution and offset masks verified; no full Hydra/Ray or autonomous workflow claim. Prior11records and12reserved benchmark exclusions remain unchanged. No training has used this latest bundle.

The first16-update exploratory NF4 pilot is prospectively registered in docs/pilot16-prospective.md. Keep final step16 selection fixed. New `nicotine-example-local-echo-command-v1` and slash descendants are excluded from SFT/loss (13reserved families); it is a local-only echo feature, distinct from session status. Actual operator/core/negative/forge controls must pass before actor exposure; registration is not qualification or a model win.

## Public documentation links

Use verified public `https://github.com/SickProdigy/` mirrors for project links in public documentation. Do not publish private forge URLs or assume issue numbers are mirrored. Keep configured Git remotes, actual Gitea tool routing and frozen machine-readable evaluation evidence unchanged.

Current held-out reservation is17families, including HTTP-error detail/redaction. The fresh reasoning-on Nemotron/Vibe HTTP-error comparison completes without edits or forge work, both unchanged37/71. Do not replay or train on these scored conversations. The separate selected-context39-admission passes actual registered Git/role hooks only after a same-image isolated MCP copy replaces the legacy list_my_repos alias with modern repo_read; production remains unchanged. This is metadata capability admission, not model effectiveness or a new training result. All24models and original production state are preserved.

The full native CLI context-wire admission now passes with static streamed responses (zero actual model inference), correct39schemas and main/aux modes. The independent URL-composition family is reserved and operator-qualified69/69 versus31/69unchanged baseline, eight distinct rejected defect controls and83original tests plus2subtests preserved. Twenty-nine data-validator tests pass; the full94-test run passes in757.539seconds, including slow CPU-library reads. No new model training occurs.
