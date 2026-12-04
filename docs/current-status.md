# Current status — December 4, 2026

This page summarizes what is established. Detailed receipts remain in [reports](../reports/README.md); they are evidence for specific configurations, not a general model ranking.

| Area | What we know | What remains unproven |
| --- | --- | --- |
| Coding model | Several models fit the P100 and call tools. No replacement production model is validated. | Reliable completion of code, tests, documentation and the Gitea contribution workflow |
| Training data | Twelve reviewed components: eleven training records across five families, plus one development-loss component | A broad corpus of complete successful coding trajectories |
| Data isolation | Seventeen behavioral task families and their descendants are excluded from training and loss | Generalization to genuinely new work |
| P100 training | The separate CUDA 12.6 Qwen 4B route passes bounded updates and checkpoint resume | Longer-run stability, larger models and other GPUs |
| GGUF export | The unmerged adapter route passes packaging and native application checks | A useful agent-quality improvement from training/export |
| Pilot | The fixed 16-update pilot completed; the paired echo comparison found no gain | A trained model that improves the owner's workflow |

## Latest coding evidence

MindForge 27B IQ3_S is the leading supervised Hermes configuration for multi-file work on the dedicated P100. At 64K with a 512-token reasoning budget, it delivered correct journal and release-listing repairs and same-PR updates in 26m 42s and 37m 01s total. Each recovered from a deliberately failed publication. Its uncapped playlist repair also worked after an extended first turn. Stock Qwen completed the playlist pair quickly, missed a keyword-only contract on the journal and opened no release-listing PR. Check the published PR and reported test counts before merging. The broader repeatability and near-250K gates remain open. [Matched multi-file results](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/multifile-supervised.md).

Start with the [model pass/fail matrix](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/README.md#model-passfail-matrix). With the checked PR handoff, stock Qwen3.5 9B Q5 completed a verified Book Search repair in 4m 57s. VibeForged v2 Q4 published a real linked PR and fixed the requested behavior, but its submitted change also broke ordinary searches. In the [separate project-build test](../reports/greenfield-catalog-handoff-20261203.md), VibeForged produced a working, tested catalog program. Codex published the program unchanged after the operator supplied a correctly initialized checkout.

The [64K repeatability trial](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/repeatability-64k.md) tests whether the checked profile can handle fresh repairs, same-PR follow-ups and temporary publication failures. Qwen passed 2/4 strictly and delivered working PRs in 3/4. Converted SWE-GRPO Q5 passed the Book Search admission and then passed 2/4 repeatability cases, with the working catalog follow-up sent to a different PR. Ministral passed 0/2. Each hit the two-miss stopping rule. M3 requires eight successes out of nine and truthful reports. The [milestone board](coding-agent-milestones.md) reserves near-250K work for configurations that pass M2 and M3.

On December 4, stock Qwen and SWE-GRPO Q5 each opened a linked PR and updated the same PR on a follow-up. Both final heads passed all eight independent checks. The two requests took 4m 10s and 4m 18s respectively. The locally converted MindForge 27B IQ3_S also completed a first verified repair on the dedicated P100 in 18m 35s, with all 65 layers offloaded. Continue baseline repeatability testing before training or increasing context. [Same-PR comparison](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/same-pr-continuation.md) · [MindForge hardware and coding result](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/mindforge-64k.md).

## Earlier MiMo comparison

MiMo Q6 reached the URL-fix test's 45-minute deadline. Independent checks found **17/69**, below the unchanged baseline's **31/69**, and two original request tests failed. A personal fork was created, but no upstream issue, committed feature branch or PR was completed. This is not a usable coding result.

Vibe's attempt was stopped by the storage-reserve guard after about six minutes, with source unchanged at 31/69. Treat that interruption separately from model capability. The [completed comparison report](../reports/localai-base-url-comparison.json) preserves both outcomes; neither establishes a usable coding winner. The operator removed the helpers and restored normal services after that comparison.

Automatic repository context and a real compression/resume cycle were observed. These show that parts of the infrastructure work; they do not establish coding correctness.

## Current direction

The owner prefers **Qwen, DeepSeek and gpt-oss**, less restrictive behavior on legitimate tasks, and practical programming/Gitea completion. Official instruction checkpoints and documented community fine-tunes are both candidates. The main target is a local agent harness with a Codex-like working loop and configured Gitea, open to any model family or agent client. See the [milestone board](coding-agent-milestones.md) for the staged plan and [model direction](model-direction.md) for preferences; exact model/client choices remain open.

Long coding evaluations are welcome when they produce useful results and reusable evidence; elapsed time is recorded alongside correctness. Short compatibility checks remain useful before expensive trials. Granite 4.2 8B Q6 passed local coding checks on the P100 and completed neither matched Gitea contribution. No new training or production-model switch has started. The [serving evaluation guidance](https://github.com/SickProdigy/llama.cpp/blob/main/docs/official-publisher-screening-20261203.md) describes the proposed gates; historical plans do not automatically restart old trials.

For a possible different application, see the [SickGaming assistant roadmap](sickgaming-assistant-roadmap.md). Community knowledge and bot-command assistance are a separate use case from autonomous coding.

Hermes remains the primary harness; alternate frameworks are deferred fallbacks after documented Hermes/P100 limitations.

## Research tracking

Model-specific investigations now have persistent llama.cpp Gitea issues #1–#6; llm-training Gitea #1 coordinates milestones and adaptation. See the [P100 candidate tracker](https://github.com/SickProdigy/llama.cpp/blob/main/docs/p100-candidate-tracker.md) for mapping, sources and known limits. This research update performed no new model inference, download or training.

## Preservation

Keep all 24 retained serving models, production credentials and services, useful checkpoints and the 100 GiB storage reserves. Do not train on failed attempts, held-out tasks or hidden reasoning. Only the P100 has been physically qualified for the documented experimental training route; the 2070 and 5080 need their own checks.
