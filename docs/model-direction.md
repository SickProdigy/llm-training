# Model direction — December 3, 2026

## Owner preferences and intended use

Qwen, DeepSeek and gpt-oss are the owner's preferred model families, based on assistant/chat experience. They do not restrict the search: investigate any family, community fine-tune or client that better serves the coding-agent target. This is a preference, not a claim that they have passed the coding evaluations. The owner prefers less restrictive responses: measure unnecessary refusals on legitimate programming and administration requests separately from coding correctness, tool reliability and truthful completion. An “uncensored” label alone is not a quality or trust rating.

The intended application is practical programming in local checkouts with configured Gitea for upstream issues, personal forks, feature branches, commits and upstream pull requests. Infer the current repository and authenticated roles from available context rather than repeatedly asking the owner or defaulting to GitHub. Public documentation links use the GitHub mirrors; actual forge operations use configured Gitea. Hermes Agent is the primary harness. Alternatives may be researched now and tested later if documented Hermes/P100 limitations or unsuccessful planned candidates justify a comparison.

## Candidate approach

Compare official developer instruction checkpoints with documented community fine-tunes of appealing families. Official Instruct is already instruction-trained and can be the starting point for our own adaptation; raw pretrained Base is a different training commitment. Quantization labels such as Q4/Q6 describe compression, not instruction training. Community quantization and additional community fine-tuning are distinct provenance steps.

| Family or candidate | Position and next question |
| --- | --- |
| Qwen | Primary family to investigate. Compare an original publisher instruction checkpoint with documented adaptations, including retained VibeForged/FableVibes controls. The bounded Qwen 4B training pilot is infrastructure evidence, not selection of the best coding base. |
| DeepSeek | Preferred family to research. Identify an exact checkpoint, lineage and supported architecture that can meet the hardware/context target. A distill may use another family's architecture; name both explicitly. No new candidate is selected or downloaded by this note. |
| gpt-oss | Preferred family with retained 20B MXFP4 weights. Qualify current tool/history parsing before another coding trial; older parser failures are not proof that the family cannot code. Reuse existing weights. |
| Granite 4.2 8B Q6 | Download complete with size/hash verified, not yet GPU/agent-qualified. Useful official comparison, not the predetermined winner or training base. |
| Other families | Keep evidence-backed alternatives available; preference does not exclude a clearly stronger result. Avoid acquisition without a specific question and storage admission. |

Review publisher, parent revision, training-data/method disclosures, license and artifact hashes. We have not established that VibeForged is malicious or audited its complete training provenance. Neither official origin, reputation, a hash nor our own fine-tuning guarantees absence of unwanted learned behavior.

## Evaluation principles

Prefer the 16 GiB P100 with weights and useful large context mostly on GPU. The original roughly 8 GB model-file target is a sizing preference, not proof of runtime fit. Record actual GPU placement, context/cache and host RAM use. CPU spillover remains an explicit measured tradeoff rather than a hidden default. The 2070 and 5080 need separate hardware qualification.

Start with provenance, template/parser, tool-history and memory checks. A short initial screen is not a universal coding deadline. Longer coding runs are welcome when they answer a defined question and preserve useful evidence. Declare task-appropriate limits before exposure; record useful progress and stop for safety limits or sustained unrecovered failure. A slow correct result counts as a success with its cost reported.

Use fresh tasks and independently verify behavior, immutable original tests, meaningful regression coverage, documentation and actual issue/fork/commit/PR effects. Preserve exact model/runtime/settings/source, observable tool trajectories, diffs, timing, resource use and termination reason. Separate serving/MCP/harness failures from model outcomes; interruptions are not completed quality comparisons. No model is yet validated as a reliable production replacement. Keep completed scored conversations and all seventeen reserved task families and descendants out of training/loss; never replay them for improved scores.

## Training and next decision

Choose whether and what to adapt after comparing useful candidates. Reviewed successful workflow examples may become training candidates after provenance and exclusion review. Failed attempts remain diagnostic evidence, not positive targets; hidden reasoning stays excluded. Retrieve changing repository facts and bot-command documentation from current sources. Inference fit does not qualify training hardware. The [coding-agent milestones](coding-agent-milestones.md) define the next staged work; this documentation update itself launches no model runs or training.

The main target is now explicit: a local coding-agent harness with a Codex-like working loop that completes programming tasks and configured Gitea contributions with little repeated instruction. The [milestone board](coding-agent-milestones.md) defines compatibility, contribution, repeatability, harness usability and optional training gates. Exact model/client selection remains open. Historical reports and frozen protocols remain evidence for their original runs, not active queues.

## SickGaming adaptation candidate

Configured llm-training issue #3 tracks an optional SickGaming coding-agent experiment. Start from a pinned official Qwen instruction checkpoint and use independently sourced, reviewed examples of our checkout, testing and Gitea workflow. Compare the result with the unchanged official model and mliu444’s SWE-GRPO 9B under the same Hermes profile. Use fresh projects to grade the code, tests, remote PR and final report. Reserve the scored tasks and their variants from training. Consider reinforcement learning with verifiable outcomes only after a supervised pilot demonstrates a measurable gap. The issue records the lineage, dataset and compute questions for that decision.
