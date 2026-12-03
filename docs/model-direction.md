# Model direction — December 3, 2026

## Owner preferences and intended use

Qwen, DeepSeek and gpt-oss are the owner's preferred model families, based on assistant/chat experience. This is a preference, not a claim that they have passed the coding evaluations. The owner prefers less restrictive responses: measure unnecessary refusals on legitimate programming and administration requests separately from coding correctness, tool reliability and truthful completion. An “uncensored” label alone is not a quality or trust rating.

The intended application is practical programming in local checkouts with configured Gitea for upstream issues, personal forks, feature branches, commits and upstream pull requests. Infer the current repository and authenticated roles from available context rather than repeatedly asking the owner or defaulting to GitHub. Public documentation links use the GitHub mirrors; actual forge operations use configured Gitea. Hermes is the familiar evaluation client, not the only eventual client.

## Candidate approach, not a finalized goal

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

Choose whether and what to adapt after comparing useful candidates. Reviewed successful workflow examples may become training candidates after provenance and exclusion review. Failed attempts remain diagnostic evidence, not positive targets; hidden reasoning stays excluded. Retrieve changing repository facts and bot-command documentation from current sources. Inference fit does not qualify training hardware. No new training, production switch, model deletion or experiment launch follows from this documentation update.

The next goal has not been agreed. The starting proposal is to identify exact candidates in the preferred families, resolve compatibility blockers, then compare real Gitea coding tasks before choosing further training. This supersedes wording that implied an official-only selection, Granite-first priority or universal five-minute coding limit. Historical reports and frozen protocols remain evidence for their original runs, not active queues.
