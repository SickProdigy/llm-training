# Experiment reports

These JSON files are the detailed evidence, not the main reading path. Start with [current status](../docs/current-status.md). Report filenames remain stable because guides, scripts and recorded experiments refer to them.

## Model and agent results

| Report | What it answers |
| --- | --- |
| [URL-composition comparison](localai-base-url-comparison.json) | Latest completed review: MiMo regresses; Vibe is environment-interrupted. |
| [Pilot echo comparison](pilot16-echo-comparison.json) | Did the small training pilot improve behavior? |
| [HTTP-error comparison](localai-http-error-comparison.json) | Did reasoning-enabled Nemotron or retained Vibe complete the coding/forge task? |
| [Visible-response comparison](localai-visible-response-comparison.json) | What happened in the preceding independent coding task? |
| [URL-task registration](localai-base-url-prospective.json) | What was registered before the latest comparison? This is not its final score. |

## Training and export evidence

- [Reviewed training components](curated-hydra-pickle-component.json)
- [P100 NF4 training qualification](p100-qwen4b-nf4-training-qualification.json)
- [Checkpoint/resume qualification](p100-nf4-checkpoint-qualification.json)
- [Fixed 16-update pilot](p100-nf4-pilot16-result.json)
- [Native adapter application](p100-qwen4b-native-lora-runtime.json)
- [Matched-base GPU qualification](qwen4b-matched-pair-GPU-qualification.json)

## Infrastructure evidence

- [Actual actor workspace admission](actor-workspace-qualification.json)
- [Supervised cleanup and restoration](supervised-episode-qualification.json)
- [Automatic project/forge context admission](selected-context39-admission.json)
- [Full native CLI context-wire check](selected-context39-cli-wire.json)

Hardware fit, a correctly formed call, a resumed checkpoint and a useful coding result are different findings. Check each report's scope and limitations. Failed attempts and prospective registrations remain evidence; they are not successful training examples.

Private reports and raw traces stay ignored. Older results remain available in this directory and in the [serving repository's evaluation history](https://github.com/SickProdigy/llama.cpp/tree/main/evaluations).
