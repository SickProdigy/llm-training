# Primary sources checked November 27, 2026

- [MiMo V2.6 Distill Qwen 9B publisher](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B): instruction checkpoint and agent/coding SFT provenance. Publisher benchmarks are not our P100 results.
- [Official ggml GGUF](https://huggingface.co/ggml-org/MiMo-V2.6-Distill-Qwen-9B-GGUF): official artifact/template reference and interim conversion-template patch.
- [Public bartowski quantizations](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF): candidate public Q6; filesize is not proof of GPU fit.
- [TRL SFT trainer](https://huggingface.co/docs/trl/sft_trainer): tool-call conversations, tools column, prompt/completion masking, PEFT integration and checkpoint training.
- [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora): adapters, rank and target-module configuration.
- [Qwen3.5 Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5): architecture and loader support.
- [Unsloth Qwen3.5 training](https://unsloth.ai/docs/models/qwen3.5/fine-tune): implementation-specific BF16 memory estimates and QLoRA caution. This repository currently implements a plain TRL/PEFT runner, not a qualified Unsloth backend.

Package versions and transitive wheels are pinned in `uv.lock`. Resolution proves dependency compatibility according to package metadata; it does not prove CUDA/kernel compatibility or model quality.
- [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/): distinct CPU/CUDA indexes and mutually exclusive extras. The selected 2.15.0 CUDA artifact is in the cu132 index; CPU and GPU variants are separate lock entries.


Hardware compatibility rechecked November28,2026:

- [NVIDIA CUDA13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html#deprecated-architectures): CUDA13removes Pascal offline-compilation/library support;13.2does not target the P100 architecture.
- [NVIDIA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html): CUDA13.xrequires the580driver series or newer for ordinary minor compatibility. The observed535driver does not satisfy it. A forward-compatibility package is not part of this qualified setup. These findings concern the declared cu132 training extra, not the separate existing CUDA12 inference image.
