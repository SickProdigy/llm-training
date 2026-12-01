# Experimental P100 NF4 training

The main runner has a deliberately limited `nf4-p100-experimental` mode. Its [actual main-runner two-update/separate-process-resume qualification](../reports/p100-portable-nf4-training.json) passes, including exact all64adapter/optimizer/scaler equality. An independent CPU audit verifies the saved adapter tensors. The separate full4096-backward qualifier and native unmerged adapter control are additional evidence. This does not establish a useful specialization or longer-run stability.

Use the pinned `experiments/p100-cu126` environment, Qwen3.5-4B revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, one idle P100, FP16 compute and FP32 rank16 adapters. The recipe excludes the vision tower and output head from NF4 and vision parameters from LoRA. It checks the actual248quantized text layers and the qualified CUDA binary. Other cards, revisions, adapter targets and longer training windows require their own qualification.

Copy `configs/qwen35-4b-p100-nf4.json` to a run-specific configuration. Point `model_id` at the retained checkpoint directory and add its `local_source_sha256` manifest pin, or use the pinned source already present in the Hugging Face cache. Weight loading is offline. Keep4096tokens, accumulation4 and the qualified template; training context differs from inference context. Choose an output location that preserves at least100GiB free on every participating filesystem. Reserve the GPU before executing training; the command does not manage Docker services.

With the qualified environment's Python:

```sh
python -m hermes_training.cli plan run-config.json reviewed-prepared-data
python -m hermes_training.cli train run-config.json reviewed-prepared-data fresh-run
python -m hermes_training.cli train run-config.json reviewed-prepared-data fresh-run --resume fresh-run/checkpoint-1
```

The resume command requires the same source code, configuration, package lock and prepared data. It restores optimizer/scaler/RNG state. A two-update qualification recipe is supplied; changing its duration starts a different run contract. Broader reviewed successful trajectories and fresh held-out evaluation remain necessary before interpreting any pilot as an improvement.

Pinned TRL casts quantized-model adapters to BF16 during initialization. The runner snapshots the original FP32 tensors and restores their exact bytes before optimizer creation. Casting the rounded BF16 values back to FP32 would lose information. Checkpoints save adapters without the large embedding matrix.

`merge`, `base-checkpoint` and `export-plan` reject NF4 runs because the effective NF4 training base differs from the original dense checkpoint, and the paired dense merge has not passed its numerical gate. Use the separately qualified `scripts/export_qwen35_lora_gguf.py` unmerged adapter route. Record the chosen native base lineage and qualify the new adapter in llama.cpp before agent comparisons. The prior control used an original-source Q6 base; it did not establish numerical identity to the effective NF4 base.
