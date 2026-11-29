# Qualify the actual training PC

The production P100 inference server is not the selected training machine. Its working inference stack stays unchanged. Inventory the dedicated friend/workstation PC first; GPU model names and VRAM estimates do not qualify a pretrained training run.

## Inventory and device prerequisite

On an idle, dedicated training PC with the pinned training environment installed:

```bash
uv run --frozen --extra train hermes-train hardware
uv run --frozen --extra train hermes-train check-device --dtype bf16
```

`hardware` is read-only inventory. `check-device` actively allocates tiny tensors on the current CUDA device: a32x64 input and64x64 parameter, two selected-dtype matrix/backward operations and two FP32 AdamW updates. It requires finite loss, gradients and weights, and an actual parameter change. It downloads no weights and reads no training data. It does not select a CPU fallback, alter services or reset device-wide memory statistics. Use `CUDA_VISIBLE_DEVICES` on that training PC to select the intended GPU before starting Python.

The BF16 route requires native support using `including_emulation=False`; [PyTorch's documented API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html) otherwise defaults to including emulation. FP16/FP32 are explicit diagnostic options, not automatically substituted training configurations. Any changed dtype needs its own declared model/training qualification.

A passing report contains `device_prerequisite_passed=true` but deliberately keeps `training_hardware_qualified=false`, `model_fit_tested=false` and `pretrained_weights_loaded=false`. A missing CUDA runtime, unsupported native BF16, kernel error, non-finite result or ineffective update stops the command. A CPU-only software test exercises the math implementation; it is not a GPU pass.

The training runner repeats this prerequisite before tokenizer/model loading on every non-CPU invocation, including resume. Separate `device-prerequisite-*.json` receipts retain each invocation's device/runtime evidence. CPU pipeline smokes skip the CUDA prerequisite. A failed prerequisite never reaches pretrained model loading. A separate [actual resume negative check](../reports/device-resume-contract-negative.json) changes only the device-source hash in a copied tiny CPU run contract and confirms rejection before tokenizer/model loaders, preserving the original completed smoke.

## Full-model qualification remains separate

Before a useful training run, bind the exact model revision, dependency lock, tokenizer/template, reviewed dataset split, LoRA targets/rank, dtype, sequence length, batch/accumulation and checkpoint policy. On the actual idle training PC, a bounded model-specific qualification must demonstrate:

1. Exact loader and model/adapter construction on the intended device, with no unintended CPU offload.
2. Finite forward/backward and actual adapter optimizer updates at the intended context and batch, preserving the reviewed labels.
3. Successful save and resume with optimizer/RNG state and the same run contract.
4. Measured GPU peak and available headroom during training and save/resume, plus host RAM/swap and output/cache disk reserves. Preserve at least100GiB free; real-model configs budget additional admission headroom.
5. A clean terminal job and retained reproducible receipts. No OOM, failed kernel or estimate-only result is a qualification.

The tiny device command establishes none of those full-model fit claims. Existing tiny random-model CPU/save/resume/GGUF smokes also establish software mechanics only. Compatible training hardware and the full-model bounded run are still pending. Do not start the actual pretrained pilot on the shared P100 while production inference is running, or present an unmeasured16GB/8GB GPU as fitting a specific pretrained training setup.
