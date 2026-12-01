# P100 NF4/QLoRA follow-up — November 30

Full-model QLoRA remains unqualified. The existing cu126/bitsandbytes0.49.0 stack already passed a tiny physical P100 NF4 forward/backward and two FP32 adapter updates; checkpoint/resume and pretrained quantized-model fit remain unqualified. The bounded pretrained FP16 LoRA run and production inference stack remain separate. See the evidence reconciliation below.

The current [bitsandbytes installation table](https://huggingface.co/docs/bitsandbytes/installation) lists Pascal/P100 compute capability 6.0 for NF4/FP4 and 8-bit optimizers. Its Linux x86-64 CUDA 11.8–12.6 binaries include `sm60`; The listed Linux CUDA 12.8 and 13.0–13.2 binaries omit it. LLM.int8 requires capability 7.5, so that feature must not be used as a proxy for NF4 support. These documentation claims were checked on November 30; pin and inspect the actual wheel before qualification.

The [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization) describes loading a four-bit HF base and training LoRA adapters after `prepare_model_for_kbit_training`. The P100 candidate would need FP16 compute, not the guide's BF16 example. NF4 training does not mean training a GGUF file. A final adapter would still need an exact-original-base merge and independently qualified GGUF export/runtime comparison.

A sensible bounded sequence is:

1. Pin a bitsandbytes build containing CUDA 12.6/`sm60`, in an isolated derivative of the already qualified cu126 environment. Keep the normal cu132 route and production environments unchanged.
2. On an idle GPU, qualify tiny NF4 forward/backward plus FP32 LoRA updates and checkpoint/resume. Do not cohost with inference. A tiny pass proves kernel/software eligibility only.
3. Measure an existing full 4B checkpoint first, including prepared-token fidelity, explicit FP16 compute/scaling, model placement, actual 4k training memory, finite gradients and resumed-versus-uninterrupted equality.
4. Consider the larger candidate only after software/hardware and storage admission. A fit estimate does not establish full-model qualification. Budget source, merge/export and working files before acquiring a larger HF checkpoint, preserving at least 100 GiB on every filesystem.
5. Compare useful training on the current-tool corpus against its exact original base on independent Hermes/Gitea tasks. Ten components are a seed, and a kernel pass or lower training loss cannot establish better coding.

NF4 may provide a way to investigate a larger trainable base without buying a GPU, but actual full-model fit, stability and agent benefit remain unproven. The 2070/5080 options still require inventory and actual qualification on those PCs.

## December1 wheel admission, CPU inspection only

The [official PyPI0.50.2 release metadata](https://pypi.org/pypi/bitsandbytes/0.50.2/json) pins `bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl` at43,139,553bytes, SHA256 `55348a9a4a21bfd99cf8c7b32fe67b4030ae5c2a05738e03c1747f65fa6ec283`. The downloaded bytes match; ZIP inspection confirms `libbitsandbytes_cuda126.so` is present. [Admission evidence](../reports/p100-nf4-wheel-admission.json) records all packaged shared libraries and the storage reserve.

The wheel is retained in the ignored `docker-containers2/llama.cpp/.git/hermes-mimo-local-20261127/p100-nf4-wheel-admission-20261201` directory on the same filesystem as llama.cpp. It was not installed or imported; no existing environment, production image, driver or training checkpoint was changed. Compiledsm60target support, actual P100 kernels, finite training updates, save/resume and full-model fit remain unqualified. CUDA126in a filename is insufficient evidence.

The official installation table was rechecked onDecember1 and still lists sm60 for LinuxCUDA11.8–12.6, separately from newer toolkit targets. Next use only an isolated derivative of the already qualified cu126 environment, pin this wheel, then run the bounded kernel/update/resume control on an idle GPU. Do not cohost it with inference. No additional model download is needed for that tiny control.

## December 1 reconciliation: retain the already tested 0.49 stack

The newer wheel note overlooked [existing physical kernel evidence](../reports/p100-cu126-gpu-kernel-qualification.json). All six original private evidence hashes were rechecked against the retained probe, controller, results, terminal, preservation and cleanup files. The actual probe used `bitsandbytes0.49.0` in the isolated CUDA12.6 stack, a frozen NF4 `Linear4bit(64,64)`, FP16 input/compute and FP32 rank4 adapter tensors. Two optimizer steps had finite input/adapter gradients and changed both adapter tensors. [Reconciliation receipt](../reports/p100-nf4-evidence-reconciliation.json).

This is a tiny matrix prerequisite, with no model loader, checkpoint/resume or full training-context qualification. It does establish that the original stack need not be upgraded merely to repeat the same NF4 kernel question. Keep the qualified0.49 environment unchanged; the downloaded0.50.2 wheel remains optional and uninstalled. Next qualify NF4 adapter/optimizer save/resume in a fresh bounded artifact, then the retained pretrained4B checkpoint's quantized loader, actual4096-token memory/stability and exact data masks. Run only after the current inference cohort, with service restoration and reserve checks. No additional HF model download is needed for either of these next gates.

### Pending checkpoint probe

`scripts/qualify_nf4_resume.py` is a bounded standalone control, separate from the main trainer, which still rejects QLoRA. Syntax and CLI checks pass; **the new probe has not yet executed on GPU**. It pins the existing lock/package versions and exact CUDA126 bitsandbytes binary. Three sequential worker processes run uninterrupted two steps, stop after one step, and reload that checkpoint for step two. The final comparison requires exact equality of packed NF4 weights and quantization state, FP32 adapters, AdamW state, RNG state and loss history. Workers reject a non-P100, a changed stack or a GPU with less than95percent free memory.

After operator reservation and fresh preservation capture, use the existing isolated Python environment, not the main CPU environment:

```sh
artifacts/p100-cu126-install-20261129/environment/bin/python -B   scripts/qualify_nf4_resume.py artifacts/SELECT-A-FRESH-NF4-RESUME-PATH   --dependency-lock-sha256 31a5c275d4445e4646f00b4c70fd2e7a8516d59a89267c0b1a3e92b2ea08b989
```

This command does not pause or restore services itself. Run it only under the qualified detached supervisor with a reserved idle GPU, pinned mounts, memory/swap/deadline limits and preservation/restore checks. A pass will establish tiny checkpoint mechanics only; pretrained HF quantized loading, full4096-token training fit and useful agent behavior remain separate gates. The tiny control uses random data, not held-out task traces.
