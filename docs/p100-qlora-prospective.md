# P100 NF4/QLoRA follow-up — November 30

This is a documented eligibility lead, not a qualified training path. The existing bounded P100 FP16 LoRA run and the production inference stack remain separate. No NF4 kernel, quantized-model training, save/resume, merge or GGUF quality claim follows from this note.

The current [bitsandbytes installation table](https://huggingface.co/docs/bitsandbytes/installation) lists Pascal/P100 compute capability 6.0 for NF4/FP4 and 8-bit optimizers. Its Linux x86-64 CUDA 11.8–12.6 binaries include `sm60`; The listed Linux CUDA 12.8 and 13.0–13.2 binaries omit it. LLM.int8 requires capability 7.5, so that feature must not be used as a proxy for NF4 support. These documentation claims were checked on November 30; pin and inspect the actual wheel before qualification.

The [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization) describes loading a four-bit HF base and training LoRA adapters after `prepare_model_for_kbit_training`. The P100 candidate would need FP16 compute, not the guide's BF16 example. NF4 training does not mean training a GGUF file. A final adapter would still need an exact-original-base merge and independently qualified GGUF export/runtime comparison.

A sensible bounded sequence is:

1. Pin a bitsandbytes build containing CUDA 12.6/`sm60`, in an isolated derivative of the already qualified cu126 environment. Keep the normal cu132 route and production environments unchanged.
2. On an idle GPU, qualify tiny NF4 forward/backward plus FP32 LoRA updates and checkpoint/resume. Do not cohost with inference. A tiny pass proves kernel/software eligibility only.
3. Measure an existing full 4B checkpoint first, including prepared-token fidelity, explicit FP16 compute/scaling, model placement, actual 4k training memory, finite gradients and resumed-versus-uninterrupted equality.
4. Consider the larger candidate only after software/hardware and storage admission. A fit estimate does not establish full-model qualification. Budget source, merge/export and working files before acquiring a larger HF checkpoint, preserving at least 100 GiB on every filesystem.
5. Compare useful training on the current-tool corpus against its exact original base on independent Hermes/Gitea tasks. Ten components are a seed, and a kernel pass or lower training loss cannot establish better coding.

NF4 may provide a way to investigate a larger trainable base without buying a GPU, but actual full-model fit, stability and agent benefit remain unproven. The 2070/5080 options still require inventory and actual qualification on those PCs.
