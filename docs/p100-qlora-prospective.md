# P100 NF4 and QLoRA qualification

The existing CUDA12.6/bitsandbytes0.49.0 stack passes tiny physical NF4 forward/backward, finite FP32 adapter updates and separate-process checkpoint/resume on the P100. The retained pretrained4B NF4 loader now passes GPU-only placement and FP32 LoRA checks. Intended-context optimizer/save-resume fit and useful agent quality remain unqualified. The main trainer still rejects QLoRA.

## Qualified evidence

- [Original physical kernel control](../reports/p100-cu126-gpu-kernel-qualification.json): frozen NF4 64-by-64 linear layer, FP16 compute, rank4 FP32 adapters, finite input/adapter gradients and two updates. [Six original evidence hashes rechecked](../reports/p100-nf4-evidence-reconciliation.json).
- [Checkpoint qualification](../reports/p100-nf4-checkpoint-qualification.json): three processes run uninterrupted two updates, save after one update, then load and complete update two. Packed NF4 weights/quantization state, adapters, AdamW, CPU/CUDA RNG and losses match exactly. Independent CPU weights-only loading and canonical per-tensor hashes verify the actual artifacts and optimizer step counters.
- The pinned stack is Torch2.14.0+cu126, bitsandbytes0.49.0 and the existing [separate lock](../experiments/p100-cu126/uv.lock). Its CUDA126 binary SHA256 is `f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413`. Keep this environment unchanged.
- The GPU control runs serially with inference paused and restores the original services before grading. All23models, profiles/credentials, owner edits, staging and independent Hermes-Codex pass preservation. Study swap remains zero and every filesystem retains100GiB.

These are tiny random-matrix prerequisites. They do not establish an HF model loader, a4096-token training run, export correctness or improved Hermes behavior. The [bounded pretrained4B FP16 LoRA qualification](../reports/p100-qwen35-4b-bounded-training.json) is a separate tested recipe.

## Repeatable probe

`scripts/qualify_nf4_resume.py` requires the content-pinned isolated environment and a fresh output. It refuses changed package/binary pins, a non-P100 or a GPU with less than95percent free memory. It does not reserve or restore services itself; run it under the qualified detached supervisor with explicit mounts, memory/swap/deadline limits and full preservation checks.

```sh
artifacts/p100-cu126-install-20261129/environment/bin/python -B \
  scripts/qualify_nf4_resume.py artifacts/SELECT-A-FRESH-NF4-RESUME-PATH \
  --dependency-lock-sha256 31a5c275d4445e4646f00b4c70fd2e7a8516d59a89267c0b1a3e92b2ea08b989
```

The optional `--phase preflight` is the CPU-only exception to the module's general GPU-reservation guidance. Run it in a CPU container with no GPU device nodes, the existing environment read-only and a separate writable output. It records dependency, import and binary-hash stages without allocating GPU training tensors. The actual CPU preflight passes in127.64seconds, with production services never paused.

An initial controller had a snapshot-path mismatch before GPU reservation. The next attempt hit its180-second first-worker deadline without phase telemetry. Both failures and their original sources remain preserved; the exact timeout stage is unknown. During the later instrumented CPU preflight, process observations show file-page waits while read bytes advance. That is evidence of file-read delays in that preflight, not proof of the earlier timeout's exact cause. After preflight, the GPU checkpoint control passes without increasing the180-second worker or900-second total limits. The report pins the exact successful probe source.

The [optional0.50.2 wheel admission](../reports/p100-nf4-wheel-admission.json) remains a download/CPU-inspection receipt only. That wheel is uninstalled and is not needed for the qualified0.49 route. No new packages, model weights, production driver or configuration changes were needed for these controls.

## Remaining gates

1. The [retained pretrained4B NF4 loader](../reports/p100-qwen4b-nf4-loader-qualification.json) now passes source/mask admission, correct vision/head exclusions, GPU-only placement and64FP32LoRA tensors. Actual optimizer/scaling and full-window behavior remain next.
2. Measure the intended4096-token forward/backward, finite optimizer updates and checkpoint/resume, including actual GPU and aggregate host-memory peaks. Do not infer fit from the tiny matrix or the separate FP16 recipe.
3. Only then consider a larger HF base after storage and hardware admission. Budget source, merge/export and work files above100GiB reserves; do not download a larger checkpoint from an estimate alone.
4. Train on broader reviewed demonstrations, merge into the exact original base, qualify GGUF export/runtime and compare fresh independent Hermes/Gitea behavior against a matching baseline. The ten-component seed and lower loss alone cannot prove useful specialization.

NF4 training uses HF checkpoints, not GGUF weights. The2070/5080 alternatives still need inventory and actual qualification on those PCs. Never cohost training with production inference.

## Retained full4B loader passes

[Physical loader receipt](../reports/p100-qwen4b-nf4-loader-qualification.json):248text linear modules use NF4 with FP16 compute,98vision linear modules and the language head are excluded, and all parameters including64FP32LoRA tensors stay on CUDA0. Peak Torch allocated/reserved memory is6.51/6.62GiB. This is loader memory, not a4096-token training peak. No optimizer update runs in this probe.

The first GPU attempt loaded weights but failed its exclusion guard: the installed Transformers matcher treats a bare `visual` pattern differently from the nested `model.visual` prefix. The original failure is preserved. A CPU instance of the actual architecture on the meta device verifies corrected exclusions before the successful GPU attempt. All nine training and one development-loss record pass the existing4096-token masks/source admission; no benchmark data is introduced.

The [standalone probe](../scripts/qualify_qwen4b_nf4_loader.py) and [reference policy](../experiments/p100-cu126/qwen35-4b-nf4-loader.example.json) reproduce the admission/load sequence. Replace the model path with the retained exact snapshot and supply the verified private-data handoff. Its source-manifest pin rejects different files. Run `--phase admit` without GPU device nodes, then `--phase load --admission PATH` only in the reserved-GPU supervisor. The tested policy uses server-local absolute paths; the reference changes only path placeholders. The main trainer remains unchanged and rejects QLoRA.

The successful run spent501seconds importing GPU libraries and41seconds loading the HF weights. Passive device metadata places the installed training environment on rotational device`sdm` and retained weights on non-rotating device`sdh`. File-read waits/counters were observed during import. This supports investigating a byte-identical faster-runtime copy; it is not a GPU-speed or agent-quality measurement. Budget that copy above100GiB reserves, preserve the original environment and verify every copied byte before another test.

The loader uses only retained weights and bounded reports, with an explicit101GiB output-filesystem floor and100GiB Docker-root reserve plus32MiB margin. The generic training/download/export policies remain unchanged at their larger admission floors. Full optimizer/checkpoint output needs its own prospective budget.
