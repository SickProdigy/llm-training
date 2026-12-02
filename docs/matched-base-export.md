# Match the base before attributing adapter improvements

The corrected same-HF-loader control now passes: both F16 and Q6 have32changed LoRA-target tensors, zero non-target tensor differences, and39of40metadata fields identical; only the descriptive model name differs. CPU loading passes. [Actual controlled export](../reports/qwen35-4b-matched-loader-base-export.json). Agent-quality and large-context GPU comparisons remain pending.

The earlier November30 direct-base conversion **passes export and CPU loading but fails admission as an isolated training comparison**. The F16 and Q6 artifacts each differ from the trained export in175tensors:32LoRA-target matrices and143other tensors. No quality gain is established. [Actual receipt](../reports/qwen35-4b-direct-base-export-confound.json).

The original and trained exports use the same checkpoint revision, converter, selected tokenizer/template/EOS and F16/Q6 recipe. Nevertheless the source checkpoint contains mixed BF16/F32 tensors, whereas the HF-loaded/saved trained merge contains F16 for the inspected corresponding tensors. The pinned converter promotes BF16 inputs toF32 before architecture transforms but retainsF16 inputs. Qwen transforms include adding1to normalization weights and exponentiating A_log. These routes can therefore differ outside trained matrices; attribution of every observed difference still needs a matched-loader control.

A defensible no-adapter control must use the same HF model class, exact checkpoint revision, package versions, requested dtype and serialization path as the trained merge, omitting only adapter loading/merging. Save that base in a fresh directory, copy the exact selected tokenizer/template/EOS metadata, and compare its non-target HF tensors with the trained merge before GGUF export. Stop if unexplained non-target differences remain.

Then use converter `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`, `--outtype f16 --no-mtp`, and Q6_K with four quantizer threads for both. Verify actual GGUF tensor names, shapes/types, EOS and template bytes, and record which tensor bytes differ at F16 and Q6. A publisher GGUF remains a separate practical reference because its source/recipe may differ.

Use offline CPU-only helpers with immutable original mounts, no GPU devices, fixed packages and explicit host-memory/storage bounds. Account for temporary HF weights and both outputs before launch. Maintain100GiB on every filesystem and monitor Docker root separately. Never overwrite previous receipts or restart because observation timed out. Retire only specifically identified reproducible task artifacts when needed for space; preserve the original checkpoints, useful models and trained adapter/export.

The completed direct-conversion helper exits0 without OOM, runs a1024-context/plain one-token CPU smoke, preserves all23production models/profiles/credentials/owner work/staging/fullCodex, and is removed exactly. No inference service stops or restarts. Postflight leaves110.44GiB on the model disk and103.89GiB on Docker root. The matched HF-loader control now passes as recorded above. GPU large-context qualification and independent native Hermes base/adapter quality comparison remain pending.

## Reproducible base serialization

`hermes-train base-checkpoint RUN OUTPUT` now shares the merge command's original-source check, model class, requested dtype, revision, safe serialization and selected tokenizer path. It omits `PeftModel.from_pretrained` and `merge_and_unload`. A separate `base-control-receipt.json` records `adapter_weights_loaded: false`, package versions and output hashes. It refuses existing outputs and mismatched adapter/base identity.

The default free-space requirement comes from the unchanged training contract. An explicit `--minimum-free-gib 110` can declare a separate export-stage floor, never below100GiB; both the original and effective limits are recorded. This does not budget the subsequent F16/Q6 files: reserve their peak footprint separately before launching. The command does not modify training settings or automatically convert/quantize.

Status: all90repository checks and four targeted loader/control checks pass; the real pretrained serialization/export/tensor comparison now also passes as recorded above. [Software receipt](../reports/base-checkpoint-software-qualification.json). Do not treat this software change as proof that the143non-target differences are resolved, or as a model-quality gain.

The two invalid direct-conversion GGUFs were retired only after full checksum verification, releasing11.07GiB. The reproducible temporary HF base shards were retired only after successful F16 non-target comparison; receipts/metadata, original checkpoint, trained adapter/export and all23retained production models remain. No production service stops or restarts during this CPU-only qualification.


## Measured P100 runtime follow-up

The [matched Q6 GPU controls](../reports/qwen4b-matched-pair-GPU-qualification.json) now complete: both artifacts load 98,304 context with all 33 layers on GPU, F16 KV cache and no swap. Three synthetic tool/history checks pass for each. At 15,984/79,929 input tokens both return the correct value with an extra assignment prefix, failing the frozen exact-value comparison. Those failures remain unchanged. The probes use direct llama.cpp HTTP, one synthetic tool and nonthinking rendering; native Hermes/Gitea quality and useful training benefit remain unproven. Full owner/Codex/model/profile/source preservation and service restoration pass.

## Full-precision intermediate storage — December 2

The original-source full-precision GGUF intermediate is now archived on the HDD under `artifacts/archived-intermediates/qwen4b-original-source-f16-20261202/` in this repository. Its [verified relocation receipt](../reports/fullprecision-intermediate-archive.json) records exact bytes and SHA256. The old private fast-disk path contains a relocation receipt; historical export receipts remain unchanged. The runtime Q6, adapter and original checkpoints are retained. This recovered fast storage for candidate inference without deleting a useful model. Restoring the full-precision file to the old fast path requires checking the100GiB reserve first. This changes storage only, with no training, quantization or new quality result.
