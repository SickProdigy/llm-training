# Larger MoE inference after current hardware qualification

Owner supplied [Lewis Studio's 35B/16GB CPU measurement](https://lewisstudio.neocities.org/moe-35b-16gb) on 2026-11-30. Keep this as a follow-up to the current corrected Qwen4B training qualification; no model download or production change is authorized by this note alone beyond the existing research/test goal.

The author reports Qwen3.6-35B-A3B at IQ2_XXS on an i5-6500T/16GB CPU-only box: about6tokens/s, about12.2GB process RAM, and roughly106seconds for an initial2,000-token prompt. This is one run at4K context with thinking disabled. The author explicitly did not evaluate answer quality. It supplies a capacity/throughput lead, not evidence of tool reliability or large-context fit.

The current23-model retained inventory includes14B-A3B FableVibes/VibeForged variants, already MoEs, and no35B variant. Check historical retirement/testing records before downloading: absence from the retained set does not prove it was never tried.

## Proposed experiments

1. Review a pinned35B-A3B checkpoint and tokenizer/tool template. Compare higher-quality available public quantizations before choosing a heavily compressed2-bit version. The [current publisher tree](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) lists IQ3 variants around13GB and IQ4 variants around18–20GB; these are changing decimal file sizes, not measured P100 VRAM requirements. Pin revision/file SHA before acquisition.
2. Measure a GPU-first IQ3 configuration if weights, intended context and workspace fit with headroom. Preserve the desired context in the result; fitting4K does not qualify98K.
3. Compare an IQ4 configuration with bounded host-RAM expert storage against IQ3, preserving the owner's approximate8GB overspill preference. Keep attention/other eligible work on the GPU where measured beneficial. Measure prompt ingestion, decode, total workflow time, VRAM, host memory and swap separately.
4. Review expert caching in the actual pinned llama.cpp build. [Current upstream server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) exposes `--n-cpu-moe`, `--cpu-moe`, `--moe-cache-mib` and `--moe-cache-cpu-share`. Upstream availability does not establish support/performance in the installed image or on Pascal. Qualify any build separately and preserve production.
5. Compare real Gitea issue/fork/code/test/commit/PR completion and truthful documentation against the retained default, with independent tasks and identical authorized scope. Throughput alone cannot select a winner. Keep source/license/template revisions, actual native tool calls, published readback, terminal state and preservation receipts.

This route changes inference placement/quantization, not training. It may supply a better base before a longer specialization pilot, but improvement is unproven. Preserve23useful models, credentials, owner pending work, full Codex runtime, the existing staged volume and100GiB reserves. The bounded Qwen4B FP16 training recipe has now passed two updates and exact resume; broader training and agent quality remain unqualified.


## Current metadata and installed capability check (2026-11-30)

[Prospective admission](../reports/larger-moe-inference-prospective.json) binds
publisher revision`a483e9e6cbd595906af30beda3187c2663a1118c`. The retired
22,360,456,160-byte Q4_K_XL has the same published SHA as before; no new
evidence rehabilitates its old coding results. The different IQ3_S artifact
is13,676,723,168bytes, SHA`66a3ca888ce13482b40c333db2432c0ebde3a7b13754fc29f0c6f5e89703ec66`.
Only a bounded16MiB prefix was fetched, not the full model.

The complete GGUF metadata parses within that prefix: `qwen35moe`,40blocks,
256experts/8selected, full attention every4layers, context262144, two KV
heads with key/value dimensions256. A one-sequence98304/q4_0 attention-KV
estimate is540MiB, excluding recurrent state, weights, compute buffers and
CUDA overhead. This improves the capacity rationale; it does not prove fit.

The actual production binary's read-only `--help` exits0and advertises
`--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib` and`--moe-cache-cpu-share`. No
upgrade was needed to establish flag availability; performance and correctness
remain untested. The candidate priority is a GPU-first IQ3_S attempt if actual
headroom permits, considering IQ3_XXS only if needed. CPU-expert/cache IQ4
variants are separate experiments with a bounded host-memory target.

The completed CPU export leaves about135.84GiB free on the model disk. Recheck reserves and budget additional matched-baseline artifacts before a full download.
A proper candidate still needs measured98k placement/headroom, native tool
history, and fresh independent coding/Gitea behavior versus the retained
default. Neither a smaller file nor advertised cache flags is a quality win.
