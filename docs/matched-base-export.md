# Compare the adapter with its exact base

A publisher's GGUF can differ in checkpoint revision, tokenizer, chat template, EOS metadata, converter, text/vision/MTP scope and quantization recipe. Keep that useful practical reference separate from a controlled base/adapter comparison.

The current two-update Qwen3.5-4B experiment uses original revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, FP16 model loading, pinned converter `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`, `--outtype f16 --no-mtp`, then Q6_K with four quantizer threads. The selected template SHA256 is `dcf9b1e90b26fabb029ff380ff2cda9f9bb5c0de4d8886fa230ba402b5533ac8`. Preserve the original trained export and its merge receipt.

For a matching base export, create a new source view that links the original immutable checkpoint shards and index, while copying the trained export's tokenizer, selected chat template, generation metadata and normalized model configuration. Verify the original shard hashes against the acquisition/training receipt. This loads no adapter and copies no learned weights into the base view. The converter casts original BF16 weights to F16; do not claim a second full HF save/merge was performed.

Run the same conversion and quantization commands with fresh output names:

```sh
python /path/to/pinned-llama.cpp/convert_hf_to_gguf.py /path/to/base-view \
  --outfile /path/to/base-f16.gguf --outtype f16 --no-mtp
/path/to/pinned-llama.cpp/build/bin/llama-quantize \
  /path/to/base-f16.gguf /path/to/base-Q6_K.gguf Q6_K 4
```

Use an offline CPU-only helper with immutable source mounts, no GPU devices, fixed package versions and explicit memory/storage bounds. Reserve space for both outputs plus margin before starting; preserve at least100GiB on every filesystem and monitor Docker root separately. Do not overwrite existing outputs or restart a conversion merely because observation times out.

Afterward verify actual tensor names, shapes/types, EOS and template bytes against the trained GGUF, and record which tensor bytes differ at F16 and Q6. A recipe match alone is insufficient. Qualify actual CPU loading separately from GPU/context and native Hermes behavior. A one-token plain-text smoke establishes neither tool calling nor a specialization benefit.

Status on November30: matched-base conversion is running under these controls. Conversion, quantization, actual artifact comparison, CPU load and postflight still require terminal receipts before being reported as passed. The existing trained export has already passed its separate bounded CPU smoke. No model is promoted.
