# Getting started

Run these commands from the **repository root**. Use Python 3.11–3.13 and uv 0.13.10. These initial commands validate tooling and synthetic examples; they do not train or download a model.

```bash
uv sync --frozen
uv run --frozen hermes-train hardware
uv run --frozen hermes-train validate examples/illustrative.jsonl --allow-synthetic
uv run --frozen hermes-train prepare examples/illustrative.jsonl data/prepared/example --holdout example-heldout --allow-synthetic
uv run --frozen hermes-train plan configs/qwen35-4b-lora.json data/prepared/example
```

`hardware` reports an inventory. `plan` checks a proposed run. Neither proves that a model fits or that training will work.

## Choose your next step

1. **Collect and review real data.** Follow [trajectory review](trajectory-review.md). Keep raw material in ignored `data/private/`; use the actual advertised tools and independently verify successful outcomes. The files in `examples/` are pipeline fixtures.
2. **Prepare data with a held-out family.** Follow [data handoff](data-handoff.md) and the [evaluation protocol](evaluation.md). Exclude held-out families and their follow-ups from both training and loss.
3. **Qualify the actual training PC.** Follow [training-PC qualification](training-pc.md) before a real run. A small CUDA check is only a prerequisite; full-model updates, save/resume and export need their own evidence.
4. **Select a recipe.** Read the [configuration guide](../configs/README.md). The regular BF16/CUDA 13.2 recipes are not the P100 route. The P100 uses the separate [CUDA 12.6 experiment](../experiments/p100-cu126/README.md) and [experimental NF4 guide](p100-nf4-training.md).
5. **Export and evaluate.** Follow [matched-base export](matched-base-export.md), then compare the base, adapter and served artifact on independent tasks. A successful export does not establish better answers.

## Optional CPU smoke

This uses a tiny random local model to exercise optimizer updates and checkpoint resume. It does not qualify a pretrained model or GPU.

```bash
uv sync --frozen --extra cpu-smoke
uv run --frozen --extra cpu-smoke python scripts/cpu_smoke.py --architecture qwen35 --tag my-smoke
```

Use a new tag for a new run. The `cpu-smoke` and `train` dependency extras are mutually exclusive.

## Software checks

```bash
uv run --frozen python -m unittest discover -s tests -v
```

The latest full run passed 94 tests. Timing can include slow optional-library reads; it is not an inference-speed measurement.

## Storage and services

Keep at least 100 GiB free on each participating filesystem and respect any larger recipe admission allowance. Store local data, weights, checkpoints and generated outputs in the ignored directories. Do not commit credentials or private traces.

Never start training alongside production P100 inference. Use a qualified, explicitly reserved training GPU. Serving configuration and live model tests belong in [llama.cpp](https://github.com/SickProdigy/llama.cpp), not this setup walkthrough.

The [archived guide](history/README-2026-12-02.md) retains the former detailed commands and qualification history.
