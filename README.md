# LLM training and evaluation

Tools and experiments for adapting local language models to coding workflows, personal preferences and a future SickGaming assistant. Training work lives here; model serving and Hermes integration live in [llama.cpp](https://github.com/SickProdigy/llama.cpp).

**Main target:** a local coding-agent harness with a Codex-like working loop that edits, tests and completes Gitea contributions with little repeated instruction. Follow the [milestones](docs/coding-agent-milestones.md) and [model direction](docs/model-direction.md). Model families and clients remain open; training is optional.

**Current position:** training, checkpoint resume and GGUF export have passed bounded checks. A replacement production coding model has not been validated. See [current status](docs/current-status.md) for the limits of those results.

## Start here

| You want to… | Read |
| --- | --- |
| Understand the project and next decisions | [Current status](docs/current-status.md) |
| Set up the tools and validate example data | [Getting started](docs/getting-started.md) |
| Explore the proposed SickGaming assistant | [Assistant roadmap](docs/sickgaming-assistant-roadmap.md) |
| Find a guide or an experiment result | [Documentation](docs/README.md) · [Reports](reports/README.md) |
| Choose a training configuration | [Configuration guide](configs/README.md) |
| Understand the utility scripts | [Script guide](scripts/README.md) |

## Folder guide

| Folder | Contents |
| --- | --- |
| `src/` | Training, data validation and export implementation |
| `configs/` | Pinned model and training recipes |
| `scripts/` | Audits, hardware qualification and export utilities |
| `tests/` | Software tests |
| `templates/` | Chat templates and assistant-loss masks |
| `examples/` | Synthetic pipeline examples; not real training data |
| `experiments/` | Separate experimental environments, including P100 CUDA 12.6 |
| `docs/` | Human-readable guides, decisions and historical notes |
| `reports/` | Sanitized JSON evidence; begin with its index |
| `data/` | Local datasets and prepared data; private/generated content stays ignored |
| `artifacts/` | Ignored weights, adapters, checkpoints, caches and private evidence |

Keep credentials, raw conversations and model files out of Git. Preserve at least **100 GiB free** on each participating filesystem, and qualify training hardware before loading a real model.

The public [GitHub repository](https://github.com/SickProdigy/llm-training) retains the full history from `hermes-tool-training`. Historical package and CLI names remain for compatibility. The [former detailed README](docs/history/README-2026-12-02.md) is preserved rather than discarded.
