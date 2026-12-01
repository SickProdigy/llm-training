# SickGaming custom model and community assistant

[Project repository](https://github.com/SickProdigy/llm-training) · [Roadmap](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md) · [Inference and model testing](https://github.com/SickProdigy/llama.cpp)

The owner wants a model that understands SickGaming's context: relevant repositories, commonly used commands, preferred workflows and the systems behind SickGamingBot. Discord members should be able to ask Assistant questions about the community and how to use the bot. This document records that direction; it does not describe a deployed service.

This repository already has a private Gitea remote and commit history. It holds the training/research pipeline, reviewed data rules, model experiments, evaluation evidence and this roadmap. The llama.cpp repository holds serving configuration, useful model inventory and inference/workflow comparisons. Raw training data, weights, adapters and checkpoints stay outside Git; reviewed manifests, scripts, hashes and reports provide history.

## Two audiences

| Track | Intended behavior | Knowledge and tools |
| --- | --- | --- |
| Owner coding/admin assistant | Prefer configured Gitea, inspect the actual checkout/system, use familiar workflows and report actions truthfully | Authorized private documentation and live owner tools, with an independently evaluated behavior adapter |
| SickGaming community assistant | Explain SickGaming and available bot commands with useful examples and sources | Approved public/community knowledge and guild/user-aware read-only command help |

Keep their datasets, source access and tool permissions distinct. A public Discord conversation must not inherit the owner's administrative capabilities. The existing Hermes tool-use pilot does not automatically qualify a community model.

## How the custom model should learn

Fine-tuning an existing checkpoint can teach SickGaming tone, answer format, command/workflow examples and the habit of consulting the right sources. The current experiments use LoRA adapters, rather than training a foundation model from scratch.

Retrieval supplies current website/repository facts and documentation when answering. Live bot help supplies the actual prefix, aliases, enabled cogs and requesting user's permissions. Those change independently of a model release. Keep source links and revision/fetch information so answers can be checked and stale material replaced. The Assistant can consult that information before generating an answer; every fact need not be memorized in weights.

For example, a member asking which commands they can use in this channel should receive help based on that guild's actual configuration and their permissions, with examples derived from current help/documentation. It should acknowledge unavailable or unknown information.

## Work tracked in Gitea

1. [Knowledge sources and refresh](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md): approved sickgaming.net material, canonical repositories and current SickGamingBot docs; provenance, freshness and access boundaries.
2. [Assistant cog integration](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md): verify the actually installed cog/version/interfaces, then implement guild-aware read-only command Q&A in a test environment.
3. [Small-model comparison](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md): include the owner's Llama3.2 idea and compare prompting, retrieval and fine-tuning on fixed questions and measured hardware.
4. [Owner preferences and workflows](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md): reviewed profiles and examples, source-first behavior, and separate private/community training material.
5. [Quality and permission evaluation](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md): held-out questions, current/stale command cases, uncertainty, citations, audience boundaries, latency and memory.

Start with source/command inventory and a retrieval baseline. Add reviewed training examples and retain fine-tuning only when a fair comparison shows benefit. Verify the actual Assistant integration before changing production. Historical archived command lists are not the current command authority, and the installed Assistant cog is not yet verified by this work.

## Candidate and current evidence

[Ollama's Llama3.2 family](https://ollama.com/library/llama3.2) includes1B and3B text models. Treat3B as a candidate, not a selected winner; Ollama is a serving option, while the actual checkpoint, license, quantization and runtime must be pinned and tested. [Ollama embeddings](https://docs.ollama.com/capabilities/embeddings) are one retrieval option; choose the search/index approach after the source inventory rather than downloading another model automatically.

The current [Qwen3.5-4B pilot](../reports/p100-nf4-pilot16-result.json) completed16NF4/LoRA updates on the P100 and exported an exact-payload unmerged GGUF adapter. Its fresh native coding/Gitea comparison remains pending. It has not been trained on a complete SickGaming knowledge corpus, proved improved agent behavior, or been deployed into SickGamingBot. Preserve the current useful models, production defaults and100GiB storage reserves while testing.
