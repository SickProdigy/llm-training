# Training configurations

These filenames are stable inputs to scripts and recorded experiments. Read the matching guide before running one; the presence of a recipe is not hardware qualification.

| Configuration | Purpose | Hardware status |
| --- | --- | --- |
| [qwen35-4b-lora.json](qwen35-4b-lora.json) | Regular Qwen 4B LoRA starting recipe | Requires the normal BF16 training stack and its own full-model qualification |
| [mimo-9b-lora.json](mimo-9b-lora.json) | Regular MiMo 9B LoRA starting recipe | Not evidence that 9B training fits the P100 |
| [qwen35-4b-p100-nf4.json](qwen35-4b-p100-nf4.json) | Two-update experimental P100 NF4 qualification | Bounded updates and resume pass with the separate CUDA 12.6 environment |
| [qwen35-4b-p100-nf4-pilot16.json](qwen35-4b-p100-nf4-pilot16.json) | Fixed 16-update exploratory pilot | Completed; no agent-quality gain established |

Use the [P100 guide](../docs/p100-nf4-training.md) for that experimental route. For another GPU or recipe, begin with [training-PC qualification](../docs/training-pc.md). Never edit a frozen experiment's configuration to improve its result.
