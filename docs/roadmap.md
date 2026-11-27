# Goal and parts

1. **Infrastructure:** reviewed-trajectory validator, family split, pinned configuration, portable resumable LoRA runner and export plan. Qualify the runner with real optimizer/checkpoint/resume tests before calling training ready.
2. **Inference candidate:** finish pinned MiMo 9B Q6 download in the normal llama.cpp models folder; investigate its built-in versus official chat template. Measure native tool history and actual P100/context fit before coding claims. Keep the everyday VibeForged configuration unchanged.
3. **Workflow comparison:** fresh selected-checkout editing/tests with scoped Gitea publication. Compare retained baselines under the same workflow, then test independent new tasks. Preserve failures and correct slow results honestly.
4. **Dataset:** curate a small pilot of independently correct tool trajectories, including error recovery and honest final reports. Keep failed patches and benchmark grading answers out. Check source/model/teacher permissions. Freeze held-out families before training.
5. **Training hardware:** inventory the friend's actual GPU/VRAM/RAM/OS/driver; test CUDA, dtype, kernels, loader, memory and a bounded optimizer run. Choose 4B versus 9B from measured fit. Do not assume a 5080/16 GB can hold 9B BF16 training or that a 2070/P100 supports the same stack.
6. **Pilot and export:** train, interrupt/resume, merge exact base plus adapter, convert/quantize with pinned llama.cpp, then compare the unchanged checkpoint against the adapter and final GGUF on unseen Hermes tasks. Keep a useful adapter only if its measured benefits survive quantization.

No guarantee of GPT-level general coding ability is made. The concrete target is more consistent tool routing, correct arguments, local development, error recovery and truthful completion for the owner's workflows.

