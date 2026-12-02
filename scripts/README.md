# Utility scripts

Run scripts from the repository root with the environment named in their guide. These are supporting tools; they are not an instruction to start a GPU job.

| Area | Scripts |
| --- | --- |
| Tiny CPU optimizer/resume smoke | [cpu_smoke.py](cpu_smoke.py) |
| Training data and tool-interface audits | [audit_tool_interface.py](audit_tool_interface.py), [audit_openhands_source.py](audit_openhands_source.py), [audit_nemotron_source_prefix.py](audit_nemotron_source_prefix.py) |
| Tokenizer, export and probe-mode audits | [audit_qwen35_tokenizer.py](audit_qwen35_tokenizer.py), [audit_qwen35_export.py](audit_qwen35_export.py), [audit_training_probe_mode.py](audit_training_probe_mode.py) |
| P100 pretrained loader/training qualification | [qualify_qwen4b_nf4_loader.py](qualify_qwen4b_nf4_loader.py), [qualify_qwen4b_nf4_training.py](qualify_qwen4b_nf4_training.py) |
| NF4 resume and export checks | [qualify_nf4_resume.py](qualify_nf4_resume.py), [qualify_nf4_export.py](qualify_nf4_export.py), [qualify_qwen4b_nf4_export.py](qualify_qwen4b_nf4_export.py) |
| Unmerged Qwen adapter GGUF export | [export_qwen35_lora_gguf.py](export_qwen35_lora_gguf.py) |

GPU qualification scripts require a reserved, idle GPU and the pinned experimental environment. Some scripts prove only a tiny mechanism; do not treat their success as pretrained-model or agent-quality qualification. Start with [getting started](../docs/getting-started.md), [P100 NF4 training](../docs/p100-nf4-training.md) and [matched-base export](../docs/matched-base-export.md).
