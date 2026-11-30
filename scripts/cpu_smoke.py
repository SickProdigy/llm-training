"""Real optimizer/save/resume smoke on a tiny random local model; no downloads/GPU.

This validates software mechanics, not a pretrained model's quality or GPU fit.
Run after installing the optional train packages with a CPU PyTorch wheel.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from hermes_training.data import digest, prepare
from hermes_training.training import dependency_lock, run

torch.set_num_threads(2)
torch.manual_seed(3407)
parser = argparse.ArgumentParser()
parser.add_argument("--architecture", choices=["gpt2", "qwen35"], default="gpt2")
parser.add_argument("--tag", default="")
parser.add_argument("--tokenizer-path", help="Optional already-downloaded pinned real tokenizer for conversion qualification")
parser.add_argument("--template-family", choices=["mimo", "qwen35"], default="mimo",
                    help="Explicit pinned template pair for real-tokenizer qualification")
parser.add_argument("--data", help="Optional reviewed source JSONL; remains a random-model software smoke")
parser.add_argument("--holdout", action="append", help="Original task family held out from custom smoke data")
parser.add_argument("--max-length", type=int, default=1024)
parser.add_argument("--dependency-lock-file", help="Explicit repository-relative lock for an alternate installed stack")
parser.add_argument("--dependency-lock-sha256", help="Required content pin for the selected alternate lock")
parser.add_argument("--report-output", type=Path, help="Optional fresh report path for an isolated helper")
parser.add_argument("--work-output", type=Path, help="Optional fresh artifact directory inside an isolated writable mount")
parser.add_argument("--chunked-loss-backend", choices=["auto", "torch"], help="Explicit qualified loss selection; default unchanged")
args = parser.parse_args()
if args.tag and not re.fullmatch(r"[a-z0-9-]+", args.tag):
    parser.error("tag must contain lowercase letters, digits or hyphens")
if bool(args.data) != bool(args.holdout):
    parser.error("custom --data and --holdout must be supplied together")
if not 1 <= args.max_length <= 4096:
    parser.error("CPU smoke max-length must be between1 and4096")
if bool(args.dependency_lock_file) != bool(args.dependency_lock_sha256):
    parser.error("alternate dependency lock requires both file and SHA-256")
lock_config = {} if not args.dependency_lock_file else {
    "dependency_lock_file": args.dependency_lock_file,
    "dependency_lock_sha256": args.dependency_lock_sha256,
}
selected_lock = dependency_lock(lock_config)
root = Path(__file__).resolve().parents[1]
source = Path(args.data).resolve() if args.data else root / "examples/illustrative.jsonl"
holdouts = args.holdout or ["example-heldout"]
suffix = "" if args.architecture == "gpt2" else "-qwen35"
if args.tag:
    suffix += "-" + args.tag
report_path = args.report_output or root / ("reports/cpu-smoke" + suffix + ".json")
if report_path.exists() or report_path.is_symlink():
    parser.error("report exists; preserve it and select a fresh path")
work = args.work_output or root / ("artifacts/cpu-smoke" + suffix)
if work.is_symlink():
    parser.error("work directory must not be a symlink")
work.mkdir(parents=True, exist_ok=False)
model_root = work / "tiny-model"
vocab = {"<|pad|>": 0, "<|unk|>": 1, "<|end|>": 2, "<|user|>": 3,
         "<|assistant|>": 4, "<|tool|>": 5, "<|system|>": 6}
for word in "Find my repository configured forge tool query name type function arguments content search retry sample plugin owner result error temporary service failure The found".split():
    if word not in vocab:
        vocab[word] = len(vocab)
backend = Tokenizer(models.WordLevel(vocab, unk_token="<|unk|>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<|unk|>",
                                   pad_token="<|pad|>", eos_token="<|end|>")
tokenizer.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>", "<|tool|>", "<|system|>"]})
tokenizer.chat_template = """{% if tools %}Tools:{{ tools | tojson }}\n{% endif %}{% for message in messages %}{{ '<|' + message.role + '|>' }}{% if message.tool_calls %}{{ message.tool_calls | tojson }}{% else %}{{ message.content or '' }}{% endif %}{{ '<|end|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"""
if args.template_family == "qwen35" and not args.tokenizer_path:
    parser.error("Qwen template qualification requires its pinned real tokenizer")
if args.tokenizer_path and args.template_family == "qwen35":
    snapshot = json.loads((root / "reports/qwen35-tokenizer-source.json").read_text())
    for name, entry in snapshot["files"].items():
        payload = (Path(args.tokenizer_path) / name).read_bytes()
        if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Pinned Qwen tokenizer mismatch: {name}")
if args.tokenizer_path:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
if args.architecture == "gpt2":
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=args.max_length, n_embd=32,
                                     n_layer=1, n_head=2, eos_token_id=tokenizer.eos_token_id,
                                     bos_token_id=None, pad_token_id=tokenizer.pad_token_id))
else:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    hidden = 256 if args.tokenizer_path else 32
    head_dim = hidden // 2
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(
        text_config={"vocab_size": len(tokenizer), "hidden_size": hidden, "intermediate_size": 2*hidden,
                     "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
                     "head_dim": head_dim, "max_position_embeddings": max(2048, args.max_length),
                     "layer_types": ["linear_attention", "full_attention"],
                     "linear_key_head_dim": 8, "linear_value_head_dim": 8,
                     "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                     "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                         "partial_rotary_factor": 1.0, "mrope_section": [head_dim//8, head_dim//8, head_dim//4]},
                     "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                       "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
                       "out_hidden_size": hidden, "num_position_embeddings": 16}))
model.save_pretrained(model_root)
tokenizer.save_pretrained(model_root)
files = {str(p.relative_to(model_root)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(model_root.rglob("*")) if p.is_file()}
c = {"model_id": str(model_root), "revision": "0"*40, "local_source_sha256": digest(files),
     "loader": "causal", "dtype": "fp32", "cpu_smoke": True, "max_length": args.max_length,
     "max_steps": 2, "rank": 2, "seed": 3407, "minimum_free_GiB": 100,
     "save_steps": 1, "gradient_accumulation_steps": 1, "target_modules": ["c_attn"]}
c.update(lock_config)
if args.architecture == "qwen35":
    c.update(loader="image_text", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], exclude_modules=".*visual.*")
if args.tokenizer_path:
    selected_name = f"templates/{args.template_family}-assistant-loss.jinja"
    selected = root / selected_name
    c.update(chat_template_file=selected_name,
             chat_template_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(), loss_mode="assistant_mask")
    reference = ((Path(args.tokenizer_path) / "chat_template.jinja").read_text()
                 if args.template_family == "qwen35"
                 else (root / "templates/mimo-llama-reference.jinja").read_text())
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kwargs = {"conversation": row["messages"], "tools": row["tools"], "tokenize": False}
        assert tokenizer.apply_chat_template(chat_template=reference, **kwargs) == tokenizer.apply_chat_template(chat_template=selected.read_text(), **kwargs)
if args.chunked_loss_backend is not None:
    c["chunked_loss_backend"] = args.chunked_loss_backend
config_path = work / "config.json"
config_path.write_text(json.dumps(c, indent=2) + "\n")
prepared = work / "prepared"
manifest = prepare(source, prepared, holdouts, allow_synthetic=True)
output = work / "run"
first = run(config_path, prepared, output, allow_synthetic=True)
assert first["global_step"] == 2
assert (output / "checkpoint-1/trainer_state.json").exists()
assert (output / "adapter/adapter_model.safetensors").exists()
second = run(config_path, prepared, output, resume=output / "checkpoint-1", allow_synthetic=True)
assert second["global_step"] == 2
assert first["processed_and_collated_source_correspondence_passed"] and second["processed_and_collated_source_correspondence_passed"]
assert first["source_token_lengths"] == second["source_token_lengths"]
report = {"passed": True, "random_tiny_model_only": True, "no_weights_downloaded": True,
          "dependency_lock_file": selected_lock["file"],
          "dependency_lock_sha256": selected_lock["sha256"],
          "architecture": args.architecture,
          "real_tokenizer": bool(args.tokenizer_path),
          "template_family": args.template_family if args.tokenizer_path else None,
          "selected_template_sha256": c.get("chat_template_sha256"),
          "data_is_synthetic_fixture": manifest["synthetic_only_smoke"],
          "data_source_sha256": manifest["source_sha256"],
          "train_records": len(manifest["train_ids"]), "eval_records": len(manifest["eval_ids"]),
          "max_length": args.max_length,
          "trainer_source_sha256": json.loads((output / "run-contract.json").read_text())["trainer_source_sha256"],
          "training_and_inference_rendering_equal": True if args.tokenizer_path else None,
          "processed_and_collated_source_correspondence_passed": True,
          "source_token_lengths": first["source_token_lengths"],
          "GPU_training_qualified": False, "real_Hermes_quality_tested": False,
          "optimizer_steps_initial": first["global_step"], "resumed_from_step": 1,
          "global_step_after_resume": second["global_step"],
          "prompt_masking_guard_passed": True,
          "packages": json.loads((output / "run-contract.json").read_text())["packages"]}
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
