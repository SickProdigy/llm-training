"""Separate pinned NF4 loader admission; does not enable QLoRA in the trainer.

Run admit without GPU devices, then load only under the reserved-GPU supervisor.
No downloads, optimizer updates or quality claims. Outputs must be fresh.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

SKIP_MODULES = ["model.visual", "lm_head"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=["admit", "load"], required=True)
    parser.add_argument("--admission", type=Path, help="Required passed CPU-admission directory for load")
    args = parser.parse_args()
    assert not args.output.exists() and not args.output.is_symlink(), "Preserve prior output"
    out = args.output.resolve()
    out.mkdir(parents=True)
    started = time.monotonic()

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + "\n")

    def event(stage, **values):
        with (out / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": stage, "elapsed_seconds": time.monotonic()-started, **values})+"\n")

    event("started")
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if args.phase == "admit":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            assert not list(Path('/dev').glob('nvidia*')), "Admission requires no GPU devices"
        policy = json.loads(args.config.read_text())
        assert policy["qualification"] == "p100-qwen35-4b-nf4-loader"
        c = policy["base_recipe"]
        assert c["revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
        assert c["dtype"] == "fp16" and c["loader"] == "image_text"
        assert c["max_length"] == 4096 and c["rank"] == 16
        assert c["minimum_free_GiB"] == 101, "Explicit existing-weight/bounded-output storage admission"
        assert shutil.disk_usage(out).free >= 101*1024**3
        assert shutil.disk_usage('/').free >= 100*1024**3 + 32*1024**2
        assert policy["new_model_downloads"] is False
        from hermes_training.training import config, dependency_lock, encode_training_example
        from hermes_training.data import verify_prepared, digest
        packages = {k: importlib.metadata.version(k) for k in
                    ["torch", "bitsandbytes", "transformers", "peft", "trl", "accelerate", "datasets"]}
        lock = dependency_lock(c, packages)
        assert packages["bitsandbytes"] == "0.49.0"
        source_root = Path(__file__).resolve().parents[1]
        source_files = [Path(__file__), *[source_root / "src/hermes_training" / name for name in
                       ["training.py", "data.py", "precision.py", "qualification.py", "loss_backend.py"]]]
        identity = {"policy_sha256": sha(args.config), "sources_sha256": {str(p): sha(p) for p in source_files},
                    "packages": packages, "dependency_lock": lock,
                    "quantizer_selection_source_sha256": sha(importlib.metadata.distribution("transformers").locate_file(
                        "transformers/quantizers/quantizers_utils.py"))}
        save("identity.json", identity)
        if args.phase == "admit":
            save("base-recipe.json", c)
            event("verify_original_HF_checkpoint")
            checked = config(out / "base-recipe.json")
            assert checked == c
            data = Path(policy["data_path"])
            manifest = verify_prepared(data)
            assert not manifest["synthetic_only_smoke"]
            assert len(manifest["train_ids"]) == 9 and len(manifest["eval_ids"]) == 1
            event("tokenizer_and_masks")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(c["model_id"], local_files_only=True, trust_remote_code=False)
            tokenizer.chat_template = (source_root / c["chat_template_file"]).read_text()
            encoded = {}
            for split in ["train", "eval"]:
                rows = [json.loads(line) for line in (data / (split+".jsonl")).read_text().splitlines() if line.strip()]
                encoded[split] = [encode_training_example(tokenizer, row, 4096, masked=True) for row in rows]
                assert all(-100 in row["labels"] and any(v != -100 for v in row["labels"]) for row in encoded[split])
            event("meta_architecture_exclusion_check")
            import torch
            from transformers import AutoConfig, AutoModelForImageTextToText
            from transformers.quantizers.quantizers_utils import should_convert_module
            cfg = AutoConfig.from_pretrained(c["model_id"], local_files_only=True, trust_remote_code=False)
            with torch.device("meta"):
                meta = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=False,
                            dtype=torch.float16, attn_implementation="eager")
            assert all(p.device.type == "meta" for p in meta.parameters())
            linears = [name for name, module in meta.named_modules() if type(module) is torch.nn.Linear]
            visual = [name for name in linears if name.startswith("model.visual.")]
            assert visual and "lm_head" in linears
            assert all(not should_convert_module(name, SKIP_MODULES) for name in [*visual, "lm_head"])
            eligible = [name for name in linears if should_convert_module(name, SKIP_MODULES)]
            assert len(eligible) >= 64 and all("visual" not in name and "lm_head" not in name for name in eligible)
            save("meta-exclusions.json", {"passed": True, "all_parameters_meta": True,
                      "skip_modules": SKIP_MODULES, "excluded_visual_linears": len(visual),
                      "eligible_text_linears": len(eligible), "no_original_weights_loaded": True})
            del meta
            event("PEFT_import_preflight")
            import peft
            assert peft.__version__ == packages["peft"]
            save("tokenized.json", encoded)
            save("result.json", {"passed": True, "CPU_admission_only": True, "identity": identity,
                  "model_source_manifest_sha256": c["local_source_sha256"], "prepared_manifest_sha256": digest(manifest),
                  "tokenized_sha256": sha(out / "tokenized.json"),
                  "lengths": {k: [len(v["input_ids"]) for v in rows] for k, rows in encoded.items()},
                  "GPU_loader_or_training_qualified": False})
            event("admission_passed")
            return
        assert args.admission is not None
        admitted = json.loads((args.admission / "result.json").read_text())
        assert admitted["passed"] and admitted["CPU_admission_only"] and admitted["identity"] == identity
        assert sha(args.admission / "tokenized.json") == admitted["tokenized_sha256"]
        event("reverify_original_HF_checkpoint")
        save("base-recipe.json", c)
        assert config(out / "base-recipe.json") == c
        event("import_GPU_libraries")
        import torch
        import bitsandbytes as bnb
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        assert sha(Path(bnb.__file__).parent / "libbitsandbytes_cuda126.so") == "f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413"
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.get_device_capability() == (6, 0) and "P100" in torch.cuda.get_device_name()
        free, total = torch.cuda.mem_get_info()
        assert free > .95*total, "Reserve the GPU before loader qualification"
        torch.manual_seed(c["seed"])
        torch.cuda.reset_peak_memory_stats()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=SKIP_MODULES)
        event("load_original_HF_as_NF4")
        model = AutoModelForImageTextToText.from_pretrained(c["model_id"], dtype=torch.float16,
                    local_files_only=True, trust_remote_code=False, attn_implementation="eager",
                    device_map={"": 0}, quantization_config=quant)
        model.config.use_cache = False
        event("prepare_kbit_and_adapters")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                    target_modules=c["target_modules"], exclude_modules=c["exclude_modules"],
                    bias="none", task_type="CAUSAL_LM"))
        quantized = {}
        for name, module in model.named_modules():
            if isinstance(module, bnb.nn.Linear4bit):
                assert module.weight.quant_state is not None and module.weight.quant_state.quant_type == "nf4"
                assert module.compute_dtype == torch.float16
                assert "visual" not in name and "lm_head" not in name, "Unexpected quantized module: " + name
                quantized[name] = {"packed_shape": list(module.weight.shape), "packed_dtype": str(module.weight.dtype)}
        assert len(quantized) >= 64
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        assert len(trainable) == 64
        assert all(p.dtype == torch.float32 and "lora_" in name and "visual" not in name for name, p in trainable.items())
        assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
        torch.cuda.synchronize()
        save("result.json", {"passed": True, "loader_only": True, "identity": identity,
                  "quantization": quant.to_dict(), "quantized_modules": quantized,
                  "trainable_tensors": len(trainable), "trainable_parameters": sum(p.numel() for p in trainable.values()),
                  "all_parameters_on_cuda0": True, "peak_Torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_Torch_reserved_bytes": torch.cuda.max_memory_reserved(), "free_total_GPU_bytes": list(torch.cuda.mem_get_info()),
                  "optimizer_or_4096_training_fit_qualified": False, "agent_quality_qualified": False})
        event("loader_passed")
    except BaseException as exc:
        save("error.json", {"type": type(exc).__name__, "message": str(exc)})
        event("failed", error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
