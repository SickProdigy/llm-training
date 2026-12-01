"""Optional training imports stay out of data/hardware commands."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
import tomllib
from collections.abc import Mapping
from pathlib import Path

from .data import DataError, canonical, digest, verify_prepared
from . import nf4
from .device import check_device
from .loss_backend import configure_chunked_loss_backend
from .precision import fp16_initial_scale, configure_fp16_scaler

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path):
    """Hash weight shards without allocating a shard-sized host buffer."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def dependency_lock(c, packages=None):
    """Bind a repository-local lock; optional package checks preserve CUDA tags."""
    explicit = "dependency_lock_file" in c or "dependency_lock_sha256" in c
    relative = c.get("dependency_lock_file", "uv.lock")
    pinned = c.get("dependency_lock_sha256")
    if explicit and not {"dependency_lock_file", "dependency_lock_sha256"} <= c.keys():
        raise DataError("Explicit dependency lock requires both its file and SHA-256 pin")
    if explicit and (not isinstance(pinned, str) or not re.fullmatch(r"[0-9a-f]{64}", pinned)):
        raise DataError("Explicit dependency lock requires its SHA-256 pin")
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or Path(relative).is_absolute() or ".." in Path(relative).parts
            or Path(relative).as_posix() != relative or Path(relative).name != "uv.lock"):
        raise DataError("Dependency lock must be a normalized repository-relative uv.lock path")
    root = REPOSITORY_ROOT
    path = root
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise DataError("Dependency lock path must not use symlinks")
    if not path.is_file() or not (path.parent / "pyproject.toml").is_file():
        raise DataError("Dependency lock and its adjacent project must exist")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if explicit and sha != pinned:
        raise DataError("Selected dependency lock changed after selection")
    try:
        parsed = tomllib.loads(raw.decode())
        entries = parsed["package"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("missing packages")
        versions = {}
        for entry in entries:
            versions.setdefault(entry["name"], set()).add(entry["version"])
    except (ValueError, KeyError, TypeError, UnicodeError) as error:
        raise DataError("Invalid selected dependency lock") from error
    if packages is not None:
        from packaging.version import Version

        for name, version in packages.items():
            if Version(version) not in {Version(v) for v in versions.get(name, ())}:
                raise DataError(f"Installed training package differs from selected dependency lock: {name}")
    return {"file": relative, "sha256": sha}


def hardware():
    report = {"os": platform.system(), "python": platform.python_version(), "gpus": [],
              "training_hardware_qualified": False}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=15, check=True)
        for row in result.stdout.splitlines():
            name, memory, driver = [x.strip() for x in row.split(",")]
            report["gpus"].append({"name": name, "vram_MiB": int(memory), "driver": driver})
    except (OSError, subprocess.SubprocessError, ValueError):
        report["gpu_probe"] = "Unavailable here; run this command on the actual training PC."
    try:
        report["system_RAM_GiB"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 2)
    except (ValueError, AttributeError):
        pass
    report["note"] = "Inventory only. Actual CUDA kernels, dtype, loader and a bounded optimizer smoke must pass before qualification."
    return report


def config(path):
    c = json.loads(Path(path).read_text())
    required = {"model_id", "revision", "loader", "dtype", "max_length", "max_steps", "rank", "seed", "minimum_free_GiB"}
    if not required <= c.keys() or not re.fullmatch(r"[0-9a-f]{40}", c["revision"]):
        raise DataError("Config requires a pinned full model revision and all training fields")
    if c["loader"] not in ("causal", "image_text") or c["dtype"] not in ("bf16", "fp16", "fp32"):
        raise DataError("Unsupported loader or dtype")
    if c.get("loss_mode", "completion") not in ("completion", "assistant_mask"):
        raise DataError("Unsupported loss mode")
    if any(type(c[k]) is not int or c[k] <= 0 for k in ("max_length", "max_steps", "rank", "minimum_free_GiB")):
        raise DataError("Lengths, steps, rank and reserve must be positive integers")
    nf4.validate(c)
    if c.get("chunked_loss_backend", "auto") not in ("auto", "torch"):
        raise DataError("chunked_loss_backend must be auto or torch")
    fp16_initial_scale(c)
    dependency_lock(c)
    if c.get("chat_template_file"):
        template = (Path(__file__).resolve().parents[2] / c["chat_template_file"]).read_bytes()
        if hashlib.sha256(template).hexdigest() != c.get("chat_template_sha256"):
            raise DataError("Selected training/inference template changed after selection")
    local = Path(c["model_id"])
    if local.is_dir():
        files = {str(p.relative_to(local)): file_sha256(p)
                 for p in sorted(local.rglob("*")) if p.is_file()}
        if c.get("local_source_sha256") != digest(files):
            raise DataError("Local checkpoint files do not match the pinned source manifest")
    return c


def plan(config_path, data_path):
    c = config(config_path)
    manifest = verify_prepared(data_path)
    return {"config": c, "dependency_lock": dependency_lock(c), "dataset_manifest_sha256": digest(manifest),
            "train_conversations": len(manifest["train_ids"]), "eval_conversations": len(manifest["eval_ids"]),
            "synthetic_only_smoke": manifest["synthetic_only_smoke"], "hardware": hardware(),
            "starts_training": False, "downloads_weights": False,
            "training_context_is_not_inference_context": True}


def assistant_turns(rows):
    """Prompt/completion loss excludes user inputs, tool responses, prior turns.

    Split whole task groups BEFORE this expansion. Each assistant completion gets
    its real preceding tool history, with the same tools as the full trajectory.
    """
    turns = []
    for row in rows:
        for index, message in enumerate(row["messages"]):
            if message["role"] == "assistant":
                turns.append({"prompt": row["messages"][:index], "completion": [message], "tools": row["tools"]})
    return turns


def _checked_ids(encoded, maximum):
    ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
    if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
        raise DataError("Expected one untruncated text conversation as flat input_ids")
    if len(ids) > maximum:
        raise DataError("Conversation exceeds training context; curate shorter complete tasks or choose a larger context")
    return ids


def check_training_length(tokenizer, messages, tools, maximum):
    """Count token IDs, including tool schemas; never count BatchEncoding keys."""
    encoded = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                            add_generation_prompt=False,
                                            return_dict=True, truncation=False)
    return len(_checked_ids(encoded, maximum))


def encode_training_example(tokenizer, turn, maximum, *, masked):
    """Tokenize original JSON before Arrow can unify arbitrary tool/argument keys."""
    messages = turn["messages"] if masked else turn["prompt"] + turn["completion"]
    encoded = tokenizer.apply_chat_template(
        messages, tools=turn["tools"], tokenize=True, add_generation_prompt=False,
        return_dict=True, truncation=False, return_assistant_tokens_mask=masked)
    ids = _checked_ids(encoded, maximum)
    if masked:
        mask = encoded.get("assistant_masks")
        if (not isinstance(mask, list) or len(mask) != len(ids)
                or any(type(v) is not int or v not in (0, 1) for v in mask)
                or not 0 < sum(mask) < len(mask)):
            raise DataError("Expected aligned assistant-only targets and masked prompt tokens")
    else:
        prompt = tokenizer.apply_chat_template(
            turn["prompt"], tools=turn["tools"], tokenize=True, add_generation_prompt=True,
            return_dict=True, truncation=False)
        prefix = _checked_ids(prompt, maximum)
        boundary = 0
        for before, after in zip(prefix, ids):
            if before != after:
                break
            boundary += 1
        if not 0 < boundary < len(ids):
            raise DataError("Cannot establish prompt/completion token boundary")
        mask = [0] * boundary + [1] * (len(ids) - boundary)
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [token if keep else -100 for token, keep in zip(ids, mask)]}


def run(config_path, data_path, output, *, resume=None, allow_synthetic=False):
    c = config(config_path)
    manifest = verify_prepared(data_path)
    if manifest["synthetic_only_smoke"] and not allow_synthetic:
        raise DataError("Synthetic data may only be used in an explicitly labeled smoke run")
    output = Path(output).resolve()
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    # Account for the HF cache separately when it lives on another filesystem.
    cache = Path(os.environ.get("HF_HOME", parent / "hf-cache")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    for path in (parent, cache):
        if shutil.disk_usage(path).free < c["minimum_free_GiB"] * 1024**3:
            raise DataError("Training output/cache free-space floor not met")
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    packages = {n: importlib.metadata.version(n) for n in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")}
    quantized = nf4.validate(c)
    if quantized:
        packages["bitsandbytes"] = importlib.metadata.version("bitsandbytes")
    selected_lock = dependency_lock(c, packages)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from transformers import set_seed

    cpu = bool(c.get("cpu_smoke", False))
    if cpu and not allow_synthetic:
        raise DataError("CPU execution is reserved for an explicitly labeled pipeline smoke")
    if not cpu and not torch.cuda.is_available():
        raise DataError("CUDA is unavailable; no implicit CPU spillover for training")
    if c["dtype"] == "bf16" and (cpu or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise DataError("The selected training device does not support BF16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[c["dtype"]]
    loss_backend = configure_chunked_loss_backend(c.get("chunked_loss_backend", "auto"))
    contract = {"config": c, "dataset_manifest_sha256": digest(manifest), "packages": packages,
                "chunked_loss_backend": loss_backend,
                "dependency_lock_file": selected_lock["file"],
                "dependency_lock_sha256": selected_lock["sha256"],
                "trainer_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "loss_selector_source_sha256": hashlib.sha256(Path(__file__).with_name("loss_backend.py").read_bytes()).hexdigest(),
                "nf4_source_sha256": hashlib.sha256(Path(__file__).with_name("nf4.py").read_bytes()).hexdigest(),
                "precision_source_sha256": hashlib.sha256(Path(__file__).with_name("precision.py").read_bytes()).hexdigest(),
                "device_prerequisite_source_sha256": hashlib.sha256(Path(__file__).with_name("device.py").read_bytes()).hexdigest(),
                "training_scope": "assistant completions only; tool results and prompts masked"}
    if resume:
        if not output.is_dir() or json.loads((output / "run-contract.json").read_text()) != contract:
            raise DataError("Resume requires exactly matching config, dataset and package versions")
        checkpoint = Path(resume).resolve()
        if checkpoint.parent != output or not checkpoint.name.startswith("checkpoint-") or not (checkpoint / "trainer_state.json").is_file():
            raise DataError("Resume must point to a trainer checkpoint inside the same run")
    else:
        if output.exists():
            raise DataError("Output already exists: use a verified checkpoint to resume, or choose a new run")
    device_prerequisite = None if cpu else check_device(c["dtype"], torch_module=torch)
    if not resume:
        output.mkdir()
        (output / "run-contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    if device_prerequisite is not None:
        with (output / f"device-prerequisite-{time.time_ns()}.json").open("x") as receipt:
            receipt.write(json.dumps(device_prerequisite, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(c["model_id"], revision=c["revision"], trust_remote_code=False)
    if c.get("chat_template_file"):
        tokenizer.chat_template = (Path(__file__).resolve().parents[2] / c["chat_template_file"]).read_text()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    datasets, expected_tokens = {}, {}
    for split in ("train", "eval"):
        rows = [json.loads(line) for line in (Path(data_path) / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        masked = c.get("loss_mode") == "assistant_mask"
        turns = rows if masked else assistant_turns(rows)
        # Raw arbitrary JSON structs are not stable through Arrow: missing
        # argument/schema keys can become null. Only numeric vectors enter it.
        expected_tokens[split] = [encode_training_example(tokenizer, turn, c["max_length"], masked=masked)
                                  for turn in turns]
        datasets[split] = Dataset.from_list(expected_tokens[split])
    # Reject oversized data before downloading/loading model weights.
    loader = AutoModelForCausalLM if c["loader"] == "causal" else AutoModelForImageTextToText
    set_seed(c["seed"])
    model = (nf4.load_model(loader, c, torch) if quantized else
             loader.from_pretrained(c["model_id"], revision=c["revision"], dtype=dtype,
                                    attn_implementation="eager", trust_remote_code=False))
    model.config.use_cache = False
    lora = LoraConfig(r=c["rank"], lora_alpha=2*c["rank"], lora_dropout=0.0,
                      target_modules=c.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                      exclude_modules=c.get("exclude_modules"), bias="none", task_type="CAUSAL_LM")
    original_adapters = None
    if quantized:
        model = get_peft_model(model, lora)
        original_adapters = nf4.capture_adapters(model, torch)
    args = SFTConfig(output_dir=str(output), max_length=c["max_length"], max_steps=c["max_steps"],
                     per_device_train_batch_size=1, per_device_eval_batch_size=1,
                     gradient_accumulation_steps=c.get("gradient_accumulation_steps", 4),
                     learning_rate=c.get("learning_rate", 0.0001), seed=c["seed"], data_seed=c["seed"],
                     bf16=c["dtype"] == "bf16", fp16=c["dtype"] == "fp16", use_cpu=cpu,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     # Labels already encode the exact selected completion or
                     # assistant mask; prevent the trainer from rebuilding them.
                     packing=False, completion_only_loss=False,
                     assistant_only_loss=False, save_strategy="steps",
                     save_steps=c.get("save_steps", 10), save_total_limit=2, save_only_model=False,
                     eval_strategy="steps", eval_steps=c.get("save_steps", 10), logging_steps=1,
                     report_to="none", dataloader_num_workers=0, optim="adamw_torch")
    trainer = SFTTrainer(model=model, args=args, train_dataset=datasets["train"],
                         eval_dataset=datasets["eval"], processing_class=tokenizer, peft_config=None if quantized else lora)
    if quantized:
        adapter_policy = nf4.restore_adapters(trainer, original_adapters, torch)
        del original_adapters
        (output / f"adapter-precision-{time.time_ns()}.json").write_text(json.dumps(adapter_policy) + "\n")
        original_save = model.save_pretrained
        def adapter_only_save(*args, **kwargs):
            if any(v.modules_to_save for v in model.peft_config.values()):
                raise DataError("NF4 export must contain adapter tensors only")
            kwargs['save_embedding_layers'] = False
            return original_save(*args, **kwargs)
        model.save_pretrained = adapter_only_save
    scaler_policy = configure_fp16_scaler(trainer, c, torch_module=torch)
    with (output / f"fp16-scaler-init-{time.time_ns()}.json").open("x") as receipt:
        receipt.write(json.dumps(scaler_policy, indent=2) + "\n")
    for split, actual in (("train", trainer.train_dataset), ("eval", trainer.eval_dataset)):
        if len(actual) != len(expected_tokens[split]):
            raise DataError("Trainer changed the number of reviewed tokenized examples")
        for expected, processed in zip(expected_tokens[split], actual):
            if any(processed.get(k) != expected[k] for k in ("input_ids", "labels")):
                raise DataError("Trainer changed source token IDs or supervised labels")
    # Inspect the actual collated data before the first optimizer step.
    batch = next(iter(trainer.get_train_dataloader()))
    if "labels" not in batch or not (batch["labels"] == -100).any() or not (batch["labels"] != -100).any():
        raise DataError("Prompt masking or supervised completion labels are missing")
    if "attention_mask" not in batch:
        raise DataError("Unpacked text batches must retain their attention masks")
    allowed = {(tuple(r["input_ids"]), tuple(r["labels"])) for r in expected_tokens["train"]}
    for ids, labels, attention in zip(batch["input_ids"].tolist(), batch["labels"].tolist(), batch["attention_mask"].tolist()):
        active = (tuple(v for v, keep in zip(ids, attention) if keep),
                  tuple(v for v, keep in zip(labels, attention) if keep))
        if active not in allowed:
            raise DataError("Collated training batch differs from reviewed source tokens/labels")
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    metrics = trainer.evaluate()
    report = {"completed": True, "metrics": metrics, "global_step": trainer.state.global_step,
              "fp16_scaler_policy": scaler_policy,
              "final_fp16_scale": trainer.accelerator.scaler.get_scale() if trainer.accelerator.scaler is not None else None,
              "synthetic_pipeline_smoke": manifest["synthetic_only_smoke"],
              "processed_and_collated_source_correspondence_passed": True,
              "source_token_lengths": {k: [len(r["input_ids"]) for r in rows] for k, rows in expected_tokens.items()},
              "real_Hermes_improvement_tested": False, "hardware": hardware()}
    (output / "training-result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def export_plan(run_dir, llama_root, output_dir, quant="Q6_K"):
    run_dir = Path(run_dir).resolve()
    contract = json.loads((run_dir / "run-contract.json").read_text())
    if contract["config"].get("quantization") is not None:
        raise DataError("NF4 requires separately qualified unmerged GGUF adapter export; dense merge is unqualified")
    if not (run_dir / "adapter/adapter_config.json").is_file():
        raise DataError("A completed adapter export is required")
    if quant not in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        raise DataError("Unsupported export quant")
    llama = Path(llama_root).resolve()
    if not (llama / "convert_hf_to_gguf.py").is_file():
        raise DataError("Select an existing compatible llama.cpp source checkout")
    revision = subprocess.check_output(["git", "-C", str(llama), "rev-parse", "HEAD"], text=True).strip()
    output = Path(output_dir).resolve()
    conversion = ["python", str(llama / "convert_hf_to_gguf.py"), str(output / "merged"), "--outfile", str(output / "model-f16.gguf"), "--outtype", "f16"]
    if contract["config"].get("loader") == "image_text":
        conversion.append("--no-mtp")
    # Return argv arrays only; do not invoke a shell or silently build/update llama.cpp.
    return {"base_model": contract["config"]["model_id"], "base_revision": contract["config"]["revision"],
            "training_chunked_loss_backend": contract.get("chunked_loss_backend", {"policy": "historical-unrecorded"}),
            "training_fp16_initial_scale": contract["config"].get("fp16_initial_scale"),
            "training_dependency_lock_file": contract.get("dependency_lock_file", "uv.lock"),
            "training_dependency_lock_sha256": contract["dependency_lock_sha256"],
            "llama_cpp_revision": revision, "quant": quant,
            "steps": ["Merge the adapter into its exact original BF16/FP16 training checkpoint using PEFT merge_and_unload(safe_merge=True). Save tokenizer/chat template alongside merged weights.",
                      conversion,
                      [str(llama / "build/bin/llama-quantize"), str(output / "model-f16.gguf"), str(output / f"model-{quant}.gguf"), quant]],
            "execution_performed": False, "mtp_scope": "Qwen3.5-derived text-only adapter exports exclude MTP draft heads; normal decoder and tokenizer retained. No speculative-decoding claim.",
            "qualification_required": "Full hashes, template/tool-history probes, measured P100 fit and held-out native Hermes tasks. Keep production unchanged."}


def merge(run_dir, output_dir):
    return _save_checkpoint(run_dir, output_dir, with_adapter=True)


def base_checkpoint(run_dir, output_dir, *, minimum_free_gib=None):
    """Serialize the exact training base through the merge loader, without LoRA.

    An explicit export-only storage floor never changes the training contract.
    The selected adapter tokenizer supplies metadata, not learned model weights.
    """
    return _save_checkpoint(run_dir, output_dir, with_adapter=False,
                            minimum_free_gib=minimum_free_gib)


def _save_checkpoint(run_dir, output_dir, *, with_adapter, minimum_free_gib=None):
    run_dir, output = Path(run_dir).resolve(), Path(output_dir).resolve()
    contract = json.loads((run_dir / "run-contract.json").read_text())
    c = contract["config"]
    if c.get("quantization") is not None:
        raise DataError("NF4 dense export is unqualified; use the separately qualified unmerged adapter route")
    adapter = run_dir / "adapter"
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != c["model_id"]:
        raise DataError("Adapter base identity does not match its original run contract")
    if output.exists():
        raise DataError("Refusing to overwrite an existing exported checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    floor = c["minimum_free_GiB"] if minimum_free_gib is None else minimum_free_gib
    if (isinstance(floor, bool) or not isinstance(floor, (int, float))
            or not math.isfinite(floor) or floor < 100):
        raise DataError("Checkpoint export requires a finite storage floor of at least 100 GiB")
    if shutil.disk_usage(output.parent).free < floor * 1024**3:
        raise DataError("Checkpoint export free-space floor not met")
    # Recheck local smoke fixtures by content; real HF bases use their pinned revision.
    local = Path(c["model_id"])
    if local.is_dir():
        files = {str(p.relative_to(local)): file_sha256(p)
                 for p in sorted(local.rglob("*")) if p.is_file()}
        if c.get("local_source_sha256") != digest(files):
            raise DataError("Original local checkpoint changed after training")
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[c["dtype"]]
    loader = AutoModelForCausalLM if c["loader"] == "causal" else AutoModelForImageTextToText
    model = loader.from_pretrained(c["model_id"], revision=c["revision"], dtype=dtype, trust_remote_code=False)
    if with_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    output.mkdir()
    model.save_pretrained(output, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter, trust_remote_code=False).save_pretrained(output)
    result = {"merged": with_adapter, "base_control": not with_adapter,
              "adapter_weights_loaded": with_adapter,
              "model_loader": c["loader"], "requested_dtype": c["dtype"],
              "export_minimum_free_GiB": floor,
              "training_minimum_free_GiB": c["minimum_free_GiB"],
              "base_model": c["model_id"], "base_revision": c["revision"],
              "training_chunked_loss_backend": contract.get("chunked_loss_backend", {"policy": "historical-unrecorded"}),
            "training_fp16_initial_scale": contract["config"].get("fp16_initial_scale"),
            "training_dependency_lock_file": contract.get("dependency_lock_file", "uv.lock"),
              "training_dependency_lock_sha256": contract["dependency_lock_sha256"],
              "merge_packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft")},
              "files": {str(p.relative_to(output)): file_sha256(p)
                        for p in sorted(output.rglob("*")) if p.is_file()},
              "adapter_files": {str(p.relative_to(adapter)): file_sha256(p)
                                for p in sorted(adapter.rglob("*")) if p.is_file()},
              "real_Hermes_quality_tested": False}
    receipt_name = "merge-receipt.json" if with_adapter else "base-control-receipt.json"
    (output / receipt_name).write_text(json.dumps(result, indent=2) + "\n")
    return result
