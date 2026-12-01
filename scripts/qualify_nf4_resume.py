"""Bounded physical NF4 checkpoint control; not a pretrained-model trainer.

Run only inside the isolated, pinned cu126 environment after inference stops.
The operator owns GPU reservation, storage admission and service restoration.
No downloads, production changes, training examples or model-quality claims.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dependency-lock-sha256", required=True)
    parser.add_argument("--phase", choices=["preflight", "suite", "full", "partial", "resume"], default="suite")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or args.output.is_symlink():
        parser.error("Preserve existing output; select a fresh directory")
    out.mkdir(parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    started = time.monotonic()

    def progress(stage, **fields):
        row = {"stage": stage, "phase": args.phase, "elapsed_seconds": time.monotonic()-started, **fields}
        with (out / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()

    progress("started")
    try:
        if args.phase == "preflight":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            assert not list(Path('/dev').glob('nvidia*')), "CPU preflight requires no GPU device nodes"
        if args.phase == "suite":
            for phase in ["full", "partial", "resume"]:
                progress("worker_start", worker_phase=phase)
                command = [sys.executable, "-B", str(Path(__file__).resolve()), str(out / phase),
                           "--phase", phase, "--dependency-lock-sha256", args.dependency_lock_sha256]
                with (out / (phase + ".stdout.log")).open("w") as stdout, (out / (phase + ".stderr.log")).open("w") as stderr:
                    subprocess.run(command, check=True, timeout=180, stdout=stdout, stderr=stderr)
                progress("worker_finished", worker_phase=phase)
            progress("comparison_import_torch")
            import torch

            def equal(a, b):
                if isinstance(a, torch.Tensor):
                    return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
                if type(a) is not type(b):
                    return False
                if isinstance(a, dict):
                    return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
                if isinstance(a, (tuple, list)):
                    return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
                return a == b

            full = torch.load(out / "full/checkpoint.pt", map_location="cpu", weights_only=True)
            resumed = torch.load(out / "resume/checkpoint.pt", map_location="cpu", weights_only=True)
            assert full["step"] == resumed["step"] == 2
            assert equal(full, resumed), "Resumed base/adapters/optimizer/RNG/losses differ from uninterrupted run"
            progress("checkpoint_comparison_passed")
            save_json(out / "result.json", {"passed": True, "three_separate_worker_processes": True,
                      "exact_resumed_vs_uninterrupted_checkpoint": True, "optimizer_steps": 2,
                      "scope": "Tiny random NF4 matrix, FP16 compute, FP32 rank4 adapters and AdamW; no HF loader or full-model fit",
                      "full_model_QLoRA_qualified": False, "agent_quality_qualified": False})
            return
        progress("import_dependency_validator")
        from hermes_training.training import dependency_lock
        progress("package_metadata")
        versions = {name: importlib.metadata.version(name) for name in ["torch", "bitsandbytes", "transformers", "peft", "trl", "accelerate", "datasets"]}
        lock = dependency_lock({"dependency_lock_file": "experiments/p100-cu126/uv.lock",
                                "dependency_lock_sha256": args.dependency_lock_sha256}, versions)
        assert versions["bitsandbytes"] == "0.49.0"
        progress("import_torch")
        import torch
        progress("import_bitsandbytes")
        import bitsandbytes as bnb

        progress("hash_cuda126_library")
        library = Path(bnb.__file__).parent / "libbitsandbytes_cuda126.so"
        with library.open("rb") as source:
            library_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        assert library_sha256 == "f32d6c1a7c06b78b4e72d72d78edce7ee377a64bb3f08815d8afbf40b963d413"
        progress("pinned_imports_and_binary_passed")
        if args.phase == "preflight":
            assert not torch.cuda.is_available()
            save_json(out / "result.json", {"passed": True, "CPU_only_preflight": True,
                      "no_GPU_device_nodes": True, "versions": versions, "lock": lock,
                      "bnb_cuda126_sha256": library_sha256, "elapsed_seconds": time.monotonic()-started,
                      "GPU_kernel_or_training_qualified": False})
            return
        progress("GPU_admission")
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.get_device_capability() == (6, 0)
        assert "P100" in torch.cuda.get_device_name()
        free, total = torch.cuda.mem_get_info()
        assert free > total * .95, "GPU is not idle; operator must reserve it before qualification"
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(3407)
        torch.cuda.manual_seed_all(3407)
        contract = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "lock": lock, "versions": versions, "bnb_cuda126_sha256": library_sha256,
                    "device": torch.cuda.get_device_name(),
                    "compute_capability": [6, 0], "seed": 3407, "quant_type": "nf4",
                    "compute_dtype": "fp16", "adapter_dtype": "fp32", "rank": 4}
        base = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.float16,
                                compress_statistics=True, quant_type="nf4")
        a = torch.nn.Parameter(torch.randn(4, 64, device="cuda", dtype=torch.float32) * .01)
        b = torch.nn.Parameter(torch.zeros(64, 4, device="cuda", dtype=torch.float32))
        optimizer = torch.optim.AdamW([a, b], lr=.001, foreach=False)
        progress("adapter_and_optimizer_created")

        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().as_subclass(torch.Tensor).cpu().clone()
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu(v) for v in value]
            return value

        if args.phase == "resume":
            checkpoint = torch.load(out.parent / "partial/checkpoint.pt", map_location="cpu", weights_only=True)
            assert checkpoint["contract"] == contract and checkpoint["step"] == 1
            base.weight = bnb.nn.Params4bit.from_prequantized(checkpoint["base_weight"],
                          dict(checkpoint["base_quant_state"]), device="cuda", module=base)
            with torch.no_grad():
                a.copy_(checkpoint["adapters"][0]); b.copy_(checkpoint["adapters"][1])
            optimizer.load_state_dict(checkpoint["optimizer"])
            torch.set_rng_state(checkpoint["cpu_rng"])
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            start = checkpoint["step"]
            losses = checkpoint["losses"]
        else:
            base = base.to("cuda")
            start, losses = 0, []
        base.requires_grad_(False)
        progress("quantized_base_ready", resumed_from_step=start)
        assert base.weight.quant_state.quant_type == "nf4"
        original_weight = cpu(base.weight)
        original_adapters = [cpu(a), cpu(b)]
        for step in range(start, 1 if args.phase == "partial" else 2):
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
            prediction = base(x)
            assert prediction.dtype == torch.float16
            loss = (prediction.float() + (x.float() @ a.T) @ b.T).square().mean()
            assert torch.isfinite(loss).item()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in [a, b, x])
            optimizer.step()
            assert all(torch.isfinite(p).all().item() for p in [a, b])
            assert base.weight.grad is None and torch.equal(original_weight, cpu(base.weight))
            losses.append(loss.item())
            progress("optimizer_step_finished", step=step+1, loss=losses[-1])
        if args.phase != "partial":
            assert all(not torch.equal(old, cpu(new)) for old, new in zip(original_adapters, [a, b]))
        torch.cuda.synchronize()
        torch.save({"contract": contract, "step": len(losses), "losses": losses,
                    "base_weight": cpu(base.weight), "base_quant_state": cpu(base.weight.quant_state.as_dict(packed=True)),
                    "adapters": [cpu(a), cpu(b)], "optimizer": cpu(optimizer.state_dict()),
                    "cpu_rng": torch.get_rng_state(), "cuda_rng": cpu(torch.cuda.get_rng_state_all())}, out / "checkpoint.pt")
        progress("checkpoint_saved")
        save_json(out / "result.json", {"passed": True, "phase": args.phase, "contract": contract,
                  "completed_steps": len(losses), "losses": losses,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "frozen_packed_base_unchanged": True})
    except BaseException as error:
        progress("error", error_type=type(error).__name__)
        save_json(out / "error.json", {"type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
