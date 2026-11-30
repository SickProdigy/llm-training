"""Prepare an inspectable bounded model smoke on the intended training PC."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .data import DataError, digest, verify_prepared
from .training import config, dependency_lock


def qualification_plan(config_path, data_path, output):
    original = config(config_path)
    selected_lock = dependency_lock(original)
    data = Path(data_path).resolve()
    manifest = verify_prepared(data)
    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise DataError("Qualification output exists; preserve it and choose a fresh path")
    destination = destination.absolute()
    ancestor = destination.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    bounded = dict(original, max_steps=2, save_steps=1)
    # Same checkpoint, dtype, context, adapters, batch/accumulation and data.
    # Only duration/checkpoint cadence change; no model is loaded by this command.
    bounded_path = destination / "bounded-config.json"
    run = destination / "run"
    if selected_lock["file"] == "uv.lock":
        prefix = ["uv", "run", "--frozen", "--extra", "train", "hermes-train"]
    else:
        project = Path(__file__).resolve().parents[2] / Path(selected_lock["file"]).parent
        prefix = ["uv", "run", "--project", str(project), "--frozen", "hermes-train"]
    command = prefix + ["train",
               str(bounded_path), str(data), str(run)]
    if manifest["synthetic_only_smoke"]:
        command.append("--allow-synthetic")
    result = {
        "format": 1, "starts_training": False, "downloads_weights": False,
        "training_hardware_qualified": False, "model_fit_tested": False,
        "source_config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "planner_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "trainer_source_sha256": hashlib.sha256(Path(__file__).with_name("training.py").read_bytes()).hexdigest(),
        "device_source_sha256": hashlib.sha256(Path(__file__).with_name("device.py").read_bytes()).hexdigest(),
        "dependency_lock_file": selected_lock["file"],
        "dependency_lock_sha256": selected_lock["sha256"],
        "original_config": original, "bounded_config": bounded,
        "dataset_manifest_sha256": digest(manifest),
        "source_sha256": manifest["source_sha256"],
        "synthetic_only_smoke": manifest["synthetic_only_smoke"],
        "changed_config_fields": [key for key in sorted(bounded) if bounded[key] != original.get(key)],
        "commands": {
            "device_prerequisite": prefix + ["check-device", "--dtype", original["dtype"]],
            "initial_two_steps": command,
            "resume_from_step_one": command + ["--resume", str(run / "checkpoint-1")],
        },
        "expected_evidence": ["run/run-contract.json", "run/device-prerequisite-*.json",
                              "run/checkpoint-1/trainer_state.json", "run/adapter/adapter_model.safetensors",
                              "run/training-result.json"],
        "execution_requirements": [
            "Generate this host-path plan on the actual idle dedicated training PC; do not run it alongside production inference.",
            "The real trainer enforces its configured output/cache admission reserves and exact resume contract.",
            "Independently record device placement, GPU/host peaks, swap and free disk during loader, optimizer, save and resume.",
            "Inspect source-token/label correspondence, finite updates, checkpoint state and terminal status.",
        ],
        "limits": [
            "This file is a plan, not execution evidence or permission to skip hardware qualification.",
            "Two steps exercise sampled batches; they do not prove full-window/worst-batch memory headroom.",
            "The second invocation resumes from checkpoint-1 and replaces current adapter/result outputs; preserve initial logs/results first.",
            "A successful smoke does not qualify model quality, unseen behavior or a larger/different training configuration.",
        ],
    }
    contents = {"bounded-config.json": json.dumps(bounded, indent=2) + "\n",
                "plan.json": json.dumps(result, indent=2) + "\n"}
    planned_bytes = sum(len(text.encode()) for text in contents.values()) + 1024**2
    if shutil.disk_usage(ancestor).free - planned_bytes < 100 * 1024**3:
        raise DataError("Qualification plan requires the owner's 100 GiB reserve plus plan headroom")
    destination.mkdir(parents=True)
    for name, text in contents.items():
        (destination / name).write_text(text)
    return result


def prepare_backward_diagnostic(model):
    """Establish training/checkpointing mode before an extra memory backward.

    Trainer's on_train_begin precedes training_step's recursive model.train().
    A loaded base may retain eval children inside a training PEFT wrapper.
    This helper must only be called for a diagnostic intended to match training.
    """
    model.train()
    checkpoints = {
        name: {"training": bool(module.training),
               "gradient_checkpointing": bool(module.gradient_checkpointing)}
        for name, module in model.named_modules()
        if hasattr(module, "gradient_checkpointing")
    }
    if not model.training or not any(
        row["training"] and row["gradient_checkpointing"] for row in checkpoints.values()
    ):
        raise DataError("Backward memory diagnostic requires active training-mode checkpointing")
    return {"training": True, "checkpoint_modules": checkpoints,
            "scope": "Mode prerequisite only; not model fit or numerical qualification"}
