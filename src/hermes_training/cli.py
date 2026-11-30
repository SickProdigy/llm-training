import argparse
import json
import sys
from pathlib import Path

from .data import DataError, load_records, prepare
from .bundles import bundle, verify_bundle
from .curation import stage
from .evaluation import compare
from .device import check_device
from .qualification import qualification_plan
from .training import base_checkpoint, export_plan, hardware, merge, plan, run


def main():
    parser = argparse.ArgumentParser(description="Reviewed Hermes tool-use training and qualification")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware")
    device = sub.add_parser("check-device", help="Tiny CUDA prerequisite on an idle training PC; not model-fit qualification")
    device.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    qualification = sub.add_parser("qualification-plan", help="Write a bounded model/save/resume plan; no execution")
    qualification.add_argument("config"); qualification.add_argument("data"); qualification.add_argument("output")
    staging = sub.add_parser("stage-trajectory")
    staging.add_argument("request"); staging.add_argument("final"); staging.add_argument("output")
    staging.add_argument("--id", required=True); staging.add_argument("--task-group", required=True)
    staging.add_argument("--permission", required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("before"); comparison.add_argument("after")
    merging = sub.add_parser("merge")
    merging.add_argument("run"); merging.add_argument("output")
    base = sub.add_parser("base-checkpoint", help="Serialize the identical training base without loading LoRA weights")
    base.add_argument("run"); base.add_argument("output")
    base.add_argument("--minimum-free-gib", type=float, help="Explicit export-only storage floor; at least100GiB")
    validate = sub.add_parser("validate")
    validate.add_argument("source")
    validate.add_argument("--allow-synthetic", action="store_true")
    prep = sub.add_parser("prepare")
    prep.add_argument("source"); prep.add_argument("output")
    prep.add_argument("--holdout", action="append", required=True)
    prep.add_argument("--allow-synthetic", action="store_true")
    packing = sub.add_parser("bundle-data")
    packing.add_argument("source"); packing.add_argument("prepared"); packing.add_argument("output")
    packing.add_argument("--allow-synthetic", action="store_true")
    checking = sub.add_parser("verify-bundle")
    checking.add_argument("path")
    checking.add_argument("--allow-synthetic", action="store_true")
    for name in ("plan", "train"):
        p = sub.add_parser(name)
        p.add_argument("config"); p.add_argument("data")
        if name == "train":
            p.add_argument("output"); p.add_argument("--resume"); p.add_argument("--allow-synthetic", action="store_true")
    export = sub.add_parser("export-plan")
    export.add_argument("run"); export.add_argument("llama_root"); export.add_argument("output")
    export.add_argument("--quant", default="Q6_K")
    args = parser.parse_args()
    try:
        if args.command == "hardware":
            result = hardware()
        elif args.command == "check-device":
            result = check_device(args.dtype)
        elif args.command == "qualification-plan":
            result = qualification_plan(args.config, args.data, args.output)
        elif args.command == "stage-trajectory":
            result = stage(args.request, args.final, args.output, record_id=args.id,
                           task_group=args.task_group, permission=args.permission)
        elif args.command == "compare":
            result = compare(args.before, args.after)
        elif args.command == "merge":
            result = merge(args.run, args.output)
        elif args.command == "base-checkpoint":
            result = base_checkpoint(args.run, args.output,
                                     minimum_free_gib=args.minimum_free_gib)
        elif args.command == "validate":
            result = {"valid_records": len(load_records(args.source, allow_synthetic=args.allow_synthetic)), "synthetic_allowed": args.allow_synthetic}
        elif args.command == "prepare":
            result = prepare(args.source, args.output, args.holdout, allow_synthetic=args.allow_synthetic)
        elif args.command == "bundle-data":
            result = bundle(args.source, args.prepared, args.output, allow_synthetic=args.allow_synthetic)
        elif args.command == "verify-bundle":
            result = verify_bundle(args.path, allow_synthetic=args.allow_synthetic)
        elif args.command == "plan":
            result = plan(args.config, args.data)
        elif args.command == "train":
            result = run(args.config, args.data, args.output, resume=args.resume, allow_synthetic=args.allow_synthetic)
        else:
            result = export_plan(args.run, args.llama_root, args.output, args.quant)
        print(json.dumps(result, indent=2))
    except (DataError, OSError, ValueError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
