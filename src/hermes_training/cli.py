import argparse
import json
import sys
from pathlib import Path

from .data import DataError, load_records, prepare
from .training import export_plan, hardware, plan, run


def main():
    parser = argparse.ArgumentParser(description="Reviewed Hermes tool-use training and qualification")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware")
    validate = sub.add_parser("validate")
    validate.add_argument("source")
    validate.add_argument("--allow-synthetic", action="store_true")
    prep = sub.add_parser("prepare")
    prep.add_argument("source"); prep.add_argument("output")
    prep.add_argument("--holdout", action="append", required=True)
    prep.add_argument("--allow-synthetic", action="store_true")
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
        elif args.command == "validate":
            result = {"valid_records": len(load_records(args.source, allow_synthetic=args.allow_synthetic)), "synthetic_allowed": args.allow_synthetic}
        elif args.command == "prepare":
            result = prepare(args.source, args.output, args.holdout, allow_synthetic=args.allow_synthetic)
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
