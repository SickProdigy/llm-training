"""Read-only comparison of a verified prepared corpus with captured deployment tools.

This checks names, parameter-schema equality and argument-schema acceptance only.
It neither rewrites captures nor proves execution semantics or model quality.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from hermes_training.data import verify_prepared


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def audit(prepared, capture):
    prepared = Path(prepared)
    verify_prepared(prepared)
    manifest = json.loads((prepared / "manifest.json").read_text())
    payload = json.loads(Path(capture).read_text())
    tools = payload["tools"] if isinstance(payload, dict) else payload
    current = {tool.get("function", tool)["name"]: tool.get("function", tool) for tool in tools}
    if len(current) != len(tools):
        raise ValueError("Duplicate deployment tool names")
    records = []
    for split in ("train", "eval"):
        rows = [json.loads(line) for line in (prepared / (split + ".jsonl")).read_text().splitlines()]
        ids = manifest[split + "_ids"]
        if len(rows) != len(ids):
            raise ValueError("Manifest row order/count differs")
        for record_id, row in zip(ids, rows):
            source = {tool.get("function", tool)["name"]: tool.get("function", tool) for tool in row["tools"]}
            missing = sorted(set(source) - set(current))
            same = sorted(name for name in source.keys() & current.keys()
                          if canonical(source[name].get("parameters", {})) == canonical(current[name].get("parameters", {})))
            different = sorted((source.keys() & current.keys()) - set(same))
            call_count = Counter()
            incompatible = []
            for message in row["messages"]:
                if message["role"] != "assistant":
                    continue
                for call in message.get("tool_calls", []) or []:
                    function = call["function"]
                    name = function["name"]
                    call_count[name] += 1
                    if name not in current:
                        continue
                    args = function["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    errors = list(Draft202012Validator(current[name].get("parameters", {})).iter_errors(args))
                    if errors:
                        # Do not emit argument values, private paths or error messages.
                        incompatible.append({"tool": name, "schema_error_paths": [list(e.schema_path) for e in errors]})
            records.append({"id": record_id, "split": split, "source_tool_names": sorted(source),
                            "missing_deployment_tools": missing, "equal_parameter_schemas": same,
                            "different_parameter_schemas": different, "actual_call_counts": dict(call_count),
                            "arguments_rejected_by_current_schema": incompatible,
                            "names_and_arguments_compatible": not missing and not incompatible})
    return {"prepared_source_valid": True, "prepared_manifest_sha256": hashlib.sha256((prepared / "manifest.json").read_bytes()).hexdigest(),
            "deployment_tool_count": len(current), "deployment_tools_sha256": hashlib.sha256(canonical(tools)).hexdigest(),
            "records": records, "all_records_names_and_arguments_compatible": all(r["names_and_arguments_compatible"] for r in records),
            "scope": "Static interface audit, not native replay, semantic compatibility, token-fit, training or model-quality evidence",
            "source_or_weights_changed": False, "model_calls": 0, "forge_mutations": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-compatible", action="store_true", help="Exit2 if tool names or actual arguments do not match the target interface")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to replace an existing audit")
    result = audit(args.prepared, args.capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"records": len(result["records"]), "all_names_and_arguments_compatible": result["all_records_names_and_arguments_compatible"]}))
    if args.require_compatible and not result["all_records_names_and_arguments_compatible"]:
        raise SystemExit(2)
