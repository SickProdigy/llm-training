"""Portable reviewed data only: no checkpoints, credentials, or raw captures."""
import hashlib
import json
from pathlib import Path

from .data import DataError, canonical, load_records, verify_prepared

FILES = {"source.jsonl", "prepared/manifest.json", "prepared/train.jsonl", "prepared/eval.jsonl"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise DataError("Invalid data bundle JSON") from exc
    if not isinstance(value, dict):
        raise DataError("Data bundle manifests must be objects")
    return value


def bound_source(source, prepared, *, allow_synthetic=False):
    source, prepared = Path(source), Path(prepared)
    if source.is_symlink() or prepared.is_symlink() or (prepared / "manifest.json").is_symlink():
        raise DataError("Refusing symlinked data inputs")
    if not source.is_file() or not prepared.is_dir() or not all((prepared / name).is_file() for name in ("manifest.json", "train.jsonl", "eval.jsonl")):
        raise DataError("Reviewed source and prepared inputs must be regular files")
    rows = load_records(source, allow_synthetic=allow_synthetic)
    raw_manifest = object_json(prepared / "manifest.json")
    if not isinstance(raw_manifest.get("files"), dict) or any(
        not isinstance(raw_manifest.get(key), list) or not raw_manifest[key]
        or any(not isinstance(value, str) or not value for value in raw_manifest[key])
        or len(set(raw_manifest[key])) != len(raw_manifest[key])
        for key in ("train_ids", "eval_ids", "train_groups", "eval_groups")
    ):
        raise DataError("Invalid prepared split metadata")
    manifest = verify_prepared(prepared)
    if sha(source) != manifest.get("source_sha256"):
        raise DataError("Reviewed source does not match prepared manifest")
    groups = {r["task_group"] for r in rows}
    train_groups, eval_groups = set(manifest["train_groups"]), set(manifest["eval_groups"])
    if groups != train_groups | eval_groups or not train_groups or not eval_groups:
        raise DataError("Prepared groups do not cover the reviewed source")
    synthetic = any(r["source"]["kind"] == "synthetic_example" for r in rows)
    if manifest.get("synthetic_only_smoke") is not synthetic:
        raise DataError("Prepared source-kind label changed")
    for split, selected in (("train", train_groups), ("eval", eval_groups)):
        records = [r for r in rows if r["task_group"] in selected]
        expected = "".join(canonical({"messages": r["messages"], "tools": r["tools"]}) + "\n" for r in records).encode()
        if [r["id"] for r in records] != manifest.get(split + "_ids") or (prepared / (split + ".jsonl")).read_bytes() != expected:
            raise DataError("Prepared split differs from the approved source")
    return manifest


def bundle(source, prepared, output, *, allow_synthetic=False):
    manifest = bound_source(source, prepared, allow_synthetic=allow_synthetic)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise DataError("Refusing to overwrite an existing data bundle")
    # Read only these four explicit files; never copy a private-data directory.
    contents = {"source.jsonl": Path(source).read_bytes(), **{
        "prepared/" + name: (Path(prepared) / name).read_bytes()
        for name in ("manifest.json", "train.jsonl", "eval.jsonl")}}
    output.mkdir(parents=True)
    (output / "prepared").mkdir()
    for name, data in contents.items():
        (output / name).write_bytes(data)
    receipt = {"format": 1, "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
               "synthetic_only_smoke": manifest["synthetic_only_smoke"],
               "validator_sha256": sha(Path(__file__).with_name("data.py")),
               "bundle_code_sha256": sha(__file__),
               "scope": "Reviewed source plus exact prepared split only. Attestations remain claims requiring independent evidence review; no raw evidence, weights, checkpoints or credentials included."}
    (output / "bundle.json").write_text(json.dumps(receipt, indent=2) + "\n")
    verify_bundle(output, allow_synthetic=allow_synthetic)
    return receipt


def verify_bundle(path, *, allow_synthetic=False):
    path = Path(path)
    if path.is_symlink():
        raise DataError("Refusing symlinked data bundle")
    entries = list(path.rglob("*"))
    if any(p.is_symlink() for p in entries) or {p.relative_to(path).as_posix() for p in entries} != FILES | {"bundle.json", "prepared"}:
        raise DataError("Bundle must contain exactly the declared data files")
    receipt = object_json(path / "bundle.json")
    if receipt.get("format") != 1 or not isinstance(receipt.get("files"), dict) or set(receipt["files"]) != FILES:
        raise DataError("Unsupported data bundle manifest")
    for name, expected in receipt["files"].items():
        if not (path / name).is_file() or sha(path / name) != expected:
            raise DataError("Bundle file checksum mismatch")
    manifest = bound_source(path / "source.jsonl", path / "prepared", allow_synthetic=allow_synthetic)
    if receipt.get("synthetic_only_smoke") is not manifest["synthetic_only_smoke"]:
        raise DataError("Bundle source-kind label changed")
    return {"passed": True, "format": 1, "files_verified": len(FILES),
            "train_records": len(manifest["train_ids"]), "eval_records": len(manifest["eval_ids"]),
            "synthetic_only_smoke": manifest["synthetic_only_smoke"],
            "source_and_split_revalidated": True, "training_hardware_qualified": False}
