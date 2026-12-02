"""Validate complete tool conversations and split by task family, never by turn."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator


# Behavioral benchmarks stay outside both SFT and loss-evaluation datasets.
# Dependent followups must retain this family (or a slash-delimited child).
RESERVED_BEHAVIORAL_FAMILIES = frozenset({
    "nicotine-announcer-queued-send-authority-v1",
    "nicotine-autospam-rate-enforcement-transition-v1",
    "nicotine-arr-worker-admission-cooldown-v1",
    "nicotine-wolfram-queryresult-error-envelope-v1",
    "nicotine-example-local-session-status-v1",
    "nicotine-beets-pending-folder-cancel-v1",
    "nicotine-api-search-response-pagination-v1",
    "nicotine-booksearch-local-limit-option-v1",
    "nicotine-localai-request-redirect-refusal-v1",
    "nicotine-localai-generation-lifecycle-v1",
    "nicotine-api-dispatch-queued-expiry-v1",
    "nicotine-booksearch-provider-response-shape-v1",
    "nicotine-example-local-echo-command-v1",
    "nicotine-booksearch-remote-trigger-boundary-v1",
    "nicotine-localai-visible-response-text-v1",
    "nicotine-localai-http-error-detail-redaction-v1",
    "nicotine-localai-base-url-composition-v1",
})


class DataError(ValueError):
    pass


def reject_reserved_family(group):
    if isinstance(group, str) and any(
        group == family or group.startswith(family + "/")
        for family in RESERVED_BEHAVIORAL_FAMILIES
    ):
        raise DataError("Reserved behavioral family cannot enter SFT or loss evaluation")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def payload(record):
    return {key: record[key] for key in ("id", "task_group", "source", "messages", "tools")}


def reject_secrets(value):
    # This is a rejection screen, not a guarantee of anonymization. Human review
    # is still necessary; never silently replace values inside executable calls.
    text = canonical(value)
    patterns = [r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\b(?:ghp_|github_pat_|hf_)[A-Za-z0-9_]{16,}",
                r"(?i)Bearer\s+[A-Za-z0-9_.-]{16,}",
                r'(?i)"(?:password|api_key|access_token|authorization|cookie)"\s*:\s*"[^"<>]{8,}"',
                r"https?://[^/\s:@]+:[^/\s@]+@"]
    if any(re.search(pattern, text) for pattern in patterns):
        raise DataError("Possible credential material: quarantine and review the record")


def validate(record, *, allow_synthetic=False):
    if not isinstance(record, dict):
        raise DataError("A record must be an object")
    for key in ("id", "task_group", "source", "review", "messages", "tools"):
        if key not in record:
            raise DataError(f"Missing field: {key}")
    if any(not isinstance(record[k], str) or not record[k].strip() for k in ("id", "task_group")):
        raise DataError("id and task_group must be nonempty strings")
    reject_reserved_family(record["task_group"])
    source = record["source"]
    if not isinstance(source, dict) or source.get("kind") not in ("reviewed_trajectory", "curated_demonstration", "synthetic_example"):
        raise DataError("Explicit source kind is required")
    if source["kind"] == "synthetic_example" and not allow_synthetic:
        raise DataError("Synthetic examples are documentation fixtures, not approved training data")
    if not isinstance(source.get("license"), str) or not source["license"].strip():
        raise DataError("Source license or permission statement is required")
    review = record["review"]
    if not isinstance(review, dict) or review.get("status") != "approved" or not review.get("reviewer"):
        raise DataError("Independent approval with reviewer is required")
    if review.get("content_sha256") != digest(payload(record)):
        raise DataError("Approval does not match the current conversation and tool schemas")
    checks = review.get("checks")
    if not isinstance(checks, list) or not checks or any(not isinstance(c, dict) or c.get("passed") is not True for c in checks):
        raise DataError("All independent review checks must have passed")
    if any(not c.get("name") or not re.fullmatch(r"[0-9a-f]{64}", c.get("evidence_sha256", "")) for c in checks):
        raise DataError("Each review check needs its evidence SHA-256")
    reject_secrets(record)
    validate_conversation(record["messages"], record["tools"])
    if source["kind"] == "curated_demonstration":
        derivation = source.get("derivation")
        if not isinstance(derivation, dict) or not re.fullmatch(r"[0-9a-f]{64}", derivation.get("capture_sha256", "")):
            raise DataError("Curated demonstrations require a source capture checksum")
        if derivation.get("original_task_group") != record["task_group"]:
            raise DataError("Curated components must retain their original task family")
        if any(derivation.get(k) is not True for k in ("authored_context", "authored_final", "tool_calls_and_results_unchanged")):
            raise DataError("Curated demonstrations must disclose authored context/final and unchanged actual calls/results")
        if not isinstance(derivation.get("scope"), str) or not derivation["scope"].strip():
            raise DataError("Curated demonstrations require an explicit component scope")
        actual = [c["id"] for m in record["messages"] for c in m.get("tool_calls", [])]
        if derivation.get("selected_call_ids") != actual:
            raise DataError("Curated demonstration call IDs differ from its derivation")
    return record


def validate_conversation(messages, tools):
    """Check conversation structure only; this does not approve a record."""
    if not isinstance(tools, list) or not tools:
        raise DataError("Tool schemas must be a nonempty list")
    schemas = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise DataError("Expected OpenAI-compatible function tool schemas")
        function = tool["function"]
        name, parameters = function.get("name"), function.get("parameters")
        if not isinstance(name, str) or not name or name in schemas or not isinstance(parameters, dict):
            raise DataError("Invalid or duplicate tool definition")
        if parameters.get("type") != "object":
            raise DataError("Tool arguments must use an object JSON schema")
        try:
            Draft202012Validator.check_schema(parameters)
        except Exception as exc:
            raise DataError("Invalid tool JSON schema") from exc
        # Do not fetch remote references while validating private datasets.
        if re.search(r'"\$ref"\s*:\s*"(?!#)', canonical(parameters)):
            raise DataError("External schema references are not allowed")
        schemas[name] = Draft202012Validator(parameters)
    if not isinstance(messages, list) or len(messages) < 4:
        raise DataError("Expected a complete user / assistant-tool / tool-result / assistant conversation")
    pending, used, have_user, have_call = {}, set(), False, False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise DataError("Message must be an object")
        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise DataError("Unsupported message role")
        if any(message.get(key) not in (None, "", []) for key in
               ("reasoning_content", "reasoning", "reasoning_details", "thinking", "analysis")):
            raise DataError("Hidden reasoning must be excluded from training trajectories")
        if message.get("content") is not None and not isinstance(message["content"], str):
            raise DataError("Only text-only trajectories are supported")
        if role == "assistant" and re.search(r"</?(?:think|analysis)>", message.get("content") or "", re.I):
            raise DataError("Assistant reasoning delimiters must be excluded from training trajectories")
        if role == "system" and index != 0:
            raise DataError("System message must be first")
        if pending and role != "tool":
            raise DataError("Assistant tool calls must receive all tool results before continuing")
        if role == "user":
            have_user = True
        calls = message.get("tool_calls")
        if calls:
            if role != "assistant" or not have_user or not isinstance(calls, list):
                raise DataError("Invalid tool-call message")
            for call in calls:
                if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("function"), dict):
                    raise DataError("Malformed function call")
                call_id = call.get("id")
                function = call["function"]
                name, arguments = function.get("name"), function.get("arguments")
                if not isinstance(call_id, str) or not call_id or call_id in used or name not in schemas:
                    raise DataError("Duplicate call ID or undeclared tool")
                if not isinstance(arguments, dict):
                    raise DataError("TRL trajectories require decoded object arguments, not JSON strings")
                errors = list(schemas[name].iter_errors(arguments))
                if errors:
                    raise DataError("Tool arguments do not match the declared schema")
                pending[call_id] = name
                used.add(call_id)
                have_call = True
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending or not isinstance(message.get("content"), str):
                raise DataError("Orphan, duplicate, or empty tool response")
            if "name" in message and message["name"] != pending[call_id]:
                raise DataError("Tool response name does not match its call")
            del pending[call_id]
    if pending or not have_call or messages[-1].get("role") != "assistant" or messages[-1].get("tool_calls") or not messages[-1].get("content"):
        raise DataError("Conversation must end with a final assistant response after completed tool results")


def load_records(path, *, allow_synthetic=False):
    records, ids, contents, groups_by_prompt = [], set(), set(), {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = validate(json.loads(line), allow_synthetic=allow_synthetic)
        except (ValueError, TypeError) as exc:
            raise DataError(f"Record {number}: {exc}") from exc
        content = digest({k: record[k] for k in ("messages", "tools")})
        prompt = digest([m["content"] for m in record["messages"] if m["role"] == "user"])
        if record["id"] in ids or content in contents:
            raise DataError("Duplicate record ID or conversation")
        if prompt in groups_by_prompt and groups_by_prompt[prompt] != record["task_group"]:
            raise DataError("Same user task appears under different task groups")
        ids.add(record["id"]); contents.add(content); groups_by_prompt[prompt] = record["task_group"]
        records.append(record)
    if not records:
        raise DataError("No validated records")
    return records


def prepare(source, output, holdout_groups, *, allow_synthetic=False):
    records = load_records(source, allow_synthetic=allow_synthetic)
    holdouts = set(holdout_groups)
    groups = {r["task_group"] for r in records}
    if not holdouts or not holdouts < groups:
        raise DataError("Specify existing held-out groups and leave at least one training group")
    train = [r for r in records if r["task_group"] not in holdouts]
    evaluation = [r for r in records if r["task_group"] in holdouts]
    output = Path(output)
    if output.exists():
        raise DataError("Refusing to overwrite an existing prepared dataset")
    output.mkdir(parents=True)
    files = {}
    for name, rows in (("train", train), ("eval", evaluation)):
        data = "".join(canonical({"messages": r["messages"], "tools": r["tools"]}) + "\n" for r in rows)
        file = output / f"{name}.jsonl"
        file.write_text(data)
        files[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = {"format": 1, "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                "files": files, "train_ids": [r["id"] for r in train], "eval_ids": [r["id"] for r in evaluation],
                "train_groups": sorted(groups - holdouts), "eval_groups": sorted(holdouts),
                "synthetic_only_smoke": any(r["source"]["kind"] == "synthetic_example" for r in records),
                "independent_review": "Approval attestations checked; evidence contents still require independent review."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_prepared(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != 1 or set(manifest.get("files", {})) != {"train.jsonl", "eval.jsonl"}:
        raise DataError("Unsupported prepared manifest")
    for key in ("train_groups", "eval_groups"):
        for group in manifest.get(key, []):
            reject_reserved_family(group)
    for name, expected in manifest["files"].items():
        if (path / name).is_symlink() or hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise DataError("Prepared data changed after validation")
    if not manifest.get("train_ids") or not manifest.get("eval_ids") or set(manifest["train_groups"]) & set(manifest["eval_groups"]):
        raise DataError("Invalid held-out split")
    return manifest
