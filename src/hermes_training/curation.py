"""Stage wire histories for review; importing never approves training data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .data import DataError, digest, payload, reject_secrets


def stage(request_path, final_path, output, *, record_id, task_group, permission):
    """Import an OpenAI request history plus its separately captured final text.

    This is deliberately not a transport-response parser. A human must establish
    that the final text belongs to this request, the history is complete, and the
    independently tested outcome merits approval. Compacted histories can be
    incomplete even when their tool-call IDs are internally consistent.
    """
    if any(not isinstance(v, str) or not v.strip() for v in (record_id, task_group, permission)):
        raise DataError("Record ID, task family and source permission are required")
    request_path, final_path, output = map(Path, (request_path, final_path, output))
    raw, final_raw = request_path.read_bytes(), final_path.read_bytes()
    request = json.loads(raw)
    if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
        raise DataError("Expected a wire request with a message history")
    if not isinstance(request.get("tools"), list) or not request["tools"]:
        raise DataError("Actual tool definitions are required")
    final = final_raw.decode("utf-8")
    if not final.strip():
        raise DataError("A separately captured final answer is required")
    messages, removed = [], 0
    for original in request["messages"]:
        if not isinstance(original, dict) or original.get("role") not in ("system", "user", "assistant", "tool"):
            raise DataError("Unsupported wire message")
        if original.get("content") is not None and not isinstance(original["content"], str):
            raise DataError("Only text histories are supported")
        removed += sum(original.get(k) not in (None, "", []) for k in
                       ("reasoning_content", "reasoning", "reasoning_details", "thinking", "analysis"))
        message = {"role": original["role"], "content": original.get("content")}
        for key in ("tool_call_id", "name"):
            if key in original:
                message[key] = original[key]
        if original.get("tool_calls"):
            if not isinstance(original["tool_calls"], list):
                raise DataError("Malformed tool calls")
            calls = []
            for call in original["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("function"), dict):
                    raise DataError("Malformed function call")
                function = call["function"]
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError as exc:
                        raise DataError("Invalid JSON tool arguments") from exc
                if not isinstance(arguments, dict):
                    raise DataError("Tool arguments must decode to an object")
                calls.append({"id": call.get("id"), "type": "function",
                              "function": {"name": function.get("name"), "arguments": arguments}})
            message["tool_calls"] = calls
        messages.append(message)
    messages.append({"role": "assistant", "content": final})
    record = {"id": record_id, "task_group": task_group,
              "source": {"kind": "reviewed_trajectory", "license": permission,
                         "request_sha256": hashlib.sha256(raw).hexdigest(),
                         "final_text_sha256": hashlib.sha256(final_raw).hexdigest()},
              "messages": messages, "tools": request["tools"],
              "review": {"status": "pending", "reviewer": None, "checks": []}}
    record["review"]["content_sha256"] = digest(payload(record))
    reject_secrets(record)
    from .data import validate_conversation
    validate_conversation(messages, request["tools"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"staged_records": 1, "approved_records": 0, "removed_reasoning_fields": removed,
            "content_sha256": record["review"]["content_sha256"],
            "warning": "Pending review: verify complete history, final-answer provenance, permissions and independent behavioral evidence."}
