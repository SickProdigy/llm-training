import copy
import json
import tempfile
import unittest
from pathlib import Path

from hermes_training.data import DataError, digest, load_records, payload, prepare, validate, verify_prepared
from hermes_training.training import assistant_turns, config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/illustrative.jsonl"


class DataTests(unittest.TestCase):
    def record(self):
        return json.loads(EXAMPLES.read_text().splitlines()[0])

    def seal(self, record):
        record["review"]["content_sha256"] = digest(payload(record))
        return record

    def check_bad(self, record):
        with self.assertRaises(DataError):
            validate(self.seal(record), allow_synthetic=True)

    def test_examples_require_opt_in(self):
        with self.assertRaises(DataError):
            load_records(EXAMPLES)
        self.assertEqual(len(load_records(EXAMPLES, allow_synthetic=True)), 3)

    def test_curated_components_disclose_derivation_and_retain_family(self):
        row = self.record()
        row["source"].update(kind="curated_demonstration", derivation={
            "capture_sha256": "a" * 64, "original_task_group": row["task_group"],
            "authored_context": True, "authored_final": True,
            "tool_calls_and_results_unchanged": True, "scope": "Forge action only",
            "selected_call_ids": [row["messages"][1]["tool_calls"][0]["id"]]})
        validate(self.seal(row))
        for key, value in (("capture_sha256", "invalid"), ("original_task_group", "different-family"),
                           ("selected_call_ids", []), ("authored_context", False), ("scope", "")):
            changed = copy.deepcopy(row); changed["source"]["derivation"][key] = value
            with self.subTest(field=key), self.assertRaises(DataError):
                validate(self.seal(changed))

    def test_changed_call_invalidates_approval(self):
        row = self.record()
        row["messages"][1]["tool_calls"][0]["function"]["arguments"]["query"] = "changed"
        with self.assertRaisesRegex(DataError, "Approval"):
            validate(row, allow_synthetic=True)

    def test_synthetic_cannot_be_reclassified_under_existing_approval(self):
        row = self.record()
        row["source"]["kind"] = "reviewed_trajectory"
        with self.assertRaisesRegex(DataError, "Approval"):
            validate(row)

    def test_wrong_call_id(self):
        row = self.record(); row["messages"][2]["tool_call_id"] = "wrong"
        self.check_bad(row)

    def test_hidden_reasoning_fields_rejected(self):
        for key in ("reasoning_content", "reasoning", "reasoning_details", "thinking", "analysis"):
            with self.subTest(field=key):
                row = self.record(); row["messages"][1][key] = "Private reasoning"
                self.check_bad(row)

    def test_assistant_reasoning_tags_rejected(self):
        row = self.record(); row["messages"][-1]["content"] = "<think>Private reasoning</think>Done."
        self.check_bad(row)

    def test_missing_result(self):
        row = self.record(); del row["messages"][2]
        self.check_bad(row)

    def test_duplicate_result(self):
        row = self.record(); row["messages"].insert(3, copy.deepcopy(row["messages"][2]))
        self.check_bad(row)

    def test_undeclared_tool(self):
        row = self.record(); row["messages"][1]["tool_calls"][0]["function"]["name"] = "github_search"
        self.check_bad(row)

    def test_required_arguments(self):
        row = self.record(); row["messages"][1]["tool_calls"][0]["function"]["arguments"] = {}
        self.check_bad(row)

    def test_json_string_arguments_rejected(self):
        row = self.record(); row["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"query":"x"}'
        self.check_bad(row)

    def test_wrong_result_name(self):
        row = self.record(); row["messages"][2]["name"] = "different"
        self.check_bad(row)

    def test_secret_rejected(self):
        row = self.record(); row["messages"][-1]["content"] = "Bearer " + "X"*24
        self.check_bad(row)

    def test_remote_schema_reference_rejected(self):
        row = self.record(); row["tools"][0]["function"]["parameters"]["$ref"] = "https://example.test/private"
        self.check_bad(row)

    def test_failed_review_rejected(self):
        row = self.record(); row["review"]["checks"][0]["passed"] = False
        self.check_bad(row)

    def test_evidence_hash_required(self):
        row = self.record(); row["review"]["checks"][0]["evidence_sha256"] = "no-proof"
        self.check_bad(row)

    def test_tool_result_errors_can_recover(self):
        rows = load_records(EXAMPLES, allow_synthetic=True)
        self.assertEqual(rows[1]["messages"][2]["content"], '{"error":"temporary service failure"}')

    def test_duplicate_conversations_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/"source.jsonl"
            row = self.record(); duplicate = copy.deepcopy(row); duplicate["id"] = "other"
            self.seal(duplicate)
            file.write_text(json.dumps(row)+"\n"+json.dumps(duplicate)+"\n")
            with self.assertRaisesRegex(DataError, "Duplicate"):
                load_records(file, allow_synthetic=True)

    def test_same_task_cannot_cross_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/"source.jsonl"
            row = self.record(); duplicate = copy.deepcopy(row); duplicate["id"] = "other"
            duplicate["task_group"] = "another-group"; duplicate["messages"][-1]["content"] += " Revised answer."
            self.seal(duplicate)
            file.write_text(json.dumps(row)+"\n"+json.dumps(duplicate)+"\n")
            with self.assertRaisesRegex(DataError, "different task groups"):
                load_records(file, allow_synthetic=True)

    def test_split_integrity_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"prepared"
            manifest = prepare(EXAMPLES, output, ["example-heldout"], allow_synthetic=True)
            self.assertFalse(set(manifest["train_groups"]) & set(manifest["eval_groups"]))
            self.assertEqual(len(manifest["train_ids"]), 2)
            self.assertEqual(len(manifest["eval_ids"]), 1)
            verify_prepared(output)
            with (output/"train.jsonl").open("a") as file:
                file.write("{}\n")
            with self.assertRaisesRegex(DataError, "changed"):
                verify_prepared(output)

    def test_reserved_behavioral_family_rejected_even_with_fresh_approval(self):
        for group in ("nicotine-announcer-queued-send-authority-v1",
                      "nicotine-announcer-queued-send-authority-v1/settings",
                      "nicotine-autospam-rate-enforcement-transition-v1",
                      "nicotine-autospam-rate-enforcement-transition-v1/manual-unignore",
                      "nicotine-arr-worker-admission-cooldown-v1",
                      "nicotine-arr-worker-admission-cooldown-v1/remote-cooldown",
                      "nicotine-wolfram-queryresult-error-envelope-v1",
                      "nicotine-wolfram-queryresult-error-envelope-v1/pod-errors",
                      "nicotine-example-local-session-status-v1",
                      "nicotine-example-local-session-status-v1/reconnect",
                      "nicotine-beets-pending-folder-cancel-v1",
                      "nicotine-beets-pending-folder-cancel-v1/stale-timer",
                      "nicotine-api-search-response-pagination-v1",
                      "nicotine-api-search-response-pagination-v1/validation",
                      "nicotine-booksearch-local-limit-option-v1",
                      "nicotine-booksearch-local-limit-option-v1/validation",
                      "nicotine-localai-request-redirect-refusal-v1",
                      "nicotine-localai-request-redirect-refusal-v1/relative-location",
                      "nicotine-localai-generation-lifecycle-v1",
                      "nicotine-localai-generation-lifecycle-v1/queued-delivery",
                      "nicotine-api-dispatch-queued-expiry-v1",
                      "nicotine-api-dispatch-queued-expiry-v1/timeout-race",
                      "nicotine-booksearch-provider-response-shape-v1",
                      "nicotine-booksearch-provider-response-shape-v1/malformed-row",
                      "nicotine-example-local-echo-command-v1",
                      "nicotine-example-local-echo-command-v1/blank-private-message",
                      "nicotine-booksearch-remote-trigger-boundary-v1",
                      "nicotine-booksearch-remote-trigger-boundary-v1/unicode-trigger",
                      "nicotine-localai-visible-response-text-v1",
                      "nicotine-localai-visible-response-text-v1/malformed-and-empty-content",
                      "nicotine-localai-http-error-detail-redaction-v1",
                      "nicotine-localai-http-error-detail-redaction-v1/nested-error-and-key-redaction",
                      "nicotine-localai-base-url-composition-v1",
                      "nicotine-localai-base-url-composition-v1/proxy-path-and-api-prefix"):
            row = self.record(); row["task_group"] = group
            with self.subTest(group=group), self.assertRaisesRegex(DataError, "Reserved behavioral"):
                validate(self.seal(row), allow_synthetic=True)

    def test_prepared_reserved_family_rejected_in_both_splits(self):
        for group in ("nicotine-announcer-queued-send-authority-v1",
                      "nicotine-autospam-rate-enforcement-transition-v1",
                      "nicotine-autospam-rate-enforcement-transition-v1/manual-unignore",
                      "nicotine-arr-worker-admission-cooldown-v1",
                      "nicotine-arr-worker-admission-cooldown-v1/remote-cooldown",
                      "nicotine-wolfram-queryresult-error-envelope-v1",
                      "nicotine-wolfram-queryresult-error-envelope-v1/pod-errors",
                      "nicotine-example-local-session-status-v1",
                      "nicotine-example-local-session-status-v1/reconnect",
                      "nicotine-beets-pending-folder-cancel-v1",
                      "nicotine-beets-pending-folder-cancel-v1/stale-timer",
                      "nicotine-api-search-response-pagination-v1",
                      "nicotine-api-search-response-pagination-v1/validation",
                      "nicotine-booksearch-local-limit-option-v1",
                      "nicotine-booksearch-local-limit-option-v1/validation",
                      "nicotine-localai-request-redirect-refusal-v1",
                      "nicotine-localai-request-redirect-refusal-v1/relative-location",
                      "nicotine-localai-generation-lifecycle-v1",
                      "nicotine-localai-generation-lifecycle-v1/queued-delivery",
                      "nicotine-api-dispatch-queued-expiry-v1",
                      "nicotine-api-dispatch-queued-expiry-v1/timeout-race",
                      "nicotine-booksearch-provider-response-shape-v1",
                      "nicotine-booksearch-provider-response-shape-v1/malformed-row",
                      "nicotine-example-local-echo-command-v1",
                      "nicotine-example-local-echo-command-v1/blank-private-message",
                      "nicotine-booksearch-remote-trigger-boundary-v1",
                      "nicotine-booksearch-remote-trigger-boundary-v1/unicode-trigger",
                      "nicotine-localai-visible-response-text-v1",
                      "nicotine-localai-visible-response-text-v1/malformed-and-empty-content",
                      "nicotine-localai-http-error-detail-redaction-v1",
                      "nicotine-localai-http-error-detail-redaction-v1/nested-error-and-key-redaction",
                      "nicotine-localai-base-url-composition-v1",
                      "nicotine-localai-base-url-composition-v1/proxy-path-and-api-prefix"):
            for split in ("train_groups", "eval_groups"):
                with self.subTest(group=group, split=split), tempfile.TemporaryDirectory() as directory:
                    output = Path(directory)/"prepared"
                    manifest = prepare(EXAMPLES, output, ["example-heldout"], allow_synthetic=True)
                    manifest[split] = [group]
                    (output/"manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(DataError, "Reserved behavioral"):
                        verify_prepared(output)

    def test_output_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(DataError, "overwrite"):
                prepare(EXAMPLES, directory, ["example-heldout"], allow_synthetic=True)

    def test_unknown_holdout_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"new"
            with self.assertRaises(DataError):
                prepare(EXAMPLES, output, ["missing"], allow_synthetic=True)
            self.assertFalse(output.exists())

    def test_turn_expansion_preserves_tool_history(self):
        row = self.record()
        turns = assistant_turns([row])
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["prompt"], row["messages"][:1])
        self.assertEqual(turns[1]["prompt"][-1]["role"], "tool")
        self.assertEqual(len(turns[1]["completion"]), 1)
        self.assertEqual(turns[1]["completion"][0]["role"], "assistant")

    def test_training_configs_are_pinned(self):
        for path in (ROOT/"configs").glob("*.json"):
            self.assertEqual(len(config(path)["revision"]), 40)

    def test_quantized_training_not_silently_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            row = json.loads((ROOT/"configs/qwen35-4b-lora.json").read_text())
            row["quantization"] = "4bit"
            file = Path(directory)/"config.json"; file.write_text(json.dumps(row))
            with self.assertRaisesRegex(DataError, "QLoRA"):
                config(file)

    def test_template_override_is_content_pinned(self):
        with tempfile.TemporaryDirectory() as directory:
            row = json.loads((ROOT/"configs/mimo-9b-lora.json").read_text())
            row["chat_template_sha256"] = "0"*64
            file = Path(directory)/"config.json"; file.write_text(json.dumps(row))
            with self.assertRaisesRegex(DataError, "template changed"):
                config(file)


if __name__ == "__main__":
    unittest.main()
