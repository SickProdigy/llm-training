import json
import tempfile
import unittest
from pathlib import Path

from hermes_training.curation import stage
from hermes_training.data import DataError, load_records


class CurationTests(unittest.TestCase):
    def fixture(self, root):
        record = json.loads((Path(__file__).resolve().parents[1] / "examples/illustrative.jsonl").read_text().splitlines()[0])
        request = {"messages": record["messages"][:-1], "tools": record["tools"]}
        call = request["messages"][1]["tool_calls"][0]
        call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
        request["messages"][1]["reasoning_content"] = "Private chain of thought"
        (root / "request.json").write_text(json.dumps(request))
        (root / "final.txt").write_text(record["messages"][-1]["content"])
        return request

    def run_stage(self, root):
        return stage(root / "request.json", root / "final.txt", root / "candidate.jsonl",
                     record_id="candidate-1", task_group="family-1", permission="Owner-approved private trace")

    def test_import_is_pending_and_excludes_reasoning(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.fixture(root)
            result = self.run_stage(root)
            saved = (root / "candidate.jsonl").read_text()
            self.assertNotIn("Private chain of thought", saved)
            row = json.loads(saved)
            self.assertEqual(row["review"]["status"], "pending")
            self.assertIsInstance(row["messages"][1]["tool_calls"][0]["function"]["arguments"], dict)
            self.assertEqual(result["approved_records"], 0)
            self.assertEqual(result["removed_reasoning_fields"], 1)
            with self.assertRaisesRegex(DataError, "approval"):
                load_records(root / "candidate.jsonl")
            with self.assertRaises(FileExistsError):
                self.run_stage(root)

    def test_incomplete_history_does_not_create_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); request = self.fixture(root)
            del request["messages"][2]
            (root / "request.json").write_text(json.dumps(request))
            with self.assertRaises(DataError): self.run_stage(root)
            self.assertFalse((root / "candidate.jsonl").exists())

    def test_content_reasoning_is_rejected_not_silently_rewritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.fixture(root)
            (root / "final.txt").write_text("<think>Private</think>Done.")
            with self.assertRaisesRegex(DataError, "reasoning"):
                self.run_stage(root)
            self.assertFalse((root / "candidate.jsonl").exists())

    def test_secret_does_not_create_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.fixture(root)
            (root / "final.txt").write_text("Bearer " + "X" * 24)
            with self.assertRaisesRegex(DataError, "credential"):
                self.run_stage(root)
            self.assertFalse((root / "candidate.jsonl").exists())
