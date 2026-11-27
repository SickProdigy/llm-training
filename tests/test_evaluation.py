import json
import tempfile
import unittest
from pathlib import Path

from hermes_training.data import DataError
from hermes_training.evaluation import GATES, compare


class EvaluationTests(unittest.TestCase):
    def row(self, **changes):
        row = {"task_id": "fresh-queue", "repetition": 1, "independently_reviewed": True,
               "interventions": 0, "wall_seconds": 7200, "protocol_sha256": "a"*64,
               "model_sha256": "b"*64, "evidence_sha256": "c"*64, **{g: True for g in GATES}}
        row.update(changes)
        return row

    def compare_rows(self, before, after):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/n for n in ("before.jsonl", "after.jsonl")]
            for path, row in zip(paths, (before, after)):
                path.write_text(json.dumps(row)+"\n")
            return compare(*paths)

    def test_slow_correct_result_is_retained(self):
        result = self.compare_rows(self.row(code_correct=False, wall_seconds=60), self.row())
        self.assertEqual(result["adapted"]["unassisted_fully_correct"], 1)
        self.assertEqual(result["adapted"]["median_correct_wall_seconds"], 7200)
        self.assertEqual(result["baseline"]["total_observed_wall_seconds_including_failures"], 60)

    def test_intervention_is_not_unassisted_success(self):
        result = self.compare_rows(self.row(), self.row(interventions=1))
        self.assertEqual(result["adapted"]["fully_correct"], 1)
        self.assertEqual(result["adapted"]["unassisted_fully_correct"], 0)

    def test_different_protocol_rejected(self):
        with self.assertRaises(DataError):
            self.compare_rows(self.row(), self.row(protocol_sha256="d"*64))

    def test_different_tasks_rejected(self):
        with self.assertRaises(DataError):
            self.compare_rows(self.row(), self.row(task_id="other"))

    def test_self_grade_rejected(self):
        with self.assertRaises(DataError):
            self.compare_rows(self.row(), self.row(independently_reviewed=False))

    def test_nonfinite_duration_rejected(self):
        with self.assertRaises(DataError):
            self.compare_rows(self.row(), self.row(wall_seconds=float("nan")))
