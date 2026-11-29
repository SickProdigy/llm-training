import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_training.data import DataError, prepare
from hermes_training.qualification import qualification_plan

ROOT = Path(__file__).resolve().parents[1]


class QualificationTests(unittest.TestCase):
    def fixture(self, root):
        data = root / "prepared"
        prepare(ROOT / "examples/illustrative.jsonl", data, ["example-heldout"], allow_synthetic=True)
        return data

    def test_only_duration_and_checkpoint_cadence_change_and_resume_is_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = self.fixture(root)
            source = ROOT / "configs/qwen35-4b-lora.json"
            original = source.read_bytes()
            with patch("hermes_training.qualification.shutil.disk_usage", return_value=SimpleNamespace(free=200*1024**3)):
                result = qualification_plan(source, data, root / "qualification")
            self.assertEqual(source.read_bytes(), original)
            bounded = dict(json.loads(original), max_steps=2, save_steps=1)
            self.assertEqual(result["bounded_config"], bounded)
            initial = result["commands"]["initial_two_steps"]
            self.assertIn("--allow-synthetic", initial)
            self.assertEqual(result["commands"]["resume_from_step_one"][:-2], initial)
            self.assertTrue(result["commands"]["resume_from_step_one"][-1].endswith("run/checkpoint-1"))
            self.assertFalse(result["training_hardware_qualified"])
            self.assertFalse(result["starts_training"])
            self.assertFalse(result["downloads_weights"])
            self.assertEqual(json.loads((root / "qualification/bounded-config.json").read_text()), bounded)

    def test_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = self.fixture(root); out = root / "existing"; out.mkdir()
            (out / "keep").write_text("owner content")
            with self.assertRaisesRegex(DataError, "output exists"):
                qualification_plan(ROOT / "configs/qwen35-4b-lora.json", data, out)
            self.assertEqual((out / "keep").read_text(), "owner content")

    def test_low_storage_stops_before_creating_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = self.fixture(root); out = root / "not-created"
            with patch("hermes_training.qualification.shutil.disk_usage", return_value=SimpleNamespace(free=100*1024**3-1)):
                with self.assertRaisesRegex(DataError, "100 GiB"):
                    qualification_plan(ROOT / "configs/qwen35-4b-lora.json", data, out)
            self.assertFalse(out.exists())

    def test_changed_prepared_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = self.fixture(root)
            (data / "train.jsonl").write_text("{}\n")
            with self.assertRaises(DataError):
                qualification_plan(ROOT / "configs/qwen35-4b-lora.json", data, root / "not-created")
            self.assertFalse((root / "not-created").exists())


class AlternateQualificationTests(unittest.TestCase):
    def test_all_commands_use_selected_project_without_root_train_extra(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            data=QualificationTests().fixture(root)
            source=root/"alternate.json"
            original=json.loads((ROOT/"configs/qwen35-4b-lora.json").read_text())
            lock=ROOT/"experiments/p100-cu126/uv.lock"
            original.update(dtype="fp16", dependency_lock_file="experiments/p100-cu126/uv.lock",
                            dependency_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())
            source.write_text(json.dumps(original))
            with patch("hermes_training.qualification.shutil.disk_usage", return_value=SimpleNamespace(free=200*1024**3)):
                result=qualification_plan(source,data,root/"out")
            self.assertEqual(result["dependency_lock_file"],original["dependency_lock_file"])
            self.assertEqual(result["dependency_lock_sha256"],original["dependency_lock_sha256"])
            self.assertEqual(result["changed_config_fields"],["max_steps","save_steps"])
            for command in result["commands"].values():
                self.assertEqual(command[:5],["uv","run","--project",str(ROOT/"experiments/p100-cu126"),"--frozen"])
                self.assertNotIn("--extra",command)
            self.assertFalse(result["starts_training"])
