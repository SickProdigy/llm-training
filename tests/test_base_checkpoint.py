"""Software controls only; fake optional loaders do not qualify a real model."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hermes_training.data import DataError, digest
from hermes_training.training import base_checkpoint, file_sha256, merge


class BaseCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "original"
        self.source.mkdir()
        (self.source / "config.json").write_text('{}')
        self.run = self.root / "run"
        adapter = self.run / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": str(self.source)}))
        contract = {"config": {"model_id": str(self.source), "revision": "a" * 40,
                    "loader": "image_text", "dtype": "fp16", "minimum_free_GiB": 140,
                    "local_source_sha256": digest({"config.json": file_sha256(self.source / "config.json")})},
                    "dependency_lock_sha256": "test-lock"}
        (self.run / "run-contract.json").write_text(json.dumps(contract))

    def test_base_and_merge_share_loader_dtype_metadata_and_serialization(self):
        calls = []
        class Model:
            def save_pretrained(inner, output, **kwargs):
                calls.append(("save", kwargs))
                (output / "model.safetensors").write_bytes(b"software fixture only")
        class Loader:
            @staticmethod
            def from_pretrained(source, **kwargs):
                calls.append(("load", source, kwargs))
                return Model()
        class Tokenizer:
            @staticmethod
            def from_pretrained(source, **kwargs):
                calls.append(("tokenizer", source, kwargs))
                return Tokenizer()
            def save_pretrained(inner, output):
                (output / "chat_template.jinja").write_text("selected template")
        class Peft:
            @staticmethod
            def from_pretrained(model, source):
                calls.append(("adapter", str(source)))
                return types.SimpleNamespace(merge_and_unload=lambda **kwargs: (calls.append(("merge", kwargs)) or model))
        modules = {"torch": types.SimpleNamespace(float16="fp16", bfloat16="bf16", float32="fp32"),
                   "transformers": types.SimpleNamespace(AutoModelForCausalLM=Loader,
                       AutoModelForImageTextToText=Loader, AutoTokenizer=Tokenizer),
                   "peft": types.SimpleNamespace(PeftModel=Peft)}
        with patch.dict(sys.modules, modules), patch("hermes_training.training.importlib.metadata.version", return_value="software-only"), patch("hermes_training.training.shutil.disk_usage", return_value=types.SimpleNamespace(free=200 * 1024**3)):
            control = base_checkpoint(self.run, self.root / "base", minimum_free_gib=110)
            self.assertFalse(any(x[0] == "adapter" for x in calls))
            base_calls = calls[:]
            calls.clear()
            trained = merge(self.run, self.root / "merged")
        self.assertEqual([x for x in base_calls if x[0] != "save"],
                         [x for x in calls if x[0] not in ("save", "adapter", "merge")])
        self.assertEqual(next(x for x in base_calls if x[0] == "load")[2],
                         {"revision": "a" * 40, "dtype": "fp16", "trust_remote_code": False})
        self.assertEqual(next(x for x in base_calls if x[0] == "save")[1], {"safe_serialization": True})
        self.assertEqual(next(x for x in calls if x[0] == "merge")[1], {"safe_merge": True})
        self.assertFalse(control["adapter_weights_loaded"])
        self.assertTrue(trained["adapter_weights_loaded"])
        self.assertEqual(control["export_minimum_free_GiB"], 110)
        self.assertEqual(control["training_minimum_free_GiB"], 140)
        self.assertEqual(trained["export_minimum_free_GiB"], 140)
        self.assertTrue((self.root / "base/base-control-receipt.json").exists())
        self.assertTrue((self.root / "merged/merge-receipt.json").exists())
        self.assertEqual(json.loads((self.run / "run-contract.json").read_text())["config"]["minimum_free_GiB"], 140)

    def test_changed_original_stops_before_optional_model_loading(self):
        (self.source / "config.json").write_text('{"changed": true}')
        with patch("hermes_training.training.shutil.disk_usage", return_value=types.SimpleNamespace(free=200 * 1024**3)):
            with self.assertRaisesRegex(DataError, "Original local checkpoint changed"):
                base_checkpoint(self.run, self.root / "base")
        self.assertFalse((self.root / "base").exists())

    def test_refuses_overwrite_and_invalid_storage_override(self):
        output = self.root / "existing"
        output.mkdir()
        with self.assertRaisesRegex(DataError, "overwrite"):
            base_checkpoint(self.run, output)
        for floor in (99, True, float("nan"), float("inf")):
            with self.subTest(floor=floor), self.assertRaisesRegex(DataError, "at least 100"):
                base_checkpoint(self.run, self.root / "base", minimum_free_gib=floor)

    def test_mismatched_adapter_identity_blocks_base_and_merge(self):
        (self.run / "adapter/adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": "another-checkpoint"}))
        for function in (base_checkpoint, merge):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(DataError, "base identity"):
                function(self.run, self.root / "base")
        self.assertFalse((self.root / "base").exists())
