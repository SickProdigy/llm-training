import builtins
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from hermes_training.data import DataError, prepare
from hermes_training.training import config, dependency_lock, run

ROOT = Path(__file__).resolve().parents[1]


class DependencyLockTests(unittest.TestCase):
    def make_lock(self, root, relative="uv.lock"):
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        (file.parent / "pyproject.toml").write_text('[project]\nname="fixture"\nversion="0.0.0"\n')
        file.write_text('version = 1\n[[package]]\nname="torch"\nversion="2.14.0+cu126"\n')
        return {"dependency_lock_file": relative,
                "dependency_lock_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}

    def test_default_identity_and_explicit_config_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_lock(root)
            selected = self.make_lock(root, "experiment/uv.lock")
            file = root / "config.json"
            c = json.loads((ROOT / "configs/qwen35-4b-lora.json").read_text())
            c.update(selected)
            file.write_text(json.dumps(c))
            with patch("hermes_training.training.REPOSITORY_ROOT", root):
                self.assertEqual(dependency_lock({})["file"], "uv.lock")
                self.assertEqual(config(file)["dependency_lock_file"], "experiment/uv.lock")
                self.assertEqual(dependency_lock(selected)["sha256"], selected["dependency_lock_sha256"])

    def test_pin_required_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = self.make_lock(root, "experiment/uv.lock")
            with patch("hermes_training.training.REPOSITORY_ROOT", root):
                for incomplete in [{"dependency_lock_file": "experiment/uv.lock"},
                                   {"dependency_lock_sha256": selected["dependency_lock_sha256"]}]:
                    with self.subTest(incomplete=incomplete), self.assertRaises(DataError):
                        dependency_lock(incomplete)
                (root / "experiment/uv.lock").write_text('version=1\n')
                with self.assertRaisesRegex(DataError, "changed after selection"):
                    dependency_lock(selected)

    def test_external_paths_and_symlink_redirects_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = self.make_lock(root, "actual/uv.lock")
            (root / "redirect").symlink_to(root / "actual", target_is_directory=True)
            with patch("hermes_training.training.REPOSITORY_ROOT", root):
                for relative in ["../actual/uv.lock", str(root / "actual/uv.lock"),
                                 "redirect/uv.lock", "actual/../actual/uv.lock", "actual\\uv.lock"]:
                    with self.subTest(path=relative), self.assertRaises(DataError):
                        dependency_lock(dict(selected, dependency_lock_file=relative))

    def test_actual_package_build_must_match_selected_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = self.make_lock(root)
            with patch("hermes_training.training.REPOSITORY_ROOT", root):
                dependency_lock(selected, {"torch": "2.14.0+cu126"})
                for version in ["2.14.0+cpu", "2.14.0+cu132", "2.15.0+cu126"]:
                    with self.subTest(version=version), self.assertRaisesRegex(DataError, "Installed training package"):
                        dependency_lock(selected, {"torch": version})
                with self.assertRaisesRegex(DataError, "Installed training package"):
                    dependency_lock(selected, {"missing": "1.0"})


    def test_wrong_packages_stop_before_optional_library_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "prepared"
            prepare(ROOT / "examples/illustrative.jsonl", data, ["example-heldout"], allow_synthetic=True)
            row = json.loads((ROOT / "configs/qwen35-4b-lora.json").read_text())
            lock = ROOT / "experiments/p100-cu126/uv.lock"
            row.update(dependency_lock_file="experiments/p100-cu126/uv.lock",
                       dependency_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())
            source = root / "config.json"
            source.write_text(json.dumps(row))
            original_import = builtins.__import__
            attempted = []
            def guarded_import(name, *args, **kwargs):
                if name.split(".")[0] in {"torch", "datasets", "peft", "transformers", "trl"}:
                    attempted.append(name)
                    raise AssertionError("Optional training library imported before rejection")
                return original_import(name, *args, **kwargs)
            with patch("hermes_training.training.importlib.metadata.version", return_value="0.0"), \
                 patch("hermes_training.training.shutil.disk_usage", return_value=SimpleNamespace(free=200*1024**3)), \
                 patch("builtins.__import__", side_effect=guarded_import):
                with self.assertRaisesRegex(DataError, "Installed training package"):
                    run(source, data, root / "run", allow_synthetic=True)
            self.assertEqual(attempted, [])
            self.assertFalse((root / "run").exists())


if __name__ == "__main__":
    unittest.main()
