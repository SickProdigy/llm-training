import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from hermes_training.bundles import bundle, verify_bundle
from hermes_training.data import DataError, canonical, prepare

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/illustrative.jsonl"


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = self.root / "prepared"
        prepare(EXAMPLES, self.prepared, ["example-heldout"], allow_synthetic=True)
        self.output = self.root / "handoff"
        bundle(EXAMPLES, self.prepared, self.output, allow_synthetic=True)

    def reseal(self):
        manifest = json.loads((self.output / "prepared/manifest.json").read_text())
        manifest["source_sha256"] = hashlib.sha256((self.output / "source.jsonl").read_bytes()).hexdigest()
        for name in manifest["files"]:
            manifest["files"][name] = hashlib.sha256((self.output / "prepared" / name).read_bytes()).hexdigest()
        (self.output / "prepared/manifest.json").write_text(json.dumps(manifest))
        receipt = json.loads((self.output / "bundle.json").read_text())
        for name in receipt["files"]:
            receipt["files"][name] = hashlib.sha256((self.output / name).read_bytes()).hexdigest()
        (self.output / "bundle.json").write_text(json.dumps(receipt))

    def test_relocated_bundle_revalidates_source_and_split(self):
        destination = self.root / "other-pc" / "data"
        shutil.copytree(self.output, destination)
        result = verify_bundle(destination, allow_synthetic=True)
        self.assertTrue(result["source_and_split_revalidated"])
        self.assertEqual(result["files_verified"], 4)
        self.assertFalse(result["training_hardware_qualified"])
        self.assertEqual(len(list(destination.rglob("*"))), 6)

    def test_synthetic_transfer_does_not_remove_opt_in(self):
        with self.assertRaises(DataError):
            verify_bundle(self.output)

    def test_modified_answer_with_recomputed_file_hashes_loses_review(self):
        path = self.output / "source.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["messages"][-1]["content"] = "An unreviewed invented success."
        path.write_text("".join(canonical(row) + "\n" for row in rows))
        self.reseal()
        with self.assertRaisesRegex(DataError, "Approval"):
            verify_bundle(self.output, allow_synthetic=True)

    def test_changed_ids_are_rejected_even_with_matching_checksums(self):
        path = self.output / "prepared/manifest.json"
        manifest = json.loads(path.read_text()); manifest["train_ids"] = ["invented-id"]
        path.write_text(json.dumps(manifest)); self.reseal()
        with self.assertRaisesRegex(DataError, "split differs"):
            verify_bundle(self.output, allow_synthetic=True)

    def test_swapping_split_files_does_not_pass_rehashed_manifest(self):
        train, evaluation = [self.output / "prepared" / name for name in ("train.jsonl", "eval.jsonl")]
        old_train = train.read_bytes(); train.write_bytes(evaluation.read_bytes()); evaluation.write_bytes(old_train)
        self.reseal()
        with self.assertRaisesRegex(DataError, "split differs"):
            verify_bundle(self.output, allow_synthetic=True)

    def test_unlisted_private_file_rejected(self):
        (self.output / ".env").write_text("must not be in a training handoff")
        with self.assertRaisesRegex(DataError, "exactly"):
            verify_bundle(self.output, allow_synthetic=True)

    def test_symlink_rejected(self):
        (self.output / "source.jsonl").unlink()
        (self.output / "source.jsonl").symlink_to(EXAMPLES)
        with self.assertRaisesRegex(DataError, "exactly"):
            verify_bundle(self.output, allow_synthetic=True)

    def test_malformed_manifests_stop_as_data_errors(self):
        receipt_path = self.output / "bundle.json"
        original = receipt_path.read_bytes()
        for bad in ([], {"format": 1, "files": None}):
            receipt_path.write_text(json.dumps(bad))
            with self.subTest(bad=bad), self.assertRaises(DataError):
                verify_bundle(self.output, allow_synthetic=True)
        receipt_path.write_bytes(original)
        manifest_path = self.output / "prepared/manifest.json"
        manifest = json.loads(manifest_path.read_text()); manifest["train_groups"] = None
        manifest_path.write_text(json.dumps(manifest))
        receipt = json.loads(receipt_path.read_text())
        receipt["files"]["prepared/manifest.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaises(DataError):
            verify_bundle(self.output, allow_synthetic=True)

    def test_no_overwrite_and_mismatched_source_produces_no_bundle(self):
        original = (self.output / "bundle.json").read_bytes()
        with self.assertRaisesRegex(DataError, "overwrite"):
            bundle(EXAMPLES, self.prepared, self.output, allow_synthetic=True)
        self.assertEqual((self.output / "bundle.json").read_bytes(), original)
        changed = self.root / "source-with-new-bytes.jsonl"
        changed.write_bytes(EXAMPLES.read_bytes() + b"\n")
        target = self.root / "uncreated"
        with self.assertRaisesRegex(DataError, "source does not match"):
            bundle(changed, self.prepared, target, allow_synthetic=True)
        self.assertFalse(target.exists())
