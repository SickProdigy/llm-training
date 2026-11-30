import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_training.data import DataError
from hermes_training import loss_backend
from hermes_training.training import config


class LossBackendTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'kernel.py'
        self.path.write_text('qualified fixture source\n')
        self.source_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.module = SimpleNamespace(__file__=str(self.path), _TRITON_AVAILABLE=True,
                                      _use_triton=lambda device: True)
        self.stack = patch.object(loss_backend, '_torch_selected', False)
        self.stack.start()
        self.addCleanup(self.stack.stop)

    def select(self):
        return loss_backend.configure_chunked_loss_backend('torch')

    def test_auto_has_no_optional_import_and_invalid_choice_rejected(self):
        with patch.object(loss_backend.importlib, 'import_module') as imported:
            self.assertEqual(loss_backend.configure_chunked_loss_backend()['policy'], 'auto')
            with self.assertRaises(DataError):
                loss_backend.configure_chunked_loss_backend('triton-ish')
            imported.assert_not_called()

    def test_pinned_selection_stable_for_resume_and_no_silent_auto_afterward(self):
        with patch.object(loss_backend.importlib.metadata, 'version', return_value='1.19.0'), \
             patch.object(loss_backend.importlib, 'import_module', return_value=self.module), \
             patch.object(loss_backend, 'SUPPORTED_KERNEL_SHA256', self.source_hash):
            before = self.path.read_bytes()
            first = self.select()
            self.assertFalse(self.module._TRITON_AVAILABLE)
            self.assertEqual(first, self.select())
            self.assertEqual(self.path.read_bytes(), before)
            with self.assertRaises(DataError):
                loss_backend.configure_chunked_loss_backend('auto')

    def test_wrong_version_stops_before_vendor_import(self):
        with patch.object(loss_backend.importlib.metadata, 'version', return_value='2.0.0'), \
             patch.object(loss_backend.importlib, 'import_module') as imported:
            with self.assertRaises(DataError):
                self.select()
            imported.assert_not_called()
            self.assertTrue(self.module._TRITON_AVAILABLE)

    def test_tampered_source_and_wrong_selector_leave_flag_unchanged(self):
        with patch.object(loss_backend.importlib.metadata, 'version', return_value='1.19.0'), \
             patch.object(loss_backend.importlib, 'import_module', return_value=self.module):
            with self.assertRaises(DataError):
                self.select()
            self.assertTrue(self.module._TRITON_AVAILABLE)
            with patch.object(loss_backend, 'SUPPORTED_KERNEL_SHA256', self.source_hash):
                self.module._use_triton = None
                with self.assertRaises(DataError):
                    self.select()
                self.assertTrue(self.module._TRITON_AVAILABLE)

    def test_unknown_config_policy_rejected_without_training_imports(self):
        value = {'model_id': 'example/model', 'revision': '0'*40, 'loader': 'causal',
                 'dtype': 'fp16', 'max_length': 4096, 'max_steps': 2, 'rank': 16,
                 'seed': 3407, 'minimum_free_GiB': 140, 'chunked_loss_backend': 'unknown'}
        path = Path(self.directory.name) / 'config.json'
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(DataError, 'chunked_loss_backend'):
            config(path)
