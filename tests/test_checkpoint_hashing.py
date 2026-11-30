import hashlib
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from hermes_training.training import file_sha256


class CheckpointHashingTests(unittest.TestCase):
    def test_large_shard_hash_has_bounded_memory_and_detects_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shard.safetensors'
            block = bytes(range(256)) * 4096
            expected = hashlib.sha256()
            with path.open('wb') as target:
                for _ in range(32):
                    target.write(block)
                    expected.update(block)
            tracemalloc.start()
            try:
                actual = file_sha256(path)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(actual, expected.hexdigest())
            self.assertLess(peak, 2 * 1024**2)
            with path.open('r+b') as target:
                target.seek(16 * 1024**2)
                target.write(b'changed')
            self.assertNotEqual(file_sha256(path), actual)
