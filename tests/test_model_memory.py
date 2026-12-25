import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from model_memory import check_checkpoint_memory, is_paging_error


class ModelMemoryTests(unittest.TestCase):
    def test_insufficient_commit_fails_before_loading_with_recovery_steps(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / 'model.safetensors').write_bytes(b'x' * 200)
            with patch('model_memory.available_commit_bytes', return_value=100):
                with self.assertRaisesRegex(RuntimeError, 'system-managed paging file'):
                    check_checkpoint_memory(folder, 'configured-model')

    def test_sufficient_or_unavailable_memory_check_allows_loading(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / 'model.safetensors').write_bytes(b'x' * 200)
            for available in (None, 1000):
                with patch('model_memory.available_commit_bytes', return_value=available):
                    check_checkpoint_memory(folder, 'configured-model')

    def test_only_windows_paging_errors_get_memory_diagnostic(self):
        self.assertTrue(is_paging_error(OSError('os error 1455')))
        self.assertFalse(is_paging_error(OSError('file not found')))
