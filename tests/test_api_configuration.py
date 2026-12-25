import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from api_configuration import load_project_environment


class ApiConfigurationTests(unittest.TestCase):
    def test_project_key_overrides_stale_inherited_key_without_revealing_it(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ,
                {'GROQ_API_KEY': 'test-only-old-1111', 'GROQ_MODEL': 'inherited-model'}, clear=True):
            path = Path(directory) / '.env'
            path.write_text('GROQ_API_KEY=test-only-project-2222\nGROQ_MODEL=file-model\n')
            metadata = load_project_environment(path)
            self.assertEqual(os.environ['GROQ_API_KEY'], 'test-only-project-2222')
            self.assertEqual(os.environ['GROQ_MODEL'], 'inherited-model')
            self.assertEqual(metadata, {'source': 'project .env', 'configured': True, 'last4': '2222'})
            self.assertNotIn('test-only-project', json.dumps(metadata))

    def test_missing_project_key_preserves_process_configuration(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ,
                {'GROQ_API_KEY': 'test-only-process-3333'}, clear=True):
            metadata = load_project_environment(Path(directory) / '.env')
            self.assertEqual(metadata['source'], 'process environment')
            self.assertEqual(metadata['last4'], '3333')

    def test_blank_project_key_does_not_silently_use_another_key(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ,
                {'GROQ_API_KEY': 'test-only-old-1111'}, clear=True):
            path = Path(directory) / '.env'
            path.write_text('GROQ_API_KEY=\n')
            metadata = load_project_environment(path)
            self.assertNotIn('GROQ_API_KEY', os.environ)
            self.assertFalse(metadata['configured'])


if __name__ == '__main__':
    unittest.main()
