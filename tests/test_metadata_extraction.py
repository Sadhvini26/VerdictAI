import json
import tempfile
import unittest
from pathlib import Path
from metadata_extraction import (inspect_pdfs, approve_review, extract_metadata, clean_metadata)
from metadata_filter import load_metadata_catalog
from apply_metadata_review_patch import patch

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / 'data' / 'metadata_samples'

class MetadataReviewTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_metadata_catalog()
        self.paths = sorted(SAMPLES.glob('*.pdf'))
        self.assertEqual(len(self.paths), 5)

    def test_all_pdf_headers(self):
        def unexpected(prompt):
            self.fail('No model call should be needed for labelled PDFs')
        reviewed, state, warnings = inspect_pdfs(self.paths, self.catalog, unexpected)
        self.assertEqual(reviewed, self.catalog)
        self.assertEqual(warnings, [])

    def test_wrong_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / 'privacy_2017.pdf'
            wrong.write_bytes((SAMPLES / 'property_2020.pdf').read_bytes())
            reviewed, state, warnings = inspect_pdfs([wrong], self.catalog)
            self.assertEqual(reviewed[wrong.name]['case'], 'DEMO-IND-003')
            self.assertTrue(any('mismatch for case' in w for w in warnings))
            self.assertTrue(any('mismatch for year' in w for w in warnings))

    def test_approve_review(self):
        reviewed, state, warnings = inspect_pdfs(self.paths, self.catalog)
        reviewed[self.paths[0].name]['topic'] = ['Reviewed topic']
        files, approved = approve_review(self.paths, json.dumps(reviewed), state, True)
        self.assertEqual(approved, reviewed)
        self.assertEqual(len(files), 5)

    def test_requires_confirmation(self):
        reviewed, state, _ = inspect_pdfs(self.paths, self.catalog)
        with self.assertRaises(ValueError):
            approve_review(self.paths, json.dumps(reviewed), state, False)

    def test_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'privacy_2017.pdf'
            path.write_bytes((SAMPLES / path.name).read_bytes())
            reviewed, state, _ = inspect_pdfs([path], self.catalog)
            path.write_bytes((SAMPLES / 'property_2020.pdf').read_bytes())
            with self.assertRaisesRegex(ValueError, 'changed after review'):
                approve_review([path], json.dumps(reviewed), state, True)

    def test_missing_file_metadata(self):
        reviewed, state, _ = inspect_pdfs(self.paths, self.catalog)
        reviewed.pop(self.paths[0].name)
        with self.assertRaises(ValueError):
            approve_review(self.paths, json.dumps(reviewed), state, True)

    def test_groq_fallback_mock(self):
        result = extract_metadata('A dispute about employment.', lambda prompt: json.dumps({'court': None,'year':None,'case':None,'jurisdiction':None,'topic':['Employment Law']}))
        self.assertEqual(result['topic'], ['Employment Law'])
        self.assertIsNone(result['year'])

    def test_local_label_overrides_model(self):
        result = extract_metadata('Year: 2020\nAn employment dispute.', lambda prompt: '{"year":2022,"topic":["Employment Law"]}')
        self.assertEqual(result['year'], 2020)

    def test_invalid_year(self):
        with self.assertRaises(ValueError):
            clean_metadata({'year':'unknown'})

    def test_duplicate_names(self):
        with self.assertRaises(ValueError):
            inspect_pdfs([self.paths[0], self.paths[0]], self.catalog)

    def test_patch_fixture(self):
        source = '''import logging
from evaluation import evaluate_response
def process_pdf(files: list[Any] | None) -> str:
    global query_engine, corpus_base_nodes, corpus_all_nodes, metadata_catalog
    try:
        paths = _safe_pdf_paths(files)
        documents = attach_metadata(documents, metadata_catalog)
        base_nodes = SentenceSplitter().get_nodes_from_documents(documents)
    except Exception:
        pass
with gr.Blocks():
    upload_button = gr.Button("Upload and index")
    upload_button.click(process_pdf, inputs=pdf_input, outputs=upload_output)
'''
        result = patch(source)
        self.assertIn('files_by_name, approved = approve_review', result)
        self.assertIn('metadata_catalog = approved', result)
        self.assertIn('inputs=[pdf_input, metadata_review, review_state, confirmed]', result)
        compile(result, '<patched fixture>', 'exec')

if __name__ == '__main__':
    unittest.main()
