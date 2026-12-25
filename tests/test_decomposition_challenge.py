"""Checks for the bundled, reproducible query-decomposition fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfReader

from metadata_extraction import inspect_pdfs
from retrieval_metrics import validate_corpus


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'data' / 'decomposition_challenge'
LABELS = ROOT / 'decomposition_challenge_benchmark.json'


class ChallengeFixtureTests(unittest.TestCase):
    def test_pages_metadata_and_gold_labels_match_files(self):
        paths = sorted(CORPUS.glob('*.pdf'))
        self.assertEqual(len(paths), 4)
        nodes = []
        for path in paths:
            pages = PdfReader(path).pages
            self.assertEqual(len(pages), 8)
            for number, page in enumerate(pages, 1):
                self.assertTrue(page.extract_text().strip())
                nodes.append(SimpleNamespace(metadata={
                    'file_name': path.name, 'page_label': str(number)}))
        reviewed, _, warnings = inspect_pdfs(paths, {}, None)
        self.assertFalse(warnings)
        self.assertTrue(all(record['year'] == 2024 and record['court']
                            for record in reviewed.values()))
        benchmark = json.loads(LABELS.read_text(encoding='utf-8'))
        validate_corpus(CORPUS, nodes, benchmark)
        self.assertEqual(len(benchmark['cases']), 7)

    def test_blank_file_selects_challenge_benchmark(self):
        import app
        nodes = [SimpleNamespace(node_id=f'{path.name}:{number}', metadata={
            'file_name': path.name, 'page_label': str(number)})
                 for path in sorted(CORPUS.glob('*.pdf')) for number in range(1, 9)]
        engine = Mock()
        engine.retrieve.return_value = []
        with TemporaryDirectory() as directory, \
             patch.multiple(app, query_engine=engine, corpus_base_nodes=nodes,
                            corpus_all_nodes=[], metadata_catalog={}, UPLOAD_DIR=CORPUS,
                            RUNTIME_DIR=Path(directory), embed_model=Mock()), \
             patch.object(app, 'build_query_engine', return_value=engine), \
             patch.object(app, 'decompose_query', return_value=app.QueryPlan()):
            report, output = app.benchmark_decomposition(k=6)
            self.assertIn('Before vs after query decomposition', report)
            self.assertIsNotNone(output)
            saved = json.loads(Path(output).read_text(encoding='utf-8'))
            self.assertEqual(len(saved['rows']), 7)
            self.assertEqual(saved['cases'][0]['relevant'][0],
                             ['aster_benefits_2024.pdf', '2'])


if __name__ == '__main__':
    unittest.main()
