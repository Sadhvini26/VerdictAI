import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from research_comparison import compare_retrieval, render_comparison, summarize


def page(number):
    return SimpleNamespace(node=SimpleNamespace(metadata={'file_name': 'case.pdf', 'page_label': str(number)}))


class ResearchComparisonTests(unittest.TestCase):
    def test_app_exports_labelled_comparison(self):
        import app
        first = SimpleNamespace(node_id='1', metadata={'file_name':'case.pdf','page_label':'1'})
        other = SimpleNamespace(node_id='2', metadata={'file_name':'case.pdf','page_label':'2'})
        baseline = Mock()
        baseline.retrieve.return_value = [SimpleNamespace(node=other)]
        filtered = Mock()
        filtered.retrieve.return_value = [SimpleNamespace(node=first)]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            uploads = folder / 'uploads'
            uploads.mkdir()
            (uploads / 'case.pdf').write_bytes(b'example fixture')
            benchmark = folder / 'labels.json'
            benchmark.write_text(json.dumps({'cases':[{'query':'case from 2017',
                'relevant':[['case.pdf','1']]}]}), encoding='utf-8')
            with patch.multiple(app, query_engine=baseline, corpus_base_nodes=[first,other],
                                corpus_all_nodes=[], metadata_catalog={}, UPLOAD_DIR=uploads,
                                RUNTIME_DIR=folder, embed_model=Mock()), \
                 patch.object(app, 'extract_query_metadata', return_value={'year':['2017']}), \
                 patch.object(app, 'select_nodes', return_value=([first],[])), \
                 patch.object(app, 'build_query_engine', return_value=filtered) as builder:
                report, path = app.benchmark_metadata_ablation(str(benchmark), k=3, repetitions=2)
            self.assertIn('Metadata-filtering ablation', report)
            self.assertTrue(Path(path).is_file())
            output = json.loads(Path(path).read_text(encoding='utf-8'))
            self.assertEqual(output['summary']['filtered']['recall'], 1.0)
            self.assertEqual(output['summary']['unfiltered']['recall'], 0.0)
            self.assertEqual(output['cases'][0]['relevant'], [['case.pdf','1']])
            self.assertEqual(len(output['rows']), 4)
            builder.assert_called_once()

    def test_paired_modes_alternate_and_negative_queries_stay_separate(self):
        cases = [{'query': 'find', 'relevant': [['case.pdf', '1']]},
                 {'query': 'absent', 'relevant': []}]
        calls = []
        def retrieve(query, filtered):
            calls.append((query, filtered))
            if query == 'absent':
                return [] if filtered else [page(2)]
            return [page(1)] if filtered else [page(2)]
        ticks = iter(range(16))
        rows = compare_retrieval(cases, retrieve, k=1, repetitions=2, timer=lambda: next(ticks))
        self.assertEqual(calls, [('find', False), ('find', True), ('find', True), ('find', False),
                                 ('absent', True), ('absent', False), ('absent', False), ('absent', True)])
        results = summarize(rows)
        self.assertEqual(results['unfiltered']['recall'], 0.0)
        self.assertEqual(results['filtered']['recall'], 1.0)
        self.assertEqual(results['filtered']['negative_pass_rate'], 1.0)
        self.assertEqual(results['unfiltered']['negative_pass_rate'], 0.0)
        self.assertEqual(results['filtered']['positive_queries'], 1)
        report = render_comparison(rows, 1, 2)
        self.assertIn('| Recall@k | 0.000 | 1.000 | +1.000 |', report)
        self.assertIn('not a historical comparison', report)

    def test_invalid_repeats_rejected(self):
        with self.assertRaises(ValueError):
            compare_retrieval([], lambda *args: [], repetitions=0)
