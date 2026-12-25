import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from diagnosis_latency import compare_latency, render_latency, MeasuredEngine
from legal_review_agent import ClaimVerdict, LegalReview


class RateLimitError(Exception):
    status_code = 429


class LatencyTests(unittest.TestCase):
    def test_shared_initialization_alternating_order_and_paired_times(self):
        initialize = Mock(return_value={'draft': 'original', 'evidence': []})
        modes = []
        def recover(mode, initial):
            modes.append(mode)
            return dict(accepted=True, correction_attempted=True, retrieval_calls=mode == 'query_refinement')
        ticks = iter(range(20))
        result = compare_latency(initialize, recover, 2, timer=lambda: next(ticks))
        self.assertEqual(initialize.call_count, 2)
        self.assertEqual(modes, ['query_refinement', 'targeted_diagnosis',
                                 'targeted_diagnosis', 'query_refinement'])
        self.assertTrue(all(row['accounted_seconds'] == 2 for row in result['rows']))
        self.assertIn('Completed error-free pairs: 2', render_latency(result))

    def test_quota_retains_partial_pair_without_reporting_speed_improvement(self):
        saved = []
        recover = Mock(side_effect=[dict(accepted=True), RateLimitError('quota')])
        result = compare_latency(lambda: {'draft': 'original'}, recover,
                                 checkpoint=lambda state: saved.append(json.loads(json.dumps(state))))
        self.assertEqual(result['status'], 'rate_limited')
        self.assertEqual(len(result['rows']), 2)
        self.assertEqual(result['rows'][1]['error'], 'RateLimitError')
        self.assertIn('No valid paired timing', render_latency(result))
        self.assertEqual(saved[-1]['status'], 'rate_limited')

    def test_no_correction_and_different_acceptance_are_reported(self):
        result = compare_latency(lambda: {}, lambda mode, initial: dict(
            accepted=mode == 'query_refinement', correction_attempted=False))
        report = render_latency(result)
        self.assertIn('Acceptance differs', report)
        self.assertIn('No recovery was needed', report)

    def test_quota_during_initialization_stops_without_fake_timing_rows(self):
        recover = Mock()
        result = compare_latency(Mock(side_effect=RateLimitError('quota')), recover, 3)
        self.assertEqual(result['status'], 'rate_limited')
        self.assertEqual(result['rows'], [])
        self.assertEqual(len(result['errors']), 1)
        recover.assert_not_called()

    def test_measured_engine_counts_both_retrieval_routes_and_synthesis(self):
        raw = Mock()
        measured = MeasuredEngine(raw)
        measured.retrieve('q')
        measured.retriever.retrieve('extra')
        measured.synthesize('q', [])
        self.assertEqual((measured.retrieval_calls, measured.generation_calls), (2, 1))
        raw.retriever.retrieve.assert_called_once_with('extra')

    def test_app_compares_actual_recovery_paths_and_exports_results(self):
        os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
        import app
        node = SimpleNamespace(node_id='one', text='The notice was incomplete.',
                               metadata={'file_name': 'case.pdf', 'page_label': '1'})
        engine = Mock()
        engine.retrieve.return_value = [SimpleNamespace(node=node)]
        engine.synthesize.return_value = 'The notice was incomplete. Invented fact.'
        rejected = LegalReview((
            ClaimVerdict(1, 'The notice was incomplete.', 'supported', (1,), 'Explicit.'),
            ClaimVerdict(2, 'Invented fact.', 'unsupported', (), 'Absent.')), 1, 1, True, '')
        accepted = LegalReview((ClaimVerdict(1, 'The notice was incomplete.', 'supported',
                                              (1,), 'Explicit.'),), 1, 1, True, '')
        with TemporaryDirectory() as directory, \
             patch.multiple(app, query_engine=engine, corpus_base_nodes=[node], corpus_all_nodes=[],
                            metadata_catalog={}, RUNTIME_DIR=Path(directory)), \
             patch.object(app, 'extract_query_metadata', return_value={}), \
             patch.object(app, 'select_nodes', return_value=([node], [])), \
             patch.object(app, 'assess_context', return_value=(True, 'Explicit.')), \
             patch.object(app, 'refine_query', return_value='Refined question'), \
             patch.object(app, 'evaluate_legal', side_effect=[rejected, accepted, accepted]):
            report, path = app.check_diagnosis_latency('Finding?', '', 1)
            self.assertIsNotNone(path, report)
            result = json.loads(Path(path).read_text())
            self.assertEqual(result['status'], 'complete')
            refinement, diagnosis = result['rows']
            self.assertEqual(refinement['retrieval_calls'], 1)
            self.assertEqual(refinement['generation_calls'], 1)
            self.assertEqual(diagnosis['retrieval_calls'], 0)
            self.assertEqual(diagnosis['generation_calls'], 0)
            self.assertTrue(diagnosis['accepted'])
            self.assertEqual(engine.retrieve.call_count, 2)
            self.assertEqual(engine.synthesize.call_count, 2)


if __name__ == '__main__':
    unittest.main()
