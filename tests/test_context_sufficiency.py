import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from context_sufficiency import assess_context
from research_policy import QualityScores


def evidence(text):
    return SimpleNamespace(node=SimpleNamespace(text=text, metadata={'file_name': 'case.pdf', 'page_label': '1'}))


class ContextSufficiencyTests(unittest.TestCase):
    def test_invalid_context_json_gets_one_validated_format_retry(self):
        complete = Mock(side_effect=['not JSON', json.dumps({
            'sufficient': True, 'reason': 'Explicit finding.',
            'evidence': [{'passage': 0, 'quote': 'The notice was incomplete.'}]})])
        trace = {}
        sufficient, _ = assess_context('What was the finding?',
            [evidence('The notice was incomplete.')], complete, trace)
        self.assertTrue(sufficient)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual([a['category'] for a in trace['attempts']],
                         ['invalid_response', 'valid_response'])

    def test_invalid_context_evidence_is_never_accepted_on_retry(self):
        complete = Mock(return_value=json.dumps({
            'sufficient': True, 'reason': 'Claimed support.',
            'evidence': [{'passage': 0, 'quote': 'The court awarded money.'}]}))
        trace = {}
        sufficient, reason = assess_context('What amount?',
            [evidence('The notice was incomplete.')], complete, trace)
        self.assertFalse(sufficient)
        self.assertIn('unavailable', reason)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(trace['failure_category'], 'invalid_response')

    def test_provider_failure_is_not_retried_as_format_failure(self):
        complete = Mock(side_effect=ConnectionError('offline'))
        trace = {}
        sufficient, reason = assess_context('What amount?',
            [evidence('The notice was incomplete.')], complete, trace)
        self.assertFalse(sufficient)
        self.assertIn('ConnectionError', reason)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(trace['failure_category'], 'provider_error')

    def test_valid_insufficiency_is_not_retried_for_a_more_favorable_verdict(self):
        complete = Mock(return_value=json.dumps({
            'sufficient': False, 'reason': 'No amount stated.', 'evidence': []}))
        sufficient, _ = assess_context('What amount?',
            [evidence('The notice was incomplete.')], complete)
        self.assertFalse(sufficient)
        complete.assert_called_once()

    def test_ask_path_checks_context_before_generation(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [evidence('The notice was incomplete.')]
        with patch.object(app, 'query_engine', engine), patch.object(app, 'corpus_base_nodes', [1]), \
             patch.object(app, 'corpus_all_nodes', [1]), patch.object(app, 'metadata_catalog', {}), \
             patch.object(app, 'select_nodes', return_value=([1], [1])), \
             patch.object(app, 'extract_query_metadata', return_value={}), \
             patch.object(app, 'assess_context', return_value=(False, 'No compensation amount.')):
            answer = app.query_model('What compensation was awarded?')
        self.assertIn('Insufficient context: No compensation amount.', answer)
        engine.synthesize.assert_not_called()

    def test_empty_and_missing_information_stop_before_generation(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = []
        with patch.object(app, 'query_engine', engine), patch.object(app, 'corpus_base_nodes', [1]), \
             patch.object(app, 'corpus_all_nodes', [1]), patch.object(app, 'metadata_catalog', {}), \
             patch.object(app, 'select_nodes', return_value=([1], [1])), \
             patch.object(app, 'extract_query_metadata', return_value={}), \
             patch.object(app, 'run_feedback_loop', wraps=app.run_feedback_loop):
            self.assertIn('Insufficient context', app.query_model('What compensation was awarded?'))
        engine.synthesize.assert_not_called()

        engine.retrieve.return_value = [evidence('The notice was incomplete.')]
        verdict = json.dumps({'sufficient': False, 'reason': 'No compensation amount appears.', 'evidence': []})
        with patch.object(app, 'assess_context', side_effect=lambda q, n: assess_context(q, n, Mock(return_value=verdict))):
            response, scores, error = app._query_and_evaluate('What compensation was awarded?', engine)
        self.assertIsNone(response)
        self.assertEqual(scores, QualityScores())
        self.assertIn('No compensation amount appears', error)
        engine.synthesize.assert_not_called()

    def test_supported_context_generates_once_using_assessed_nodes(self):
        import app
        nodes = [evidence('The court found the notice incomplete.')]
        engine = Mock()
        engine.retrieve.return_value = nodes
        engine.synthesize.return_value = SimpleNamespace(source_nodes=nodes, __str__=lambda self: 'The notice was incomplete.')
        verdict = json.dumps({'sufficient': True, 'reason': 'The finding is stated.',
                              'evidence': [{'passage': 0, 'quote': 'The court found the notice incomplete.'}]})
        with patch.object(app, 'assess_context', side_effect=lambda q, n: assess_context(q, n, Mock(return_value=verdict))), \
             patch.dict(app.os.environ, {'OPENAI_API_KEY': ''}):
            response, _, error = app._query_and_evaluate('What did the court find?', engine)
        self.assertIs(response, engine.synthesize.return_value)
        self.assertEqual(engine.synthesize.call_args.args[1], nodes)
        self.assertEqual(error, 'OPENAI_API_KEY is missing')

    def test_malformed_or_invented_evidence_fails_closed(self):
        for verdict in ['not json', json.dumps({'sufficient': True, 'reason': 'yes', 'evidence': []}),
                        json.dumps({'sufficient': True, 'reason': 'yes',
                                    'evidence': [{'passage': 0, 'quote': 'The court awarded money.'}]}),
                        json.dumps({'sufficient': True, 'reason': 'yes',
                                    'evidence': [{'passage': 0, 'quote': 'complete'}]})]:
            sufficient, _ = assess_context('What happened?', [evidence('The notice was incomplete.')],
                                           Mock(return_value=verdict))
            self.assertFalse(sufficient)

    def test_directly_contradicted_premise_is_answerable(self):
        passage = 'The reviewing court found the notice incomplete.'
        initial = json.dumps({'sufficient': False, 'reason': 'The passage does not state it was complete.', 'evidence': []})
        corrected = json.dumps({'sufficient': True, 'reason': 'It directly states the opposite finding.',
                                'evidence': [{'passage': 0, 'quote': passage}]})
        complete = Mock(side_effect=[initial, corrected])
        sufficient, reason = assess_context('Why did the court find the notice complete?',
                                            [evidence(passage)], complete)
        self.assertTrue(sufficient)
        self.assertIn('opposite finding', reason)
        self.assertIn('FALSE PREMISE', complete.call_args.args[0])

    def test_missing_second_part_still_abstains(self):
        passage = 'The reviewing court found the notice incomplete.'
        initial = json.dumps({'sufficient': False, 'reason': 'No compensation amount.', 'evidence': []})
        attempted = json.dumps({'sufficient': False, 'reason': 'Compensation remains unstated.', 'evidence': []})
        sufficient, _ = assess_context('Why was the notice complete and what compensation was awarded?',
                                       [evidence(passage)], Mock(side_effect=[initial, attempted]))
        self.assertFalse(sufficient)
