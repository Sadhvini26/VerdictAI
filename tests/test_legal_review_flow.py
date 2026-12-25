"""Offline tests for the active legal review and failure diagnosis path."""

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from failure_diagnosis import diagnose
from legal_review_agent import (
    ClaimVerdict, Evidence, LegalReview, evaluate_legal, render_review,
)
from research_policy import QualityThresholds

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')


def node(page, text):
    return SimpleNamespace(node=SimpleNamespace(
        node_id=str(page), text=text,
        metadata={'file_name': 'case.pdf', 'page_label': str(page)}))


def review(status='supported', sufficient=True, answer_relevance=.9,
           context_relevance=.9):
    ids = (1,) if status != 'unsupported' else ()
    return LegalReview(
        (ClaimVerdict(1, 'The notice was incomplete.', status, ids, 'Model reason.'),),
        context_relevance, answer_relevance, sufficient, 'Review feedback.')


class LegalReviewTests(unittest.TestCase):
    def test_claim_support_and_evidence_id_are_validated(self):
        responses = iter([
            {'claims': ['The notice was incomplete.']},
            {'context_relevance': .9, 'answer_relevance': .9,
             'context_sufficient': True, 'extraction_complete': True,
             'feedback': '', 'verdicts': [
                 {'id': 1, 'status': 'supported', 'evidence_ids': [1],
                  'reason': 'Direct statement.'}]},
        ])
        evidence = (Evidence(1, 'The notice was incomplete.', 'case.pdf, page 1'),)
        result = evaluate_legal(lambda prompt: json.dumps(next(responses)),
                                'What did the court find?', 'The notice was incomplete.', evidence)
        self.assertEqual(result.groundedness, 1.0)
        self.assertEqual(diagnose(result, QualityThresholds()).action, 'accept')
        self.assertIn('case.pdf, page 1', render_review(result, evidence))

    def test_missing_reason_or_invalid_id_downgrades_only_that_claim(self):
        responses = iter([
            {'claims': ['First.', 'Second.']},
            {'context_relevance': .9, 'answer_relevance': .9,
             'context_sufficient': True, 'extraction_complete': True,
             'feedback': '', 'verdicts': [
                 {'id': 1, 'status': 'supported', 'evidence_ids': [1],
                  'reason': 'Direct statement.'},
                 {'id': 2, 'status': 'supported', 'evidence_ids': [99]}]},
        ])
        result = evaluate_legal(lambda prompt: json.dumps(next(responses)),
                                'Question?', 'First. Second.',
                                (Evidence(1, 'First.', 'case.pdf, page 1'),))
        self.assertEqual([claim.status for claim in result.claims],
                         ['supported', 'unsupported'])
        self.assertEqual(diagnose(result, QualityThresholds()).code,
                         'unsupported_claim')

    def test_failure_diagnosis_prioritizes_context_and_contradictions(self):
        thresholds = QualityThresholds()
        self.assertEqual(diagnose(review(sufficient=False), thresholds).code,
                         'missing_evidence')
        self.assertEqual(diagnose(review(status='contradicted'), thresholds).action,
                         'revise')
        self.assertEqual(diagnose(None, thresholds, 'JSON error').action,
                         'abstain')

    def test_supported_answer_is_accepted_without_correction(self):
        import app
        found = [node(1, 'The notice was incomplete.')]
        engine = Mock()
        engine.retrieve.return_value = found
        engine.synthesize.return_value = 'The notice was incomplete.'
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', return_value=review()) as evaluator, \
             patch.object(app, 'refine_query') as refine:
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer accepted', output)
        evaluator.assert_called_once()
        refine.assert_not_called()

    def test_app_runs_both_json_review_calls_and_accepts_supported_claim(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [node(1, 'The notice was incomplete.')]
        engine.synthesize.return_value = 'The notice was incomplete.'
        responses = iter([
            {'claims': ['The notice was incomplete.']},
            {'context_relevance': .9, 'answer_relevance': .9,
             'context_sufficient': True, 'extraction_complete': True,
             'feedback': '', 'verdicts': [
                 {'id': 1, 'status': 'supported', 'evidence_ids': [1],
                  'reason': 'The passage states this finding.'}]},
        ])
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, '_complete', side_effect=lambda prompt, **kwargs:
                          json.dumps(next(responses))) as model:
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer accepted', output)
        self.assertIn('Supported claim units: 1/1', output)
        self.assertEqual(model.call_count, 2)
        self.assertTrue(all(call.kwargs['json_mode'] for call in model.call_args_list))

    def test_unsupported_answer_with_sufficient_context_skips_additional_search(self):
        import app
        found = [node(1, 'The notice was incomplete.')]
        engine = Mock()
        engine.retrieve.return_value = found
        engine.synthesize.return_value = 'The notice was complete.'
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', side_effect=[
                 review('unsupported'), review('supported')]) as evaluator, \
             patch.object(app, 'refine_query', return_value='focused query'), \
             patch.object(app, '_retrieve_additional', return_value=(found, 0)) as search, \
             patch.object(app, '_revise_legal_answer',
                          return_value='The notice was incomplete.') as revise:
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer accepted after correction', output)
        self.assertEqual(evaluator.call_count, 2)
        search.assert_not_called()
        revise.assert_called_once()

    def test_contradicted_claim_triggers_one_revision(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [node(1, 'The notice was incomplete.')]
        engine.synthesize.return_value = 'The notice was complete.'
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', side_effect=[
                 review('contradicted'), review('supported')]) as evaluator, \
             patch.object(app, 'refine_query') as refine, \
             patch.object(app, '_revise_legal_answer',
                          return_value='The notice was incomplete.') as revise:
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer accepted after correction', output)
        self.assertEqual(evaluator.call_count, 2)
        revise.assert_called_once()
        refine.assert_not_called()

    def test_rejected_causal_connection_revises_directly_without_search(self):
        import app
        causal = LegalReview((ClaimVerdict(
            1, 'The notice was incomplete because of retention.', 'unsupported', (),
            'Causality/absence audit: The source does not state this connection.'),),
            .9, .9, True, 'Causal connection unsupported.')
        engine = Mock()
        engine.retrieve.return_value = [node(1, 'The notice was incomplete.')]
        engine.synthesize.return_value = causal.claims[0].text
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', side_effect=[causal, review()]), \
             patch.object(app, '_retrieve_additional') as search, \
             patch.object(app, '_revise_legal_answer',
                          return_value='The notice was incomplete.') as revise:
            output = app._query_with_legal_review('Why was the notice complete?', engine)
        self.assertIn('Answer accepted after correction', output)
        self.assertIn('unsupported_relationship', output)
        search.assert_not_called()
        revise.assert_called_once()

    def test_unresolved_second_review_withholds_draft(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [node(1, 'The notice was incomplete.')]
        engine.synthesize.return_value = 'The notice was complete.'
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', side_effect=[
                 review('contradicted'), review('unsupported')]) as evaluator, \
             patch.object(app, '_revise_legal_answer',
                          return_value='Another unsupported claim.'):
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer withheld', output)
        self.assertNotIn('Another unsupported claim.', output)
        self.assertEqual(evaluator.call_count, 2)

    def test_unavailable_evaluation_withholds_answer(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [node(1, 'The notice was incomplete.')]
        engine.synthesize.return_value = 'The notice was incomplete.'
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', side_effect=ValueError('invalid review')):
            output = app._query_with_legal_review('What did the court find?', engine)
        self.assertIn('Answer withheld', output)
        self.assertNotIn('The notice was incomplete.', output)

    def test_ask_checkbox_routes_to_legal_review(self):
        import app
        engine = Mock()
        with patch.multiple(app, query_engine=engine, corpus_base_nodes=[1],
                            corpus_all_nodes=[1], metadata_catalog={}), \
             patch.object(app, 'extract_query_metadata', return_value={}), \
             patch.object(app, 'select_nodes', return_value=([1], [1])), \
             patch.object(app, '_query_with_legal_review',
                          return_value='reviewed') as active:
            result = app.query_model('Question?', legal_review=True)
        self.assertEqual(result, 'reviewed')
        self.assertIs(active.call_args.args[1], engine)


if __name__ == '__main__':
    unittest.main()
