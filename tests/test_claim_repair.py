"""Corrections must not recreate rejected causality or completeness claims."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from claim_repair import retain_supported_claims, extract_source_answer, NoSupportedRepair
from failure_diagnosis import diagnose
from legal_review_agent import ClaimVerdict, Evidence, LegalReview
from research_policy import QualityThresholds

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')


class ClaimRepairTests(unittest.TestCase):
    def test_no_supported_repair_is_recorded_as_policy_abstention(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [SimpleNamespace(node=SimpleNamespace(
            text='Background.', metadata={}))]
        engine.synthesize.return_value = 'Unsupported answer.'
        rejected = LegalReview((ClaimVerdict(1, 'Unsupported answer.', 'unsupported', (),
                                            'No support.'),), 1, 1, True, '')
        trace = {}
        with patch.object(app, 'assess_context', return_value=(True, 'Found.')), \
             patch.object(app, 'evaluate_legal', return_value=rejected), \
             patch.object(app, '_revise_legal_answer', side_effect=NoSupportedRepair('No excerpts.')):
            output = app._query_with_legal_review('Question?', engine, trace=trace)
        self.assertIn('policy abstention', output)
        self.assertIsNone(trace['error'])
        self.assertEqual(trace['diagnosis'], 'no_supported_repair')
        self.assertFalse(trace['accepted'])

    def test_valid_empty_excerpt_selection_is_an_abstention_not_invalid_json(self):
        with self.assertRaises(NoSupportedRepair):
            extract_source_answer(lambda prompt: json.dumps({'excerpts': []}),
                                  'Directions?', (Evidence(1, 'Background.', 'case.pdf'),))

    def setUp(self):
        self.evidence = (Evidence(1, 'The court directed a clear retention schedule. '
            'It directed limiting access to authorised staff.', 'case.pdf, page 2'),)
        self.review = LegalReview((
            ClaimVerdict(1, 'The court directed a clear retention schedule.', 'supported', (1,), 'Explicit.'),
            ClaimVerdict(2, 'It directed limiting access to authorised staff.', 'supported', (1,), 'Explicit.'),
            ClaimVerdict(3, 'No other retention or access requirements are stated.',
                         'unsupported', (), 'Causality/absence audit: Scope not established.'),
        ), 1, 1, True, 'Rejected absence assertion.')

    def test_previous_q5_regression_retains_supported_directions_only(self):
        repair = retain_supported_claims(self.review, self.evidence)
        self.assertEqual(repair.kept_claim_ids, (1, 2))
        self.assertEqual(repair.removed_claim_ids, (3,))
        self.assertNotIn('No other', repair.answer)
        self.assertIn('retention schedule', repair.answer)
        self.assertIn('authorised staff', repair.answer)

    def test_no_supported_claim_is_not_relabelled_or_accepted(self):
        rejected = LegalReview((self.review.claims[2],), 1, 1, True, '')
        self.assertIsNone(retain_supported_claims(rejected, self.evidence))
        self.assertNotEqual(diagnose(rejected, QualityThresholds()).action, 'accept')

    def test_extract_fallback_cannot_invent_or_join_quotes(self):
        for quote in ('The court ordered compensation.',
                      'The court directed a clear retention schedule and limiting access.'):
            with self.subTest(quote=quote), self.assertRaises(ValueError):
                extract_source_answer(lambda prompt: json.dumps({'excerpts': [
                    {'passage': 1, 'quote': quote}]}), 'Directions?', self.evidence)

    def test_valid_excerpt_fallback_copies_source_without_completeness_assertion(self):
        quote = 'The court directed a clear retention schedule.'
        repair = extract_source_answer(lambda prompt: json.dumps({'excerpts': [
            {'passage': 1, 'quote': quote}]}), 'Directions?', self.evidence)
        self.assertEqual(repair.answer, '- ' + quote)
        self.assertEqual(repair.method, 'extract_source_excerpts')

    def test_supported_but_uncited_or_invalid_cited_text_is_not_reused(self):
        for refs in ((), (99,)):
            review = LegalReview((ClaimVerdict(1, 'Claim.', 'supported', refs, 'Model reason.'),),
                                 1, 1, True, '')
            self.assertIsNone(retain_supported_claims(review, self.evidence))

    def test_app_rechecks_repair_without_generation_or_additional_retrieval(self):
        import app
        nodes = [SimpleNamespace(node=SimpleNamespace(text=self.evidence[0].text,
                  node_id='one', metadata={'file_name': 'case.pdf', 'page_label': '2'}))]
        engine = Mock()
        engine.retrieve.return_value = nodes
        engine.synthesize.return_value = 'Directions. No other requirements are stated.'
        final_review = LegalReview(self.review.claims[:2], 1, 1, True, 'Supported.')
        trace = {}
        with patch.object(app, 'assess_context', return_value=(True, 'Sufficient.')), \
             patch.object(app, 'evaluate_legal', side_effect=[self.review, final_review]) as judge, \
             patch.object(app, '_complete') as model, \
             patch.object(app, '_retrieve_additional') as search:
            output = app._query_with_legal_review('What directions were made?', engine, trace=trace)
        self.assertIn('Answer accepted after correction', output)
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(engine.synthesize.call_count, 1)
        model.assert_not_called()
        search.assert_not_called()
        self.assertEqual(trace['repairs'][0]['method'], 'retain_supported_claims')
        self.assertNotIn('No other', trace['final_answer'])

    def test_bad_second_review_still_withholds_after_supported_claim_repair(self):
        import app
        engine = Mock()
        engine.retrieve.return_value = [SimpleNamespace(node=SimpleNamespace(
            text=self.evidence[0].text, node_id='one', metadata={}))]
        engine.synthesize.return_value = 'Initial draft.'
        with patch.object(app, 'assess_context', return_value=(True, 'Sufficient.')), \
             patch.object(app, 'evaluate_legal', side_effect=[self.review, self.review]):
            output = app._query_with_legal_review('What directions?', engine)
        self.assertIn('Answer withheld', output)
