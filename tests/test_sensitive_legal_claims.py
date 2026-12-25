"""Regression tests for unsupported causality and document-wide absence."""
import json
import unittest

from legal_review_agent import Evidence, evaluate_legal, _quote_matches
from failure_diagnosis import diagnose
from research_policy import QualityThresholds


class SensitiveClaimTests(unittest.TestCase):
    def run_review(self, answer, passage, audit, extracted=None):
        claims = extracted or [answer]
        replies = iter([
            {'claims': claims},
            {'context_relevance': 1., 'answer_relevance': 1.,
             'context_sufficient': True, 'extraction_complete': True, 'feedback': '',
             'verdicts': [{'id': i, 'status': 'supported', 'evidence_ids': [1],
                           'reason': 'Initial review accepted.'}
                          for i in range(1, len(claims) + 1)]},
            {'verdicts': audit},
        ])
        return evaluate_legal(lambda prompt: json.dumps(next(replies)),
                              'What happened?', answer,
                              (Evidence(1, passage, 'case.pdf, page 1'),))

    def test_silence_does_not_establish_no_additional_remedies(self):
        result = self.run_review(
            'No additional facts, legal authorities, or remedies are provided.',
            'The court directed a clear retention schedule.',
            [{'id': 1, 'status': 'unsupported', 'explicit_support': False,
              'reason': 'The excerpt cannot establish complete-document absence.',
              'citations': []}])
        self.assertEqual(result.claims[-1].status, 'unsupported')
        self.assertEqual(diagnose(result, QualityThresholds()).action, 'revise')
        self.assertEqual(len(result.claims), 1)
        self.assertNotIn('Initial review accepted', result.feedback)

    def test_causal_connection_survives_extractor_splitting_it_away(self):
        result = self.run_review(
            'The court found the notice incomplete because it omitted the retention period.',
            'A participant challenged the notice. The court found it incomplete.',
            [{'id': 1, 'status': 'unsupported', 'explicit_support': False,
              'reason': 'No explicit court reasoning establishes the connection.',
              'citations': []}],
            extracted=['The notice omitted the retention period.',
                       'The court found the notice incomplete.'])
        self.assertEqual(len(result.claims), 3)
        self.assertIn('because', result.claims[-1].text)
        self.assertEqual(result.claims[-1].status, 'unsupported')

    def test_explicit_causal_evidence_can_pass(self):
        text = 'The court rejected the notice because it omitted the retention period.'
        result = self.run_review(text, text, [
            {'id': 1, 'status': 'supported', 'explicit_support': True,
             'reason': 'The source explicitly supplies the reason.',
             'citations': [{'passage': 1, 'quote': text}]}])
        self.assertTrue(all(c.status == 'supported' for c in result.claims))

    def test_false_premise_correction_gets_evidence_checked_relevance_reassessment(self):
        passage = 'The court found the notice incomplete.'
        replies = iter([
            {'claims': [passage]},
            {'context_relevance': 0, 'answer_relevance': 0,
             'context_sufficient': True, 'extraction_complete': True,
             'feedback': 'Answer contradicts the question.',
             'verdicts': [{'id': 1, 'status': 'supported', 'evidence_ids': [1],
                           'reason': 'The finding is explicit.'}]},
            {'context_relevance': .9, 'answer_relevance': .9,
             'reason': 'The answer directly corrects the false premise.',
             'citations': [{'passage': 1, 'quote': passage}]},
        ])
        result = evaluate_legal(lambda prompt: json.dumps(next(replies)),
            'Why did the court find the notice complete?', passage,
            (Evidence(1, passage, 'case.pdf, page 2'),))
        self.assertEqual(diagnose(result, QualityThresholds()).action, 'accept')
        self.assertIn('Relevance reassessment', result.feedback)

    def test_relevance_reassessment_cannot_use_fabricated_source_text(self):
        replies = iter([
            {'claims': ['The notice was incomplete.']},
            {'context_relevance': 0, 'answer_relevance': 0,
             'context_sufficient': True, 'extraction_complete': True, 'feedback': '',
             'verdicts': [{'id': 1, 'status': 'supported', 'evidence_ids': [1],
                           'reason': 'The finding is explicit.'}]},
            {'context_relevance': 1, 'answer_relevance': 1, 'reason': 'Relevant.',
             'citations': [{'passage': 1, 'quote': 'The notice was complete.'}]},
        ])
        with self.assertRaises(ValueError):
            evaluate_legal(lambda prompt: json.dumps(next(replies)),
                'Why was the notice complete?', 'The notice was incomplete.',
                (Evidence(1, 'The notice was incomplete.', 'case.pdf, page 2'),))

    def test_fabricated_quote_cannot_pass_sensitive_audit(self):
        result = self.run_review(
            'No additional remedies were ordered.', 'A retention schedule was ordered.',
            [{'id': 1, 'status': 'supported', 'explicit_support': True,
              'reason': 'Asserted support.',
              'citations': [{'passage': 1, 'quote': 'No additional remedies were ordered.'}]}])
        self.assertEqual(result.claims[-1].status, 'unsupported')

    def test_missing_audit_verdict_fails_closed(self):
        result = self.run_review('The notice was rejected because it was incomplete.',
                                 'The notice was incomplete.', [])
        self.assertEqual(result.claims[-1].status, 'unsupported')

    def test_quote_normalization_preserves_negation_and_word_boundaries(self):
        self.assertTrue(_quote_matches('notice incomplete', 'notice\nincomplete'))
        self.assertFalse(_quote_matches('complete', 'incomplete'))
        self.assertFalse(_quote_matches('No remedy was ordered.', 'A remedy was ordered.'))
