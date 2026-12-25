"""A supported correction must not be rejected for disagreeing with a premise."""
from dataclasses import replace
import json
import unittest

from failure_diagnosis import diagnose
from legal_review_agent import (
    ClaimVerdict, Evidence, LegalReview, PremiseCorrection,
    _check_premise_correction, evaluate_legal, render_review,
)
from research_policy import QualityThresholds


class FalsePremiseReviewTests(unittest.TestCase):
    question = 'Why did the court find the notice complete?'
    answer = 'The reviewing court found the notice incomplete.'
    evidence = (Evidence(1, answer, 'privacy_2017.pdf, page 2'),)

    def decision(self, **changes):
        result = dict(false_premise=True, answer_corrects_premise=True,
                      all_parts_resolved=True, assumption='find the notice complete',
                      correction=self.answer, passage=1, quote=self.answer,
                      reason='The source states the opposite finding; the answer corrects it.')
        result.update(changes)
        return result

    def test_actual_zero_score_failure_has_explicit_correction_outcome(self):
        replies = iter([
            {'claims': [self.answer]},
            {'context_relevance': 0, 'answer_relevance': 0,
             'context_sufficient': True, 'extraction_complete': True,
             'feedback': 'The answer contradicts the question.',
             'verdicts': [{'id': 1, 'status': 'supported', 'evidence_ids': [1],
                           'reason': 'The source states this finding.'}]},
            {'context_relevance': 0, 'answer_relevance': 0,
             'reason': 'The source contradicts the question.',
             'citations': [{'passage': 1, 'quote': self.answer}]},
            self.decision(),
        ])
        result = evaluate_legal(lambda prompt: json.dumps(next(replies)),
                                self.question, self.answer, self.evidence)
        diagnosis = diagnose(result, QualityThresholds())
        self.assertEqual(diagnosis.action, 'accept')
        self.assertEqual(diagnosis.code, 'premise_corrected')
        self.assertEqual(result.answer_relevance, 0)
        self.assertEqual(result.context_relevance, 0)
        self.assertIn('false-premise correction', render_review(result, self.evidence))

    def test_fabricated_or_missing_anchors_cannot_authorize_correction(self):
        for changes in ({'quote': 'The court found the notice complete.'},
                        {'assumption': 'The court awarded money'},
                        {'correction': 'The court awarded money'},
                        {'passage': 99}, {'reason': ''}):
            with self.subTest(changes=changes):
                result = _check_premise_correction(
                    lambda prompt: json.dumps(self.decision(**changes)),
                    self.question, self.answer, self.evidence)
                self.assertIsNone(result)

    def test_unanswered_second_part_prevents_correction_acceptance(self):
        result = _check_premise_correction(
            lambda prompt: json.dumps(self.decision(all_parts_resolved=False)),
            self.question + ' What compensation was awarded?', self.answer, self.evidence)
        self.assertIsNone(result)

    def test_correction_cannot_override_unsupported_claims_or_missing_context(self):
        correction = PremiseCorrection('find the notice complete', self.answer,
                                       1, self.answer, 'The source corrects the premise.')
        supported = LegalReview((ClaimVerdict(1, self.answer, 'supported', (1,), 'Explicit.'),),
                                0, 0, True, '', correction)
        unsupported = replace(supported, claims=(ClaimVerdict(
            1, 'The court awarded money.', 'unsupported', (), 'Not established.'),))
        self.assertNotEqual(diagnose(unsupported, QualityThresholds()).action, 'accept')
        self.assertNotEqual(diagnose(replace(supported, context_sufficient=False),
                                     QualityThresholds()).action, 'accept')

    def test_uncorrected_premise_does_not_get_special_acceptance(self):
        result = _check_premise_correction(
            lambda prompt: json.dumps(self.decision(answer_corrects_premise=False)),
            self.question, self.answer, self.evidence)
        self.assertIsNone(result)
