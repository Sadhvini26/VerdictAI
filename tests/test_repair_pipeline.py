"""Exercise real diagnosis, repair and review parsing with scripted model JSON.

No Groq/OpenAI requests are sent. These validate control flow and evidence
handling, not the reliability of a live model's support judgments.
"""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

FACT = 'The reviewing court found the notice incomplete.'
BAD = 'The reviewing court found the notice complete.'
INVENTED = 'The court awarded compensation of INR 5000.'


def verdicts(*statuses):
    return dict(context_relevance=1, answer_relevance=1, context_sufficient=True,
                extraction_complete=True, feedback='Scripted test assessment.',
                verdicts=[dict(id=i, status=status,
                    evidence_ids=[] if status == 'unsupported' else [1],
                    reason='Scripted verdict for controlled branch testing.')
                    for i, status in enumerate(statuses, 1)])


class RepairPipelineTests(unittest.TestCase):
    def exercise(self, draft, responses):
        import app
        source = SimpleNamespace(node=SimpleNamespace(node_id='test-page', text=FACT,
            metadata={'file_name': 'synthetic_repair_fixture.pdf', 'page_label': '1'}))
        engine = Mock()
        engine.retrieve.return_value = [source]
        engine.synthesize.return_value = draft
        trace = {}
        with patch.object(app, 'assess_context', return_value=(True, 'Controlled source fact.')), \
             patch.object(app, '_complete', side_effect=[json.dumps(r) for r in responses]) as complete:
            output = app._query_with_legal_review('What did the court find?', engine, trace=trace)
        self.assertEqual(complete.call_count, len(responses))
        self.assertEqual(engine.retrieve.call_count, 1, 'Sufficient evidence should avoid another search.')
        self.assertEqual(engine.synthesize.call_count, 1)
        return output, trace

    def test_contradiction_replaced_with_validated_source_then_reviewed(self):
        output, trace = self.exercise(BAD, [
            {'claims': [BAD]}, verdicts('contradicted'),
            {'excerpts': [{'passage': 1, 'quote': FACT}]},
            {'claims': [FACT]}, verdicts('supported')])
        self.assertTrue(trace['accepted'])
        self.assertEqual(trace['final_answer'], '- ' + FACT)
        self.assertEqual(trace['repairs'][0]['method'], 'extract_source_excerpts')
        self.assertEqual(len(trace['assessments']), 2)
        self.assertIn('Answer accepted after correction', output)
        self.assertNotIn(BAD, output)

    def test_unsupported_compensation_removed_supported_finding_retained(self):
        output, trace = self.exercise(FACT + ' ' + INVENTED, [
            {'claims': [FACT, INVENTED]}, verdicts('supported', 'unsupported'),
            {'claims': [FACT]}, verdicts('supported')])
        self.assertTrue(trace['accepted'])
        self.assertEqual(trace['final_answer'], '- ' + FACT)
        self.assertEqual(trace['repairs'][0]['removed_claim_ids'], (2,))
        self.assertNotIn('INR 5000', output)
        self.assertEqual(len(trace['repairs']), 1)

    def test_repaired_text_rejected_on_second_review_stops_and_withholds(self):
        output, trace = self.exercise(FACT + ' ' + INVENTED, [
            {'claims': [FACT, INVENTED]}, verdicts('supported', 'unsupported'),
            {'claims': [FACT]}, verdicts('unsupported')])
        self.assertFalse(trace['accepted'])
        self.assertEqual(len(trace['repairs']), 1)
        self.assertEqual(len(trace['assessments']), 2)
        self.assertIn('Answer withheld', output)
        self.assertNotIn('Answer accepted after correction', output)

    def test_invented_repair_quote_is_rejected_before_second_review(self):
        output, trace = self.exercise(BAD, [
            {'claims': [BAD]}, verdicts('contradicted'),
            {'excerpts': [{'passage': 1, 'quote': INVENTED}]}])
        self.assertFalse(trace['accepted'])
        self.assertEqual(trace['error'], 'ValueError')
        self.assertEqual(len(trace['assessments']), 1)
        self.assertIn('Answer withheld', output)


if __name__ == '__main__':
    unittest.main()
