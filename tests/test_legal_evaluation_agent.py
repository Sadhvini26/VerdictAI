import json, unittest
from legal_evaluation_agent import evaluate_legal, accepted, summary, quote_in_passage
from apply_legal_evaluation_patch import patch

class Tests(unittest.TestCase):
    def evaluate(self,status='supported',quote='No compensation was awarded.',complete=True):
        responses=iter([{'claims':['No compensation was awarded.']},{'context_relevance':.9,'answer_relevance':.9,'sufficient':True,'extraction_complete':complete,'feedback':'','verdicts':[{'id':1,'status':status,'passage':1,'quote':quote,'reason':'test'}]}])
        return evaluate_legal(lambda p:json.dumps(next(responses)), 'Compensation?', 'No compensation was awarded.', ['No compensation was awarded.'])
    def test_supported(self): self.assertTrue(accepted(self.evaluate()))
    def test_unsupported(self): self.assertFalse(accepted(self.evaluate('unsupported')))
    def test_contradicted(self): self.assertFalse(accepted(self.evaluate('contradicted')))
    def test_fake_quote(self):
        assessment = self.evaluate(quote='invented')
        self.assertFalse(accepted(assessment))
        self.assertEqual(assessment.claims[0].status, 'unsupported')
    def test_incomplete(self):
        with self.assertRaises(ValueError): self.evaluate(complete=False)
    def test_missing_reason_fails_only_that_claim(self):
        responses = iter([
            {'claims': ['The notice was incomplete.', 'The agency limited access.']},
            {'context_relevance': .9, 'answer_relevance': .9, 'sufficient': True,
             'extraction_complete': True, 'feedback': '', 'verdicts': [
                 {'id': 1, 'status': 'supported', 'passage': 1,
                  'quote': 'The notice was incomplete.', 'reason': 'Direct statement.'},
                 {'id': 2, 'status': 'supported', 'passage': 1,
                  'quote': 'The agency limited access.'}]}])
        assessment = evaluate_legal(lambda prompt: json.dumps(next(responses)),
            'What happened?', 'The notice was incomplete. The agency limited access.',
            ['The notice was incomplete. The agency limited access.'])
        self.assertEqual([claim.status for claim in assessment.claims], ['supported', 'unsupported'])
        self.assertIn('omitted the reason', assessment.claims[1].reason)
        self.assertFalse(accepted(assessment))
        report = summary(assessment)
        self.assertIn('Claim 2 (unsupported)', report)
        self.assertIn('omitted the reason', report)
        self.assertIn('Passage 1', report)
    def test_quote_boundaries_and_insufficient_context_report(self):
        self.assertFalse(quote_in_passage('complete', 'incomplete'))
        self.assertTrue(quote_in_passage('notice incomplete', 'notice\nincomplete'))
        assessment = self.evaluate('unsupported')
        from dataclasses import replace
        report = summary(replace(assessment, sufficient=False, feedback='Missing answer to the second part.'))
        self.assertIn('context sufficient=False', report)
        self.assertIn('Missing answer to the second part.', report)
    def test_patch(self):
        src='def query_model(query):\n    active_engine = engine\n    outcome = run_feedback_loop(query)\n    return outcome\n\ndef benchmark_retrieval():\n    return 1\n'
        out=patch(src); self.assertIn('def benchmark_retrieval():\n    return 1',out)
        with self.assertRaises(ValueError): patch(out)
