import ast
import unittest
from apply_retrieval_metrics_patch import patch

FIXTURE = '''def build_query_engine(base, children, embedding):
    pass

def process_pdf():
    approve_review(paths, reviewed_json, review_state, confirmed)

def query_model():
    select_nodes(corpus_base_nodes, corpus_all_nodes, filters)

with gr.Blocks(title="Legal Query RAG") as demo:
    user_query.submit(query_model, inputs=[user_query, metadata_input], outputs=response_output)
'''
class PatchTests(unittest.TestCase):
    def test_patch(self):
        updated=patch(FIXTURE)
        ast.parse(updated)
        self.assertIn('engine.retrieve(QueryBundle(query_str=query))',updated)
        self.assertIn('benchmark_button.click',updated)
    def test_reject_invalid(self):
        with self.assertRaises(ValueError): patch('pass')
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError): patch(patch(FIXTURE))
    def test_reject_explainability(self):
        with self.assertRaises(ValueError): patch('from explainable_retrieval import x\n'+FIXTURE)
