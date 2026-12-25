import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from query_decomposition import QueryPlan, decompose_query, merge_candidates
from decomposition_comparison import compare_retrieval, render_comparison


def node(page):
    return SimpleNamespace(node=SimpleNamespace(node_id=str(page),
        metadata={'file_name':'a.pdf', 'page_label':str(page)}))


class DecompositionTests(unittest.TestCase):
    def test_app_merges_raw_candidates_and_reranks_for_original_question(self):
        import app
        calls = []
        candidates = {
            'original': [node(1)],
            'part one': [node(1), node(2)],
            'part two': [node(3)],
        }
        def raw(bundle):
            calls.append(bundle.query_str)
            return candidates[bundle.query_str]
        engine = SimpleNamespace(retriever=SimpleNamespace(retrieve=raw),
                                 retrieve=lambda bundle: candidates['original'])
        class Reranker:
            def postprocess_nodes(self, found, query_bundle):
                self_query.append(query_bundle.query_str)
                return list(reversed(found))
        self_query = []
        with patch.object(app, 'get_reranker', return_value=Reranker()) as factory:
            result = app.retrieve_with_plan(
                engine, 'original', QueryPlan(('part one', 'part two'), 'decomposed'), 2)
        self.assertEqual(calls, ['original', 'part one', 'part two'])
        self.assertEqual(self_query, ['original', 'part one', 'part two'])
        self.assertEqual([item.node.node_id for item in result], ['3', '2'])
        self.assertEqual([call.kwargs['top_n'] for call in factory.call_args_list], [3, 2, 1])

    def test_subquery_selection_recovers_pages_original_ranking_omits(self):
        import app
        batches = {'original': [node(i) for i in (1, 2, 3, 4)],
                   'part one': [node(5)], 'part two': [node(6)]}
        engine = SimpleNamespace(
            retriever=SimpleNamespace(retrieve=lambda bundle: batches[bundle.query_str]),
            retrieve=lambda bundle: batches['original'])
        class Reranker:
            def postprocess_nodes(self, found, query_bundle):
                return sorted(found, key=lambda item: int(item.node.node_id))
        diagnostics = {}
        with patch.object(app, 'get_reranker', return_value=Reranker()):
            result = app.retrieve_with_plan(
                engine, 'original', QueryPlan(('part one', 'part two'), 'decomposed'),
                4, diagnostics)
        self.assertEqual([item.node.node_id for item in result], ['1', '5', '6', '2'])
        self.assertEqual(len(diagnostics['candidate_pages']), 6)

    def test_simple_question_unchanged(self):
        self.assertEqual(decompose_query('q', lambda p:'{"subqueries":[]}'), QueryPlan())

    def test_merged_rerank_pool_is_bounded_and_includes_subqueries(self):
        plan = QueryPlan(('first', 'second'), 'decomposed')
        streams = {'original': [node(i) for i in range(1, 7)],
                   'first': [node(i) for i in range(7, 13)],
                   'second': [node(i) for i in range(13, 19)]}
        result = merge_candidates('original', plan, streams.__getitem__, max_candidates=6)
        self.assertEqual([item.node.node_id for item in result],
                         ['1', '7', '13', '2', '8', '14'])

    def test_valid_plan_deduplicates_and_preserves_original(self):
        plan = decompose_query('original', lambda p:
            '```json\n{"subqueries":["first question", "second question", "first question"]}\n```')
        self.assertEqual(plan.subqueries, ('first question','second question'))
        calls = []
        def retrieve(query):
            calls.append(query)
            return {'original':[node(1)],'first question':[node(1),node(2)],
                    'second question':[node(3)]}[query]
        result = merge_candidates('original',plan,retrieve)
        self.assertEqual(calls,['original','first question','second question'])
        self.assertEqual([n.node.node_id for n in result],['1','2','3'])

    def test_invalid_plans_fall_back(self):
        for raw in ['not json','[]','{"subqueries":"q"}',
                    '{"subqueries":[1,2]}','{"subqueries":["a","b","c","d"]}']:
            with self.subTest(raw=raw):
                plan=decompose_query('original',lambda p:raw)
                self.assertEqual(plan.status,'fallback')
                self.assertEqual(plan.subqueries,())

    def test_api_error_falls_back_without_exposing_exception_details(self):
        def fail(prompt):
            raise RuntimeError('private provider detail')
        plan=decompose_query('q',fail)
        self.assertEqual(plan.status,'fallback')
        self.assertNotIn('private',plan.warning)

    def test_original_and_duplicate_only_are_not_decomposition(self):
        plan=decompose_query('q', lambda p:'{"subqueries":["q","Q"]}')
        self.assertEqual(plan.status,'single')


class ComparisonTests(unittest.TestCase):
    def test_candidate_recall_exposes_reranking_loss(self):
        cases = [{'query': 'compare', 'relevant': [['a.pdf', '1'], ['a.pdf', '2']]}]
        def retrieve(context, query, plan):
            if plan.subqueries:
                return [node(1)], {'candidate_pages': [('a.pdf', '1'), ('a.pdf', '2')]}
            return [node(1)]
        rows = compare_retrieval(
            cases, lambda query: object(), retrieve, k=2,
            planner=lambda query: QueryPlan(('part one', 'part two'), 'decomposed'))
        self.assertEqual(rows[0]['after']['candidate_recall'], 1.0)
        self.assertEqual(rows[0]['after']['recall'], 0.5)
        self.assertIn('After candidate recall', render_comparison(rows, 2))

    def test_app_exports_comparison_without_calling_answer_generation(self):
        import app
        indexed = SimpleNamespace(node_id='1', metadata={
            'file_name': 'a.pdf', 'page_label': '1'})
        engine = Mock()
        engine.retrieve.return_value = [node(1)]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            uploads = folder / 'uploads'
            uploads.mkdir()
            (uploads / 'a.pdf').write_bytes(b'fixture')
            labels = folder / 'labels.json'
            labels.write_text(json.dumps({'cases': [{
                'query': 'What happened in 2017?', 'relevant': [['a.pdf', '1']]}]}))
            with patch.multiple(app, query_engine=engine, corpus_base_nodes=[indexed],
                                corpus_all_nodes=[], metadata_catalog={}, UPLOAD_DIR=uploads,
                                RUNTIME_DIR=folder, embed_model=Mock()), \
                 patch.object(app, 'extract_query_metadata', return_value={}), \
                 patch.object(app, 'select_nodes', return_value=([indexed], [])), \
                 patch.object(app, 'decompose_query', return_value=QueryPlan()) as planner:
                report, path = app.benchmark_decomposition(str(labels), k=3)
            self.assertIn('Before vs after query decomposition', report)
            self.assertTrue(Path(path).is_file())
            result = json.loads(Path(path).read_text(encoding='utf-8'))
            self.assertEqual(result['rows'][0]['before']['recall'], 1.0)
            self.assertEqual(result['rows'][0]['after']['recall'], 1.0)
            planner.assert_called_once_with('What happened in 2017?')

    def test_paired_scores_and_order_include_improvements_and_regressions(self):
        calls, planned, prepared = [], [], []
        cases=[{'query':q,'relevant':[['a.pdf','1'],['a.pdf','2']]}
               for q in ['improve','regress']]
        def prepare(q):
            context=object(); prepared.append(context); return context
        def plan(q):
            planned.append(q); return QueryPlan(('sub1','sub2'),'decomposed')
        def retrieve(context,q,p):
            calls.append((context,q,bool(p.subqueries)))
            good=(q=='improve') == bool(p.subqueries)
            return [node(1),node(2 if good else 3)]
        rows=compare_retrieval(cases,prepare,retrieve,k=2,planner=plan)
        self.assertEqual(planned,['improve','regress'])
        self.assertEqual([c[2] for c in calls],[False,True,True,False])
        self.assertIs(calls[0][0],calls[1][0])
        self.assertEqual(rows[0]['after']['recall']-rows[0]['before']['recall'],.5)
        self.assertEqual(rows[1]['after']['recall']-rows[1]['before']['recall'],-.5)
        report=render_comparison(rows,2)
        self.assertIn('+0.500',report); self.assertIn('-0.500',report)

    def test_no_matching_documents_skips_model_and_negative_scores(self):
        def unexpected(*args):
            self.fail('Planner/retriever must not run on empty filtered corpus')
        rows=compare_retrieval([{'query':'2099','relevant':[]}],lambda q:None,
                               unexpected,planner=unexpected)
        self.assertTrue(rows[0]['before']['negative_pass'])
        self.assertTrue(rows[0]['after']['negative_pass'])
        self.assertEqual(rows[0]['after']['plan']['status'],'skipped_no_matches')
        self.assertNotIn('precision',rows[0]['after'])

    def test_same_k_limits_recall_and_empty_results(self):
        rows=compare_retrieval([{'query':'q','relevant':[['a.pdf',str(i)] for i in range(1,5)]}],
            lambda q:True,lambda *args:[node(i) for i in range(1,5)],k=3,planner=lambda q:QueryPlan())
        self.assertEqual(rows[0]['before']['recall'],.75)
        self.assertEqual(rows[0]['after']['recall'],.75)
        self.assertIn('1/1 positive queries',render_comparison(rows,3))


if __name__ == '__main__':
    unittest.main()
