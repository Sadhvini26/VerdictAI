"""Offline integration with real LlamaIndex postprocessing and the app callback."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')


class RetrievalIntegrationTests(unittest.TestCase):
    def test_planner_requests_json_mode_without_changing_other_agents(self):
        from query_agents import _complete
        from query_decomposition import decompose_query
        raw='{"subqueries":["first issue", "second issue"]}'
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-only'}), \
             patch('llama_index.llms.groq.Groq') as factory:
            factory.return_value.complete.return_value=SimpleNamespace(text=raw)
            plan=decompose_query('Compare the two issues')
            self.assertEqual(plan.status,'decomposed')
            self.assertEqual(factory.call_args.kwargs['additional_kwargs'],
                             {'response_format':{'type':'json_object'}})
            self.assertEqual(factory.call_args.kwargs['temperature'],0)
            self.assertEqual(factory.call_args.kwargs['max_tokens'],1024)
            _complete('ordinary agent prompt')
            self.assertEqual(factory.call_args.kwargs['additional_kwargs'],{})
            self.assertEqual(factory.call_args.kwargs['temperature'],0.2)

    def test_reranker_weights_loaded_once_with_independent_settings(self):
        import app
        from concurrent.futures import ThreadPoolExecutor
        from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
        template = SentenceTransformerRerank.model_construct(
            model='offline-test', top_n=1, keep_retrieval_score=False)
        template._model = object()
        with patch.object(app, '_reranker_template', None), \
             patch.object(app, 'model_source', return_value='cached-test') as source, \
             patch.object(app, 'SentenceTransformerRerank', return_value=template) as loader:
            with ThreadPoolExecutor(max_workers=4) as pool:
                processors = list(pool.map(app.get_reranker, [6, 12, 18, 24]))
            source.assert_called_once_with(app.RERANKER_MODEL)
            loader.assert_called_once_with(top_n=1, model='cached-test')
            self.assertEqual([p.top_n for p in processors], [6, 12, 18, 24])
            for processor in processors:
                self.assertIs(processor._model, template._model)
                self.assertIsNot(processor, template)
            processors[0].top_n = 99
            self.assertEqual(template.top_n, 1)
            self.assertEqual(processors[1].top_n, 12)
            expanded = processors[1].model_copy(update={'top_n': 100})
            self.assertIs(expanded._model, template._model)
            self.assertEqual(processors[1].top_n, 12)

    def test_failed_reranker_load_can_be_retried(self):
        import app
        from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
        template = SentenceTransformerRerank.model_construct(model='offline-test', top_n=1)
        with patch.object(app, '_reranker_template', None), \
             patch.object(app, 'check_checkpoint_memory'), \
             patch.object(app, 'SentenceTransformerRerank', side_effect=[OSError('load failed'), template]) as loader:
            with self.assertRaises(OSError):
                app.get_reranker(3)
            self.assertIsNone(app._reranker_template)
            self.assertEqual(app.get_reranker(6).top_n, 6)
            self.assertEqual(loader.call_count, 2)

    def test_reranking_page_selection_and_custom_benchmark(self):
        import app
        from llama_index.core.schema import TextNode, NodeWithScore, QueryBundle
        from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank

        nodes = [NodeWithScore(node=TextNode(
            text=f'evidence chunk {i}',
            metadata={'file_name': 'custom.pdf', 'page_label': page}))
            for i, page in enumerate(['1', '1', '2', '3'])]
        # Construct without loading an external model; exercise the real reranker.
        reranker = SentenceTransformerRerank.model_construct(
            model='offline-test', top_n=18, keep_retrieval_score=False)
        reranker._model = SimpleNamespace(predict=lambda pairs: [0.9, 0.8, 0.7, 0.6])
        selector = app.UniquePagePostprocessor(page_k=3)

        def retrieve(bundle):
            ranked = reranker.postprocess_nodes(nodes, query_bundle=bundle)
            return selector.postprocess_nodes(ranked, query_bundle=bundle)

        selected = retrieve(QueryBundle(query_str='evidence'))
        self.assertEqual([n.node.metadata['page_label'] for n in selected], ['1', '2', '3'])

        with TemporaryDirectory() as directory:
            benchmark = Path(directory) / 'labels.json'
            benchmark.write_text(json.dumps({'cases': [{
                'query': 'evidence',
                'relevant': [['custom.pdf', i] for i in [1, 2, 3]]
            }]}), encoding='utf-8')
            with patch.multiple(app, query_engine=SimpleNamespace(retrieve=retrieve),
                                corpus_base_nodes=[n.node for n in nodes],
                                corpus_all_nodes=[], metadata_catalog={}):
                report = app.benchmark_retrieval(str(benchmark), 3)
            self.assertIn('| unfiltered | 1.000 | 1.000 |', report)
            self.assertIn('| filtered | 1.000 | 1.000 |', report)
            self.assertIn('custom.pdf p.3', report)


if __name__ == '__main__':
    unittest.main()
