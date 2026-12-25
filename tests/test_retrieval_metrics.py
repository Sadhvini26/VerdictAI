import unittest
from types import SimpleNamespace
from retrieval_metrics import score_pages, page_ids, run_benchmark, render_report, load_benchmark
from retrieval_metrics import unique_page_nodes, validate_corpus

class MetricsTests(unittest.TestCase):
    def test_partial(self):
        r=score_pages([('a','1'),('a','2'),('b','1')],[('a','1'),('a','2'),('a','3'),('a','4')])
        self.assertAlmostEqual(r['precision'],2/3); self.assertEqual(r['recall'],.5)
        self.assertAlmostEqual(r['f1'],4/7)
    def test_duplicate(self):
        r=score_pages([('a','1')]*3,[('a','1')]); self.assertEqual(r['tp'],1); self.assertEqual(r['precision'],1/3)
        self.assertEqual(r['returned_precision'],1)
    def test_rank(self):
        self.assertEqual(score_pages([('b','1'),('a','1')],[('a','1')])['rr'],.5)
    def test_empty(self):
        self.assertEqual(score_pages([], [('a','1')])['recall'],0)
    def test_negative(self):
        self.assertTrue(score_pages([],[])['negative_pass']); self.assertFalse(score_pages([('a','1')],[])['negative_pass'])
    def test_cutoff(self):
        self.assertEqual(score_pages([('b','1'),('b','2'),('b','3'),('a','1')],[('a','1')])['hit'],0)
    def test_pages(self):
        n=SimpleNamespace(metadata={'file_name':'a.pdf','page_label':'2'})
        self.assertEqual(page_ids([SimpleNamespace(node=n),n]), [('a.pdf','2')])
    def test_missing_metadata(self):
        with self.assertRaises(ValueError): page_ids([SimpleNamespace(metadata={})])
    def test_benchmark(self):
        cases=load_benchmark()['cases']; rows=run_benchmark(cases,lambda q,f: [])
        self.assertEqual(len(rows),14); self.assertIn('MRR@k',render_report(rows))

    def test_unique_pages_fill_slots_after_duplicate_chunks(self):
        nodes = [SimpleNamespace(metadata={'file_name':'a.pdf','page_label':p})
                 for p in ['1', '1', '2', '3']]
        selected = unique_page_nodes(nodes, 3)
        self.assertEqual(selected, [nodes[0], nodes[2], nodes[3]])
        rows = run_benchmark([{'query':'q', 'relevant':[['a.pdf',1],['a.pdf',2],['a.pdf',3]]}],
                             lambda q,f: selected)
        self.assertEqual(rows[0]['precision'], 1)
        self.assertEqual(rows[0]['recall'], 1)

    def test_invalid_k(self):
        for k in [0, -1, 1.5, True, '3']:
            with self.subTest(k=k), self.assertRaises(ValueError):
                score_pages([], [], k)

    def test_numeric_labels_and_zero(self):
        node = SimpleNamespace(metadata={'file_name':'a.pdf', 'page_number':0})
        self.assertEqual(page_ids([node]), [('a.pdf','0')])
        self.assertEqual(score_pages([('a.pdf','1')], [('a.pdf',1)], 1)['recall'], 1)

    def test_custom_corpus_arbitrary_pages(self):
        nodes = [SimpleNamespace(metadata={'file_name':'custom.pdf','page_label':'12'})]
        validate_corpus('.', nodes, {'cases':[{'query':'q','relevant':[['custom.pdf',12]]}]})
        validate_corpus('.', nodes, {'cases':[{'query':'negative','relevant':[]}]})
        with self.assertRaisesRegex(ValueError, 'not indexed'):
            validate_corpus('.', nodes, {'cases':[{'query':'q','relevant':[['custom.pdf',13]]}]})

    def test_malformed_benchmark_rejected(self):
        nodes = [SimpleNamespace(metadata={'file_name':'a.pdf','page_label':'1'})]
        for data in [[], {}, {'cases':[]}, {'cases':[{'query':'','relevant':[]}]},
                     {'cases':[{'query':'q','relevant':None}]},
                     {'cases':[{'query':'q','relevant':['a.pdf']}] }]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_corpus('.', nodes, data)

    def test_full_recall_with_fewer_than_k_pages(self):
        r = score_pages([('a',1),('a',2)], [('a',1),('a',2)], 3)
        self.assertEqual(r['recall'], 1)
        self.assertEqual(r['returned_precision'], 1)
        self.assertAlmostEqual(r['precision'], 2/3)

if __name__=='__main__': unittest.main()
