import unittest
from types import SimpleNamespace as Node
from metadata_filter import (load_metadata_catalog, extract_query_metadata,
    filter_nodes, select_nodes, parse_explicit_filters, attach_metadata)

class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_metadata_catalog()
        self.base = [Node(node_id=k, metadata=v) for k,v in self.catalog.items()]
        self.children = [Node(index_id=n.node_id, node_id=n.node_id+'-child') for n in self.base]
    def matched(self, query):
        return [n.node_id for n in filter_nodes(self.base, extract_query_metadata(query, self.catalog))]
    def test_privacy(self):
        self.assertEqual(len(self.matched('privacy')), 2)
    def test_court_year(self):
        self.assertEqual(len(self.matched('Supreme Court 2022')), 2)
    def test_combined(self):
        self.assertEqual(self.matched('privacy Supreme Court 2017 India'), ['privacy_2017.pdf'])
    def test_case(self):
        self.assertEqual(self.matched('DEMO-UK-005'), ['employment_2023.pdf'])
        self.assertNotIn('year', extract_query_metadata('SAMPLE-2026-001', self.catalog))
    def test_none(self):
        self.assertEqual(self.matched('judgments from 2099'), [])
    def test_unfiltered(self):
        self.assertEqual(len(self.matched('What happened?')), 5)
    def test_children(self):
        base, children = select_nodes(self.base, self.children, {'year':2017})
        self.assertEqual(len(base), 1)
        self.assertEqual(children[0].index_id, base[0].node_id)
    def test_explicit_unknown(self):
        self.assertEqual(filter_nodes(self.base, parse_explicit_filters('{"court":"Unknown Court"}')), [])
    def test_attach(self):
        doc = Node(metadata={'file_name':'privacy_2017.pdf','page_label':'2'}, excluded_embed_metadata_keys=[], excluded_llm_metadata_keys=[])
        attach_metadata([doc],self.catalog)
        self.assertEqual(doc.metadata['page_label'],'2')
        self.assertEqual(doc.metadata['year'],2017)
        self.assertIn('year',doc.excluded_embed_metadata_keys)
    def test_invalid(self):
        with self.assertRaises(ValueError): parse_explicit_filters('{"foo": 2}')

if __name__ == '__main__': unittest.main()
