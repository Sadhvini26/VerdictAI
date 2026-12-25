"""Production adapter and shared-stage tests with controlled offline providers."""
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from failure_diagnosis import diagnose
from legal_review_agent import ClaimVerdict,LegalReview
from research_policy import QualityThresholds
from research_execution import CheckpointRun,RequestController
from research_adapters import RecoveryProduction,TrackedEngine
from failure_recovery_benchmark import run_comparison

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED','False')


class SharedRecoveryTests(unittest.TestCase):
    def test_shared_initial_once_and_completed_modes_not_repeated_on_resume(self):
        counts={'initial':0,'policies':0}
        rejected=LegalReview((ClaimVerdict(1,'Injected false claim.','unsupported',(),'No support.'),),1,1,True,'')
        class Backend:
            def __init__(self,*args):pass
            def prepare(self,q):return None,{}
            def initialize(self,case,category,run,key,engine):
                counts['initial']+=1
                return dict(nodes=[],sufficient=True,reason='fixture',draft='Injected false claim.',
                            review=asdict(rejected),evidence=[],experimental_gate_bypass=True)
            def recover(self,case,mode,initial,engine):
                counts['policies']+=1
                return dict(accepted=mode!='no_correction',final_answer='Fixed.' if mode!='no_correction' else initial['draft'],
                            assessments=[asdict(rejected)],correction_attempted=mode!='no_correction',error=None)
        application=SimpleNamespace(diagnose=diagnose,THRESHOLDS=QualityThresholds())
        with TemporaryDirectory() as directory,patch('failure_recovery_benchmark.export_recovery',return_value={'offline_fixture':True}):
            for resume in (False,True):
                run_comparison(output=directory,limit=1,live=True,resume=resume,application=application,backend_factory=Backend,max_requests=0)
            checkpoint=json.loads((Path(directory)/'checkpoint.json').read_text())
            self.assertEqual(counts,{'initial':1,'policies':3})
            self.assertEqual(checkpoint['http_attempts'],[])
            self.assertEqual(checkpoint['category'],'controlled')
            with self.assertRaises(ValueError):
                run_comparison(output=directory,limit=1,live=False,resume=True,category='natural')

    def test_controlled_injection_uses_actual_reviewer_without_initial_generation(self):
        import app
        from llama_index.core.schema import TextNode,NodeWithScore
        good='The notice was incomplete.';bad='The notice was complete.'
        engine=Mock();engine.retrieve.return_value=[NodeWithScore(node=TextNode(text=good,
            metadata={'file_name':'case.pdf','page_label':'1'}))]
        backend=object.__new__(RecoveryProduction);backend.app=app
        case={'question':'What did the court find?','controlled_initial_answer':bad,'controlled_evidence_policy':'retrieved'}
        replies=[{'claims':[bad]},dict(context_relevance=1,answer_relevance=1,context_sufficient=True,
            extraction_complete=True,feedback='Contradicted.',verdicts=[dict(id=1,status='contradicted',evidence_ids=[1],reason='Opposite finding.')])]
        with TemporaryDirectory() as directory,patch.object(app,'_complete',side_effect=[json.dumps(v) for v in replies]), \
             patch.object(app,'assess_context') as context:
            run=CheckpointRun(Path(directory)/'state.json','test','test',{})
            with run.invocation(max_requests=0):initial=backend.initialize(case,'controlled',run,'s1:initial',TrackedEngine(engine))
            self.assertEqual(initial['draft'],bad)
            self.assertEqual(initial['review']['claims'][0]['status'],'contradicted')
            self.assertTrue(initial['experimental_gate_bypass'])
            engine.synthesize.assert_not_called();context.assert_not_called()

    def test_both_correction_policies_use_production_filtered_retrieval_budget(self):
        import app
        from llama_index.core.schema import TextNode,NodeWithScore
        from research_adapters import encode_nodes
        good='The notice was incomplete.'
        nodes=[NodeWithScore(node=TextNode(text=good,metadata={'file_name':'case.pdf','page_label':'1'}))]
        first=LegalReview((ClaimVerdict(1,'False.','unsupported',(),'Absent.'),),.1,.8,False,'Missing evidence.')
        final=LegalReview((ClaimVerdict(1,good,'supported',(1,),'Explicit.'),),1,1,True,'')
        initial=dict(nodes=encode_nodes(nodes),draft='False.',review=asdict(first),sufficient=True,reason='Injected.',
                     evidence=[dict(id=1,source='case.pdf, page 1',text=good)])
        raw=Mock();raw.synthesize.return_value=good
        engine=TrackedEngine(raw);backend=object.__new__(RecoveryProduction);backend.app=app
        with patch.object(app,'refine_query',return_value='focused search'), \
             patch.object(app,'_retrieve_additional',return_value=(nodes,1)) as search, \
             patch.object(app,'assess_context',return_value=(True,'Sufficient.')), \
             patch.object(app,'evaluate_legal',return_value=final), \
             patch.object(app,'_complete',return_value=json.dumps({'excerpts':[{'passage':1,'quote':good}]})):
            baseline=backend.recover({'question':'Finding?'},'query_refinement',initial,engine)
            adaptive=backend.recover({'question':'Finding?'},'verdictai',initial,engine)
        self.assertEqual(search.call_count,2)
        self.assertEqual(search.call_args_list[0].kwargs['page_k'],6)
        self.assertTrue(baseline['accepted'] and adaptive['accepted'])
        self.assertEqual(baseline['generation_calls'],1)
        self.assertEqual(adaptive['generation_calls'],0)

    def test_ui_research_tab_keeps_original_ask_endpoint(self):
        import app
        config=app.demo.get_config_file()
        labels=[c['props'].get('label') for c in config['components'] if c['type']=='tabitem']
        self.assertIn('Application',labels);self.assertIn('Research Evaluation',labels)
        self.assertTrue(any(dep.get('api_name')=='query_model' for dep in config['dependencies']))


if __name__=='__main__':unittest.main()
