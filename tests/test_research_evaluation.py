"""Offline infrastructure tests, never experimental predictions."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import httpx
from research_statistics import (classification_metrics,ratio,recovery_metrics,cluster_interval,
                                  mcnemar_exact,cohen_kappa,describe)
from research_execution import RequestController,CheckpointRun,ResearchPause
from research_annotations import (export_claim_annotations,import_claim_annotations,inference_claim,
    blinded_sheets,import_human_reviews,validate_dataset,csv_write)
from research_adapters import classify_claim


def claim(gold,pred,doc='d1',status='complete',error=None):
    return dict(expected_label=gold,predicted_label=pred,annotation_status='approved',
                completion_status=status,error=error,source_document=doc,processing_seconds=.1)


def outcome(mode,accepted=True,eligible=True,repeat=1,document='d1'):
    return dict(mode=mode,pair_id=f'q-r{repeat}',question_id='q',repeat=repeat,source_document=document,
        completion_status='complete',accepted=accepted,error=None,initial_accepted=not eligible,
        initial_eligible_failure=eligible,correction_attempted=mode!='no_correction' and eligible,
        retrieval_calls=int(mode=='query_refinement'),generation_calls=int(mode=='query_refinement'),
        recovery_active_seconds=4. if mode=='query_refinement' else 2.,
        recovery_wall_seconds=6. if mode=='query_refinement' else 2.,
        accounted_active_seconds=7.,accounted_wall_seconds=9.,final_groundedness=1. if accepted else None)


class MetricTests(unittest.TestCase):
    def test_confusion_and_explicit_class_metrics(self):
        rows=[claim('supported','supported'),claim('supported','unsupported'),
              claim('unsupported','supported'),claim('unsupported','unsupported'),claim('contradicted','contradicted')]
        r=classification_metrics(rows)
        self.assertEqual(r['confusion_matrix'],[[1,1,0],[1,1,0],[0,0,1]])
        self.assertEqual(r['accuracy']['value'],.6)
        self.assertEqual(r['false_acceptance_rate']['numerator'],1)
        self.assertEqual(r['false_acceptance_rate']['denominator'],3)
        self.assertEqual(r['false_rejection_rate']['value'],.5)
        self.assertEqual(r['binary_unsafe']['tp'],2)
        self.assertAlmostEqual(r['macro_f1']['value'],2/3)
        self.assertAlmostEqual(r['weighted_f1']['value'],.6)

    def test_provisional_and_api_errors_are_not_correct_predictions(self):
        rows=[claim('supported','supported'),claim('supported',None,status='error',error={'type':'RateLimitError'})]
        rows[0]['annotation_status']='provisional'
        r=classification_metrics(rows)
        self.assertIsNone(r['accuracy']['value'])
        self.assertEqual(r['completion_rate']['value'],.5)
        self.assertEqual(r['error_rate']['value'],.5)

    def test_zero_denominators(self):
        self.assertIsNone(ratio(0,0)['value'])
        r=classification_metrics([])
        self.assertIsNone(r['macro_precision']['value'])
        self.assertIsNone(r['error_rate']['value'])

    def test_recovery_and_abstention(self):
        rows=[outcome(m,accepted=m!='no_correction') for m in ('no_correction','query_refinement','verdictai')]
        r=recovery_metrics(rows)
        self.assertEqual(r['verdictai']['failure_recovery_completed']['value'],1)
        self.assertEqual(r['no_correction']['failure_recovery_completed']['value'],0)
        self.assertEqual(r['paired_reductions']['retrieval']['percent'],100)
        self.assertEqual(r['paired_reductions']['active_latency']['percent'],50)
        rows[-1]['accepted']=False
        self.assertEqual(recovery_metrics(rows)['verdictai']['failure_recovery_completed']['value'],0)

    def test_incomplete_in_all_attempts_denominator(self):
        rows=[outcome('verdictai')];pending=outcome('verdictai',repeat=2)
        pending.update(completion_status='pending',accepted=None);rows.append(pending)
        r=recovery_metrics(rows)['verdictai']
        self.assertEqual(r['failure_recovery_completed']['value'],1)
        self.assertEqual(r['failure_recovery_all_attempts']['value'],.5)
        self.assertEqual(r['completion']['value'],.5)

    def test_negative_reductions(self):
        rows=[outcome('query_refinement'),outcome('verdictai')];rows[1]['recovery_active_seconds']=8.
        self.assertEqual(recovery_metrics(rows)['paired_reductions']['active_latency']['percent'],-100.)

    def test_clusters_reproducible_and_small_samples(self):
        rows=[dict(source_document='a',x=1),dict(source_document='a',x=1),dict(source_document='b',x=3)]
        stat=lambda rs:sum(r['x'] for r in rs)/len(rs)
        first=cluster_interval(rows,stat,samples=80)
        self.assertEqual(first,cluster_interval(rows,stat,samples=80))
        self.assertEqual(first['clusters'],2)
        self.assertIsNone(cluster_interval(rows[:1],stat)['lower'])

    def test_statistics(self):
        self.assertAlmostEqual(mcnemar_exact([(True,False)]*4)['p_value'],.125)
        self.assertEqual(cohen_kappa([(True,True),(False,False)])['kappa'],1.)
        self.assertIsNone(cohen_kappa([(True,True)])['kappa'])
        self.assertEqual(describe([1,3])['median'],2)
        self.assertIsNone(describe([1])['standard_deviation'])


class RuntimeTests(unittest.TestCase):
    def test_real_groq_wrapper_uses_instrumented_transport_and_zero_sdk_retries(self):
        import os
        from unittest.mock import patch
        requests=[]
        def send(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,json={'id':'offline-fixture','object':'chat.completion','created':0,
                'model':'openai/gpt-oss-20b','choices':[{'index':0,'finish_reason':'stop',
                    'message':{'role':'assistant','content':'{"ok":true}'}}],
                'usage':{'prompt_tokens':2,'completion_tokens':2,'total_tokens':4}})
        state={}
        c=RequestController(state,lambda:None,max_requests=1,delay=0,transport=httpx.MockTransport(send))
        with patch.dict(os.environ,{'GROQ_API_KEY':'offline-dummy-key','GROQ_MODEL':'openai/gpt-oss-20b'}),c.activate():
            self.assertEqual(c.llm('openai/gpt-oss-20b').max_retries,0)
            reply=c.complete('Review each answer claim.',json_mode=True,max_tokens=4096)
        self.assertEqual(json.loads(reply),{'ok':True})
        self.assertEqual(len(requests),1)
        self.assertEqual(requests[0]['model'],'openai/gpt-oss-20b')
        self.assertEqual(requests[0]['response_format'],{'type':'json_object'})
        self.assertNotIn('offline-dummy-key',json.dumps(state))

    def test_retry_after_telemetry_and_no_keys(self):
        clock=[0.]
        def sleep(seconds):clock[0]+=seconds
        replies=iter([httpx.Response(429,json={'error':{'message':'minute limit'}},headers={'retry-after':'3'}),
            httpx.Response(200,json={'choices':[],'usage':{'prompt_tokens':4,'completion_tokens':2,'total_tokens':6}})])
        state={}
        c=RequestController(state,lambda:None,max_requests=2,delay=0,retries=1,
            transport=httpx.MockTransport(lambda request:next(replies)),sleeper=sleep,clock=lambda:clock[0])
        with c.activate():
            r=c.client.post('https://example.invalid/chat',json={'model':'test'},headers={'Authorization':'Bearer private-test-key'})
        self.assertEqual(r.status_code,200);self.assertEqual(c.sent,2)
        self.assertGreaterEqual(c.wait_seconds,3)
        self.assertEqual(len(state['http_attempts']),2)
        self.assertNotIn('private-test-key',json.dumps(state))

    def test_daily_limit_without_wait(self):
        sleeper=Mock();state={}
        c=RequestController(state,lambda:None,max_requests=3,retries=2,delay=0,sleeper=sleeper,
            transport=httpx.MockTransport(lambda r:httpx.Response(429,json={'error':{'message':'requests per day (RPD) limit'}})))
        with c.activate(),self.assertRaises(ResearchPause):c.client.post('https://example.invalid/chat',json={})
        self.assertEqual(c.sent,1);sleeper.assert_not_called()

    def test_response_cache_does_not_spend_again(self):
        state={}
        for budget in (1,0):
            c=RequestController(state,lambda:None,max_requests=budget,delay=0,
                transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'value':1})))
            with c.activate():r=c.client.post('https://example.invalid/chat',json={'same':'input'})
            self.assertEqual(r.json(),{'value':1})
        self.assertEqual(len(state['http_attempts']),1)

    def test_checkpoint_skips_completed_and_rejects_changed_config(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json';callback=Mock(return_value={'ok':True})
            for resume in (False,True):
                run=CheckpointRun(path,'test','fingerprint',{},resume=resume)
                with run.invocation(max_requests=0,delay=0):run.task('case',callback)
            callback.assert_called_once()
            with self.assertRaises(ValueError):CheckpointRun(path,'test','changed',{},resume=True)

    def test_max_budget_before_network(self):
        c=RequestController({},lambda:None,max_requests=0,transport=httpx.MockTransport(Mock()))
        with c.activate(),self.assertRaises(ResearchPause):c.client.post('https://example.invalid/chat',json={})
        self.assertEqual(c.sent,0)

    def test_provider_reset_headers_are_respected(self):
        c=RequestController({},lambda:None)
        self.assertEqual(c.retry_after(httpx.Headers({'x-ratelimit-remaining-tokens':'0',
            'x-ratelimit-reset-tokens':'1m5s'})),65.)

    def test_stage_wall_active_and_wait_are_separate(self):
        clock=[0.]
        def sleep(seconds):clock[0]+=seconds
        replies=iter([429,200])
        def send(request):
            clock[0]+=1.
            code=next(replies)
            return httpx.Response(code,json={'ok':code==200},headers={'retry-after':'3'} if code==429 else {})
        with TemporaryDirectory() as directory:
            run=CheckpointRun(Path(directory)/'state.json','test','x',{})
            from unittest.mock import patch
            with patch('research_execution.time.perf_counter',side_effect=lambda:clock[0]), \
                 run.invocation(max_requests=2,delay=0,retries=1,transport=httpx.MockTransport(send),
                                sleeper=sleep,clock=lambda:clock[0]):
                result,cost=run.task('case',lambda:run.controller.client.post('https://example.invalid/chat',json={}).json())
            self.assertEqual(cost['wall_seconds'],5.)
            self.assertEqual(cost['waiting_seconds'],3.)
            self.assertEqual(cost['active_seconds'],2.)
            self.assertEqual(cost['failed_http_requests'],1)


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(claim_id='c001',question_id='q1',question='What did the court find?',
            claim_text='The notice was incomplete.',source_document='case.pdf',page_number=1,
            evidence_passages=[dict(text='The notice was incomplete.',source='case.pdf, page 1',page_number=1)],
            expected_label='supported',claim_category='finding',annotation_reason='PROVISIONAL_PRIVATE_REASON',
            annotation_status='provisional',document_hash='hash')

    def test_no_label_leak_and_no_extraction_in_primary(self):
        prompts=[]
        def complete(prompt):
            prompts.append(prompt)
            return json.dumps(dict(context_relevance=1,answer_relevance=1,context_sufficient=True,
                extraction_complete=True,feedback='ok',verdicts=[dict(id=1,status='supported',evidence_ids=[1],reason='Explicit.')]))
        r=classify_claim(complete,inference_claim(self.row))
        self.assertEqual(r['predicted_label'],'supported');self.assertEqual(len(prompts),1)
        for secret in ('expected_label','PROVISIONAL_PRIVATE_REASON','annotation_status','claim_category'):
            self.assertNotIn(secret,' '.join(prompts))

    def test_malformed_verdict_is_not_classified(self):
        with self.assertRaises(ValueError):
            classify_claim(lambda p:json.dumps(dict(context_sufficient=True,extraction_complete=True,
                feedback='x',verdicts=[])),inference_claim(self.row))

    def test_manual_annotation_requires_identity_and_attestation(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'labels.csv';dataset={'claims':[self.row]}
            export_claim_annotations(dataset,path)
            with path.open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
            records[0].update(decision='correct',corrected_label='unsupported',reviewer='human-one',attest_reviewed='true')
            csv_write(path,records)
            with self.assertRaises(ValueError):import_claim_annotations(dataset,path)
            r=import_claim_annotations(dataset,path,attest=True)
            self.assertEqual(r['claims'][0]['expected_label'],'unsupported')
            self.assertEqual(r['claims'][0]['annotation_status'],'approved')
            records[0]['claim_text']='changed';csv_write(path,records)
            with self.assertRaises(ValueError):import_claim_annotations(dataset,path,attest=True)

    def test_blinding_and_human_import(self):
        with TemporaryDirectory() as directory:
            rows=[dict(row_id='r1',mode='verdictai',completion_status='complete',error=None,question='Question?',
                initial_answer='bad draft',initial_evidence=[],final_answer='good answer',evidence=[],
                accepted=True,correction_attempted=True)]
            mapping=blinded_sheets(rows,directory);paths=[]
            for filename,reviewer in [('human_evaluation_sheet.csv','one'),('human_evaluation_sheet_reviewer2.csv','two')]:
                path=Path(directory)/filename
                with path.open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
                self.assertNotIn('mode',records[0]);self.assertNotIn('accepted',records[0])
                for item in records:
                    good=item['anonymized_answer']=='good answer'
                    for field in ('factual_correctness','evidence_support','completeness','relevance'):item[field]=str(good).lower()
                    item.update(appropriate_abstention='NA',reviewer=reviewer)
                csv_write(path,records);paths.append(path)
            r=import_human_reviews(rows,mapping,paths)
            self.assertEqual(r['metrics']['verdictai']['human_verified_recovery']['value'],1)
            self.assertEqual(r['agreement']['evidence_support']['kappa'],1)

    def test_candidates_balanced_provisional_and_source_validated(self):
        data=json.loads(Path('research_benchmarks/claim_verification_benchmark.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data['claims']),90)
        self.assertEqual([sum(r['expected_label']==v for r in data['claims'])
                          for v in ('supported','unsupported','contradicted')],[30,30,30])
        self.assertTrue(all(r['annotation_status']=='provisional' for r in data['claims']))
        validate_dataset(data)
        recovery=json.loads(Path('research_benchmarks/failure_recovery_benchmark.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(len(recovery['scenarios']),30)


if __name__=='__main__':unittest.main()
