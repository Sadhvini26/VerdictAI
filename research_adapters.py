"""Evaluation adapters around the production reviewer, retrieval and diagnosis."""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path

from legal_review_agent import Evidence, LegalReview, ClaimVerdict, PremiseCorrection, evaluate_legal, review_claim_units
from diagnosis_latency import MeasuredEngine
from research_execution import ROOT, request_stage, record_operation


def evidence_objects(items):
    return tuple(Evidence(i+1,item['text'],item['source']) for i,item in enumerate(items))


def decode_review(data):
    if data is None:return None
    return LegalReview(tuple(ClaimVerdict(**{**c,'evidence_ids':tuple(c['evidence_ids'])}) for c in data['claims']),
        data['context_relevance'],data['answer_relevance'],data['context_sufficient'],data['feedback'],
        PremiseCorrection(**data['premise_correction']) if data.get('premise_correction') else None)


def assert_usable_review(review):
    if any(c.reason in {'The evaluator did not provide a complete, valid verdict.',
                        'The evaluator omitted this claim verdict.'} for c in review.claims):
        raise ValueError('Production review contained malformed/omitted verdicts; count as an evaluation error.')
    return review


def encode_nodes(nodes):
    from llama_index.core.storage.docstore.utils import doc_to_json
    return [{'node':doc_to_json(item.node),'score':float(item.score) if item.score is not None else None} for item in nodes]


def decode_nodes(items):
    from llama_index.core.storage.docstore.utils import json_to_doc
    from llama_index.core.schema import NodeWithScore
    return [NodeWithScore(node=json_to_doc(item['node']),score=item['score']) for item in items]


def classify_claim(complete, payload, mode='direct'):
    evidence=evidence_objects(payload['evidence'])
    if mode=='direct':
        review=review_claim_units(complete,payload['question'],payload['answer'],evidence,
                                  [payload['answer']],strict=True)
    elif mode=='end_to_end':
        review=evaluate_legal(complete,payload['question'],payload['answer'],evidence,strict=True)
    else:raise ValueError('Unknown claim experiment mode.')
    statuses={c.status for c in review.claims}
    predicted='contradicted' if 'contradicted' in statuses else 'unsupported' if 'unsupported' in statuses else 'supported'
    return {'predicted_label':predicted,'explanation':review.feedback or ' '.join(c.reason for c in review.claims),
            'assessment':asdict(review),'extracted_claim_count':len(review.claims),
            'aggregation':'Any contradicted unit => contradicted; otherwise any unsupported unit => unsupported; otherwise supported.'}


class TrackedEngine(MeasuredEngine):
    def retrieve(self,*args,**kwargs):
        record_operation('retrieval')
        return super().retrieve(*args,**kwargs)

    @property
    def retriever(self):
        wrapped=super().retriever
        class Raw:
            def retrieve(self,*args,**kwargs):
                record_operation('retrieval')
                return wrapped.retrieve(*args,**kwargs)
        return Raw()

    def synthesize(self,*args,**kwargs):
        record_operation('generation')
        with request_stage('answer_generation'):
            return super().synthesize(*args,**kwargs)


class RecoveryProduction:
    """No alternate diagnosis rules: Mode C calls _query_with_legal_review itself."""
    def __init__(self,application,controller,dataset):
        self.app,self.controller,self.dataset=application,controller,dataset
        actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in application.UPLOAD_DIR.glob('*.pdf')}
        expected={Path(d['path']).name:d['sha256'] for d in dataset['documents']}
        if actual!=expected or application.query_engine is None:
            raise ValueError('Index exactly the benchmark corpus with reviewed metadata first.')
        self.engines={}

    def prepare(self,question):
        app=self.app
        filters=app.extract_query_metadata(question,app.metadata_catalog)
        base,children=app.select_nodes(app.corpus_base_nodes,app.corpus_all_nodes,filters)
        if not base:return None,filters
        key=frozenset(n.node_id for n in base)
        if key not in self.engines:
            engine=app.query_engine if len(base)==len(app.corpus_base_nodes) else app.build_query_engine(base,children,app.embed_model,page_k=3)
            # Clone only orchestration. Reuse local retrieval/model weights, not global LLM state.
            engine=copy.copy(engine)
            engine._response_synthesizer=copy.copy(engine._response_synthesizer)
            template=engine._response_synthesizer._llm
            engine._response_synthesizer._llm=self.controller.llm(app.GROQ_MODEL,template=template)
            self.engines[key]=engine
        return TrackedEngine(self.engines[key]),filters

    def initialize(self,case,category,run,key,engine):
        app=self.app
        def retrieve():
            nodes=app.retrieve_with_plan(engine,case['question'],app.QueryPlan(),3) if engine else []
            if category=='controlled' and case.get('controlled_evidence_policy')=='first_retrieved_page':
                nodes=nodes[:1]
            return {'nodes':encode_nodes(nodes),'retrieval_calls':int(engine is not None)}
        found,_=run.task(key+':retrieve',retrieve)
        if found.get('error'):return {'error':found['error']}
        nodes=decode_nodes(found['nodes'])
        def context():
            if category=='controlled':
                return {'sufficient':bool(nodes),'reason':'Controlled post-generation input: draft injected; pre-generation gate bypass recorded.',
                        'experimental_gate_bypass':True}
            trace={}
            sufficient,reason=app.assess_context(case['question'],nodes,trace=trace)
            if 'unavailable' in reason.lower():raise ValueError('Context assessment unavailable.')
            return {'sufficient':sufficient,'reason':reason,'assessment':trace}
        gate,_=run.task(key+':context',context)
        if gate.get('error'):return {'error':gate['error']}
        def generate():
            if category=='controlled':return {'draft':case['controlled_initial_answer'],'generation_calls':0}
            if not gate['sufficient']:return {'draft':None,'generation_calls':0}
            draft=str(engine.synthesize(app.QueryBundle(query_str=case['question']),nodes)).strip()
            if not draft:raise ValueError('Empty initial answer.')
            return {'draft':draft,'generation_calls':1}
        generated,_=run.task(key+':generate',generate)
        if generated.get('error'):return {'error':generated['error']}
        evidence=app.evidence_from_nodes(nodes) if nodes else ()
        def review():
            if not generated['draft']:return {'review':None}
            return {'review':asdict(assert_usable_review(app.evaluate_legal(app._complete_json if hasattr(app,'_complete_json') else
                lambda prompt:app._complete(prompt,json_mode=True,max_tokens=4096),
                case['question'],generated['draft'],evidence)))}
        judged,_=run.task(key+':review',review)
        if judged.get('error'):return {'error':judged['error']}
        return {'nodes':found['nodes'],'sufficient':gate['sufficient'],'reason':gate['reason'],
            'draft':generated['draft'],'review':judged['review'],'evidence':[asdict(e) for e in evidence],
            'experimental_gate_bypass':gate.get('experimental_gate_bypass',False),
            'retrieval_calls':found['retrieval_calls'],'generation_calls':generated['generation_calls']}

    def recover(self,case,mode,initial,engine):
        app=self.app
        nodes=decode_nodes(initial['nodes']);review=decode_review(initial['review'])
        shared={**initial,'nodes':nodes}
        trace={}
        retrievals,generations=engine.retrieval_calls if engine else 0,engine.generation_calls if engine else 0
        needs=review is not None and app.diagnose(review,app.THRESHOLDS).action!='accept'
        if not initial['draft']:
            return dict(accepted=False,error=None,final_answer=None,assessments=[],
                        correction_attempted=False,retrieval_calls=0,generation_calls=0,diagnosis='initial_insufficient_context')
        if mode=='no_correction' or not needs or mode=='verdictai':
            app._query_with_legal_review(case['question'],engine,trace=trace,initial=shared,
                initial_review=review,allow_correction=mode=='verdictai')
        elif mode=='query_refinement':
            query=app.refine_query(case['question'],app.QualityScores(review.answer_relevance,
                review.context_relevance,review.groundedness))
            if not query.strip() or query.strip()==case['question']:
                trace=dict(accepted=False,error=None,final_answer=initial['draft'],assessments=[initial['review']],
                           evidence=initial['evidence'],diagnosis='refinement_unchanged')
            else:
                # Same production corrective candidate cutoff/evidence union as Mode C.
                updated,_=app._retrieve_additional(engine,query,nodes,page_k=6)
                sufficient,reason=app.assess_context(case['question'],updated)
                draft=str(engine.synthesize(app.QueryBundle(query_str=case['question']),updated)).strip() if sufficient else ''
                revised=dict(nodes=updated,sufficient=sufficient,reason=reason,draft=draft)
                app._query_with_legal_review(case['question'],engine,trace=trace,initial=revised,allow_correction=False)
        else:raise ValueError('Unknown recovery mode.')
        trace.update(correction_attempted=bool(needs and mode!='no_correction'),
                     retrieval_calls=(engine.retrieval_calls-retrievals) if engine else 0,
                     generation_calls=(engine.generation_calls-generations) if engine else 0)
        for assessment in trace.get('assessments',[]):
            try:assert_usable_review(decode_review(assessment))
            except ValueError:
                trace['error']={'type':'EvaluatorSchemaError','message':'Production verdict was malformed or omitted.'}
        return trace


def initialize_cli_corpus(application,dataset,folder,*,confirmed=False,metadata_file=None):
    if not confirmed:
        raise ValueError('Review source metadata first; pass --confirm-metadata-reviewed explicitly.')
    paths=[ROOT/d['path'] for d in dataset['documents']]
    reviewed,state,_,_=application.review_metadata(paths,False)
    if metadata_file is not None:reviewed=Path(metadata_file).read_text(encoding='utf-8-sig')
    application.RUNTIME_DIR=Path(folder)/'index_runtime'
    application.UPLOAD_DIR=application.RUNTIME_DIR/'uploads'
    status=application.process_pdf(paths,reviewed,state,True)
    if application.query_engine is None:raise ValueError(status)
