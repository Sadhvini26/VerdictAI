"""Resumable shared-draft three-mode evaluation of production recovery behavior."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from research_adapters import RecoveryProduction, decode_review, initialize_cli_corpus
from research_annotations import (inference_dataset, validate_dataset, import_human_reviews,
    export_recovery_annotations, import_recovery_annotations)
from research_execution import (ROOT, CheckpointRun, configured_settings, digest, metadata,
    read_json, write_json)
from research_reporting import export_recovery
from research_statistics import RECOVERY_MODES

DEFAULT_BENCHMARK=ROOT/'research_benchmarks/failure_recovery_benchmark.json'


def sum_costs(state,prefix):
    costs=[v['cost'] for k,v in state['tasks'].items() if k.startswith(prefix)]
    return {name:sum(c.get(name,0) for c in costs) for name in
        ('wall_seconds','waiting_seconds','active_seconds','http_requests','evaluation_requests','failed_http_requests')}


def recovery_rows(dataset,state):
    cases={r['scenario_id']:r for r in dataset['scenarios']};rows=[]
    for pair in state['pairs']:
        case=cases[pair['scenario_id']];key=pair['pair_id'];prefix=key+':initial:'
        init=state.get('shared_initial',{}).get(key,{})
        shared=sum_costs(state,prefix)
        initial_review=decode_review(init.get('review'))
        initial_accepted=init.get('accepted')
        eligible=bool(init.get('draft')) and initial_accepted is False and not init.get('error')
        for mode in RECOVERY_MODES:
            task_key=key+':'+mode
            task=state['tasks'].get(task_key,{})
            outcome=task.get('result') or {}
            cost=task.get('cost',{})
            error=outcome.get('error') or init.get('error')
            if not error and task.get('attempts') and task['status']=='pending':
                error=task['attempts'][-1].get('error')
            done=task.get('status')=='complete' and not error
            accepted=outcome.get('accepted') if done else None
            final=outcome.get('final_answer')
            last=(outcome.get('assessments') or [None])[-1]
            review=decode_review(last)
            events=[e for e in state.get('operation_events',[]) if e['scope']==task_key]
            rows.append({'row_id':task_key,'pair_id':key,'scenario_id':case['scenario_id'],
                'question_id':case['question_id'],'repeat':pair['repeat'],'experiment_category':state['category'],
                'question':case['question'],'source_document':case['source_document'],
                'candidate_failure_category':case['candidate_failure_category'],
                'benchmark_annotation_status':case['annotation_status'],'expected_disposition':case['expected_disposition'],
                'mode':mode,'completion_status':'complete' if done else 'error' if error else 'pending',
                'initial_answer':init.get('draft'),'initial_evidence':init.get('evidence',[]),
                'initial_assessment':init.get('review'),'initial_accepted':initial_accepted,
                'initial_eligible_failure':eligible if init else None,
                'initial_groundedness':initial_review.groundedness if initial_review and initial_review.claims else None,
                'initial_draft_hash':digest(init.get('draft')),'initial_evidence_hash':digest(init.get('evidence',[])),
                'accepted':accepted,'final_answer':final,'evidence':outcome.get('evidence',init.get('evidence',[])),
                'final_assessment':last,'final_groundedness':review.groundedness if accepted and final and review else None,
                'final_draft_groundedness':review.groundedness if final and review else None,
                'unsupported':sum(c.status=='unsupported' for c in review.claims) if review and final else None,
                'contradicted':sum(c.status=='contradicted' for c in review.claims) if review and final else None,
                'correction_attempted':outcome.get('correction_attempted'),
                'retrieval_calls':sum(e['kind']=='retrieval' for e in events),
                'generation_calls':sum(e['kind']=='generation' for e in events),
                'evaluation_requests':cost.get('evaluation_requests',0),
                'recovery_active_seconds':cost.get('active_seconds') if task else None,
                'recovery_wall_seconds':cost.get('wall_seconds') if task else None,
                'recovery_waiting_seconds':cost.get('waiting_seconds',0),
                'accounted_active_seconds':shared['active_seconds']+cost.get('active_seconds',0) if task else None,
                'accounted_wall_seconds':shared['wall_seconds']+cost.get('wall_seconds',0) if task else None,
                'shared_cost':shared,'recovery_cost':cost,
                'diagnosis':outcome.get('diagnosis'),'repairs':outcome.get('repairs',[]),
                'actions':outcome.get('actions',[]),'error':error,
                'experimental_gate_bypass':init.get('experimental_gate_bypass',False)})
    return rows


def run_comparison(benchmark=DEFAULT_BENCHMARK,output=ROOT/'.runtime/research/recovery-pilot',*,
        category='controlled',start=1,limit=1,repeats=1,live=False,resume=False,max_requests=10,
        delay=2.,retries=2,max_wait=60.,seed=20261224,application=None,
        confirm_metadata_reviewed=False,metadata_file=None,progress=None,backend_factory=RecoveryProduction):
    if category not in {'controlled','natural'} or type(repeats) is not int or not 1<=repeats<=3:
        raise ValueError('Select natural/controlled and one to three repeats.')
    dataset=validate_dataset(read_json(benchmark));settings=configured_settings()
    settings.update(initial_page_k=3,corrective_unique_page_k=6,maximum_final_evidence_pages=9,
                    max_correction_opportunities=1,decomposition=False)
    meta=metadata(dataset,settings,seed);folder=Path(output)
    old=read_json(folder/'checkpoint.json') if resume else None
    cases=[r for r in dataset['scenarios'] if r['annotation_status']!='rejected']
    if old:
        ids=old['selected_ids'];by_id={r['scenario_id']:r for r in cases}
        if any(key not in by_id for key in ids):raise ValueError('Selected cases changed.')
        cases=[by_id[key] for key in ids]
        if old['repeats']!=repeats:raise ValueError('Repeat count changed.')
    else:
        if start<1 or limit<1:raise ValueError('Use positive start/limit.')
        cases=cases[start-1:start-1+limit]
    if not cases:raise ValueError('No selected recovery scenarios.')
    fingerprint=digest({'dataset':inference_dataset(dataset),'category':category,'settings':settings,
        'source':meta['source_hashes'],'software':meta['software'],'repeats':repeats,
        'selected_ids':[c['scenario_id'] for c in cases]})
    run=CheckpointRun(folder/'checkpoint.json','failure_recovery_'+category,fingerprint,meta,resume=resume)
    run.state.update(selected_ids=[c['scenario_id'] for c in cases],repeats=repeats,category=category,
        inference_dataset_hash=digest(inference_dataset(dataset)))
    run.state['pairs']=[{'scenario_id':c['scenario_id'],'pair_id':c['scenario_id']+f'-r{r+1}',
                        'repeat':r+1} for c in cases for r in range(repeats)]
    run.state.setdefault('shared_initial',{})
    if not live:
        run.state['status']='dry_run';run.save()
    else:
        import os
        if not os.getenv('GROQ_API_KEY'):raise ValueError('Configure Groq locally.')
        if application is None:
            import app as application
            initialize_cli_corpus(application,dataset,folder,confirmed=confirm_metadata_reviewed,metadata_file=metadata_file)
        with run.invocation(max_requests=max_requests,delay=delay,retries=retries,max_wait=max_wait,seed=seed):
            backend=backend_factory(application,run.controller,dataset)
            for index,pair in enumerate(run.state['pairs']):
                case=next(c for c in cases if c['scenario_id']==pair['scenario_id']);key=pair['pair_id']
                if all(run.state['tasks'].get(key+':'+m,{}).get('status') in {'complete','failed'} for m in RECOVERY_MODES):
                    continue
                engine,filters=backend.prepare(case['question'])
                initial=run.state['shared_initial'].get(key)
                if initial is None:
                    initial=backend.initialize(case,category,run,key+':initial',engine)
                    if not initial.get('error'):
                        review=decode_review(initial.get('review'))
                        initial['accepted']=application.diagnose(review,application.THRESHOLDS).action=='accept' if review else False
                    initial['filters']=filters
                    run.state['shared_initial'][key]=initial;run.save()
                order=('query_refinement','verdictai') if index%2==0 else ('verdictai','query_refinement')
                for mode in ('no_correction',*order):
                    def execute(m=mode):
                        if initial.get('error'):return {'accepted':False,'error':initial['error']}
                        return backend.recover(case,m,initial,engine)
                    run.task(key+':'+mode,execute)
                if progress:progress((index+1,len(run.state['pairs'])),desc='Recovery scenarios processed')
            failed=any(t.get('result',{}).get('error') for t in run.state['tasks'].values())
            run.state['status']='complete_with_errors' if failed else 'complete'
    rows=recovery_rows(dataset,run.state)
    summary=export_recovery(rows,folder,run.state['metadata'],category,state=run.state)
    return summary,folder/'failure_recovery_report.md'


def human_score(output,sheets):
    folder=Path(output);data=read_json(folder/'failure_recovery_results.json')
    mapping=read_json(folder/'human_evaluation_mapping_PRIVATE.json')
    result=import_human_reviews(data['rows'],mapping,sheets)
    write_json(folder/'human_verified_recovery_summary.json',result)
    report=folder/'failure_recovery_report.md'
    text=report.read_text(encoding='utf-8').split('\n## Imported independent human review')[0]
    text+='\n## Imported independent human review\n\n'+json.dumps(result,indent=2)+'\n'
    report.write_text(text,encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--benchmark',default=str(DEFAULT_BENCHMARK));run.add_argument('--output',required=True)
    run.add_argument('--category',choices=['natural','controlled'],default='controlled')
    run.add_argument('--start',type=int,default=1);run.add_argument('--limit',type=int,default=1);run.add_argument('--repeats',type=int,default=1)
    run.add_argument('--live',action='store_true');run.add_argument('--dry-run',action='store_true');run.add_argument('--resume',action='store_true')
    run.add_argument('--max-requests',type=int,default=10);run.add_argument('--delay',type=float,default=2.)
    run.add_argument('--retries',type=int,default=2);run.add_argument('--max-wait',type=float,default=60.)
    run.add_argument('--confirm-metadata-reviewed',action='store_true');run.add_argument('--metadata-file')
    annotate=sub.add_parser('annotate');annotate.add_argument('--benchmark',default=str(DEFAULT_BENCHMARK));annotate.add_argument('--sheet')
    annotate.add_argument('--output',required=True);annotate.add_argument('--attest-human-reviewed',action='store_true')
    human=sub.add_parser('human-score');human.add_argument('--output',required=True);human.add_argument('--sheets',nargs='+',required=True)
    args=vars(parser.parse_args());command=args.pop('command')
    if command=='run':
        dry=args.pop('dry_run')
        if dry and args['live']:parser.error('Choose --dry-run or --live.')
        summary,report=run_comparison(**args);print(json.dumps({'report':str(report),'category':args['category']}))
    elif command=='annotate':
        dataset=read_json(args['benchmark'])
        if args['sheet']:write_json(args['output'],import_recovery_annotations(dataset,args['sheet'],attest=args['attest_human_reviewed']))
        else:export_recovery_annotations(dataset,args['output'])
    else:print(json.dumps(human_score(**args),indent=2))


if __name__=='__main__':main()
