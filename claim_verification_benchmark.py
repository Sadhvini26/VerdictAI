"""CLI and UI API for direct claim classification and separate end-to-end review."""
import argparse
import json
from pathlib import Path

from research_adapters import classify_claim
from research_annotations import (validate_dataset, inference_claim, inference_dataset,
    export_claim_annotations, import_claim_annotations)
from research_execution import (ROOT, CheckpointRun, configured_settings, digest, metadata, read_json, write_json)
from research_reporting import export_claims

DEFAULT_BENCHMARK=ROOT/'research_benchmarks/claim_verification_benchmark.json'


def selected_cases(dataset,start=1,limit=1,approved_only=False,ids=None):
    candidates=[r for r in dataset['claims'] if r.get('annotation_status')!='rejected'
                and (not approved_only or r.get('annotation_status')=='approved')]
    if ids is not None:
        candidates={r['claim_id']:r for r in candidates}
        if any(key not in candidates for key in ids):raise ValueError('Selected benchmark cases changed or were rejected.')
        return [candidates[key] for key in ids]
    if start<1 or limit<1:raise ValueError('Start and limit must be positive.')
    result=candidates[start-1:start-1+limit]
    if not result:raise ValueError('No selected claims; check range/annotation status.')
    return result


def run_evaluation(benchmark=DEFAULT_BENCHMARK,output=ROOT/'.runtime/research/claims-pilot',*,
        mode='direct',start=1,limit=1,approved_only=False,live=False,resume=False,
        max_requests=5,delay=2.,retries=2,max_wait=60.,seed=20261224,progress=None):
    dataset=validate_dataset(read_json(benchmark));folder=Path(output)
    settings=configured_settings();meta=metadata(dataset,settings,seed)
    old=read_json(folder/'checkpoint.json') if resume else None
    cases=selected_cases(dataset,start,limit,approved_only,old['selected_ids'] if old else None)
    fingerprint=digest({'dataset':inference_dataset(dataset),'mode':mode,'settings':settings,
                        'source':meta['source_hashes'],'software':meta['software'],
                        'selected_ids':[c['claim_id'] for c in cases]})
    run=CheckpointRun(folder/'checkpoint.json','claim_verification_'+mode,fingerprint,meta,resume=resume)
    run.state['selected_ids']=[c['claim_id'] for c in cases]
    run.state['mode']=mode
    run.state['inference_dataset_hash']=digest(inference_dataset(dataset))
    if not live:
        run.state['status']='dry_run'
        run.save()
    else:
        import os
        if not os.getenv('GROQ_API_KEY'):raise ValueError('Configure the existing Groq key locally before a live pilot.')
        with run.invocation(max_requests=max_requests,delay=delay,retries=retries,max_wait=max_wait,seed=seed):
            for i,case in enumerate(cases):
                payload=inference_claim(case)
                if mode=='direct':payload['answer']=case['claim_text']
                run.task(case['claim_id'],lambda p=payload:classify_claim(
                    lambda prompt:run.controller.complete(prompt,json_mode=True,max_tokens=4096),p,mode))
                if progress:progress((i+1,len(cases)),desc='Claim cases processed')
            run.state['status']='complete_with_errors' if any(v['status']=='failed' for v in run.state['tasks'].values()) else 'complete'
    rows=claim_rows(dataset,run.state)
    summary=export_claims(rows,folder,run.state['metadata'],mode=mode,state=run.state)
    return summary,folder/'claim_verification_report.md'


def claim_rows(dataset,state):
    rows=[];by_id={r['claim_id']:r for r in dataset['claims']}
    for key in state['selected_ids']:
        case=by_id[key];task=state['tasks'].get(key,{})
        prediction=task.get('result') or {};error=prediction.get('error')
        if not error and task.get('status')=='pending' and task.get('attempts'):
            error=task['attempts'][-1].get('error')
        complete=task.get('status')=='complete' and not error
        status='complete' if complete else 'error' if task.get('status')=='failed' else 'incomplete' if error else 'pending'
        predicted=prediction.get('predicted_label') if complete else None
        approved=case['annotation_status']=='approved'
        rows.append({'claim_id':key,'question_id':case['question_id'],'question':case['question'],
            'claim_text':case['claim_text'],'answer_text':case.get('answer_text',case['claim_text']),
            'source_document':case['source_document'],'evidence':case['evidence_passages'],
            'document_hash':case['document_hash'],'claim_category':case['claim_category'],
            'expected_label':case['expected_label'],'annotation_status':case['annotation_status'],
            'annotation_reason':case['annotation_reason'],'human_annotation':case.get('human_annotation'),
            'predicted_label':predicted,'correct':predicted==case['expected_label'] if approved and complete else None,
            'completion_status':status,'explanation':prediction.get('explanation'),
            'assessment':prediction.get('assessment'),'processing_seconds':task.get('cost',{}).get('active_seconds'),
            'wall_seconds':task.get('cost',{}).get('wall_seconds'),
            'waiting_seconds':task.get('cost',{}).get('waiting_seconds'),
            'http_requests':task.get('cost',{}).get('http_requests',0),'error':error})
        rows[-1]['token_usage_when_returned']=task.get('cost',{}).get('token_usage')
    return rows


def rescore(benchmark,output):
    dataset=validate_dataset(read_json(benchmark));folder=Path(output);state=read_json(folder/'checkpoint.json')
    if digest(inference_dataset(dataset))!=state['inference_dataset_hash']:
        raise ValueError('Cannot rescore changed inference content; only human annotation changes are allowed.')
    return export_claims(claim_rows(dataset,state),folder,state['metadata'],mode=state['mode'],state=state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--benchmark',default=str(DEFAULT_BENCHMARK))
    run.add_argument('--output',required=True);run.add_argument('--mode',choices=['direct','end_to_end'],default='direct')
    run.add_argument('--start',type=int,default=1);run.add_argument('--limit',type=int,default=1)
    run.add_argument('--approved-only',action='store_true');run.add_argument('--live',action='store_true')
    run.add_argument('--dry-run',action='store_true');run.add_argument('--resume',action='store_true')
    run.add_argument('--max-requests',type=int,default=5);run.add_argument('--delay',type=float,default=2.)
    run.add_argument('--retries',type=int,default=2);run.add_argument('--max-wait',type=float,default=60.)
    annotate=sub.add_parser('annotate');annotate.add_argument('--benchmark',default=str(DEFAULT_BENCHMARK))
    annotate.add_argument('--sheet');annotate.add_argument('--output',required=True)
    annotate.add_argument('--attest-human-reviewed',action='store_true')
    score=sub.add_parser('score');score.add_argument('--benchmark',required=True);score.add_argument('--output',required=True)
    args=vars(parser.parse_args());command=args.pop('command')
    if command=='run':
        dry=args.pop('dry_run')
        if dry and args['live']:parser.error('Choose either --live or --dry-run.')
        summary,report=run_evaluation(**args)
        print(json.dumps({'quality_status':summary['quality_status'],'report':str(report)},indent=2))
    elif command=='annotate':
        dataset=read_json(args['benchmark'])
        if args['sheet']:
            dataset=import_claim_annotations(dataset,args['sheet'],attest=args['attest_human_reviewed'])
            write_json(args['output'],dataset)
        else:export_claim_annotations(dataset,args['output'])
        print('Annotation artifact written. No inference calls.')
    else:
        summary=rescore(**args);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
