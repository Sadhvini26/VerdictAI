"""Benchmark integrity, explicit human approvals, and blinded answer reviews."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from research_execution import ROOT, digest, read_json, write_json
from research_statistics import LABELS, cohen_kappa, ratio


def csv_write(path, rows, fields=None):
    rows=list(rows)
    fields=fields or (list(rows[0]) if rows else [])
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v
                             for k,v in row.items()})


def inference_claim(row):
    return {'question':row['question'],'answer':row.get('answer_text',row['claim_text']),
            'evidence':[{'id':i+1,'source':e['source'],'text':e['text']}
                        for i,e in enumerate(row['evidence_passages'])]}


def inference_dataset(dataset):
    if dataset['kind']=='claim_verification':
        content=[{'id':r['claim_id'],**inference_claim(r)} for r in dataset['claims']]
    else:
        content=[{k:r.get(k) for k in ('scenario_id','question_id','question','source_document',
                 'controlled_initial_answer','controlled_evidence_policy')} for r in dataset['scenarios']]
    return {'version':dataset['version'],'documents':dataset['documents'],'content':content}


def validate_dataset(dataset):
    from pypdf import PdfReader
    documents={}
    for doc in dataset['documents']:
        path=(ROOT/doc['path']).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('Research source documents must be inside this repository.')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=doc['sha256']:
            raise ValueError(f'Document hash mismatch: {path.name}')
        if path.name in documents:
            raise ValueError('Duplicate source basenames are ambiguous.')
        documents[path.name]=(doc,PdfReader(path))
    rows=dataset.get('claims',dataset.get('scenarios'))
    if not isinstance(rows,list) or not rows:
        raise ValueError('Benchmark has no cases.')
    id_field='claim_id' if dataset['kind']=='claim_verification' else 'scenario_id'
    if len({r[id_field] for r in rows})!=len(rows):
        raise ValueError('Duplicate benchmark IDs.')
    for row in rows:
        doc,reader=documents[row['source_document']]
        if row['document_hash']!=doc['sha256']:
            raise ValueError('Case document hash does not match manifest.')
        if not row.get('question','').strip() or not row.get('evidence_passages'):
            raise ValueError('Question and source evidence are required.')
        for e in row['evidence_passages']:
            number=e.get('page_number')
            if type(number) is not int or not 1<=number<=len(reader.pages):
                raise ValueError('Invalid source page.')
            text=' '.join((reader.pages[number-1].extract_text() or '').split())
            quote=' '.join(e['text'].split())
            if not quote or quote not in text:
                raise ValueError('Benchmark passage does not match the actual PDF page.')
    return dataset


def export_claim_annotations(dataset,path,*,blind=False):
    rows=[]
    for row in dataset['claims']:
        rows.append({k:row[k] for k in ('claim_id','question_id','question','claim_text','source_document',
            'page_number','evidence_passages','expected_label','claim_category','annotation_reason','annotation_status','document_hash')})
        rows[-1].update(record_hash=digest(inference_claim(row)),decision='',corrected_label='',
                        reviewer='',reviewer_reason='',attest_reviewed='')
        if blind:
            for key in ('expected_label','annotation_reason','claim_category','annotation_status','decision','corrected_label'):
                rows[-1].pop(key,None)
            rows[-1]['assigned_label']=''
    csv_write(path,rows)


def import_claim_annotations(dataset,path,*,attest=False):
    if not attest:
        raise ValueError('Explicit human-review attestation is required; do not approve generated labels automatically.')
    dataset=json.loads(json.dumps(dataset))
    by_id={r['claim_id']:r for r in dataset['claims']}
    seen=set()
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        for review in csv.DictReader(stream):
            key=review['claim_id']
            if key in seen or key not in by_id:
                raise ValueError('Unknown or duplicate annotation ID.')
            seen.add(key); row=by_id[key]
            if review['record_hash']!=digest(inference_claim(row)):
                raise ValueError('Annotation source content changed.')
            if any(review.get(k)!=str(row[k]) for k in ('claim_text','question')) or (
                    'expected_label' in review and review['expected_label']!=row['expected_label']):
                raise ValueError('Do not edit original claim/label columns; use corrected_label.')
            decision=review.get('decision','').strip().lower()
            blind='assigned_label' in review
            if blind and review.get('assigned_label','').strip():
                decision='correct'
                review['corrected_label']=review['assigned_label']
            if not decision:
                continue
            if decision not in {'approve','correct','reject'} or not review.get('reviewer','').strip():
                raise ValueError('Use approve/correct/reject and identify the human reviewer.')
            if review.get('attest_reviewed','').lower() not in {'true','yes','1'}:
                raise ValueError('Each decision requires attest_reviewed=true.')
            label=review.get('corrected_label','').strip().lower() if decision=='correct' else row['expected_label']
            if label not in LABELS:
                raise ValueError('Unknown corrected label.')
            row['expected_label']=label
            row['annotation_status']='rejected' if decision=='reject' else 'approved'
            row['human_annotation']={'reviewer':review['reviewer'].strip(),'decision':decision,
                'reason':review.get('reviewer_reason',''),'timestamp':datetime.now(timezone.utc).isoformat(),
                'method':'blind_assignment' if blind else 'proposal_review',
                'attestation':'Reviewer reports independent manual review; identity/independence is not verified by software.'}
    dataset['annotation_version']=datetime.now(timezone.utc).isoformat()
    return dataset


def export_recovery_annotations(dataset,path):
    csv_write(path,[dict(scenario_id=r['scenario_id'],question=r['question'],
        expected_disposition=r['expected_disposition'],reference_notes=r['reference_notes'],
        evidence_passages=r['evidence_passages'],record_hash=digest([r['question'],r['evidence_passages']]),
        decision='',corrected_disposition='',reviewer='',attest_reviewed='') for r in dataset['scenarios']])


def import_recovery_annotations(dataset,path,*,attest=False):
    if not attest:raise ValueError('Human review attestation is required.')
    dataset=json.loads(json.dumps(dataset)); cases={r['scenario_id']:r for r in dataset['scenarios']};seen=set()
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        for review in csv.DictReader(stream):
            key=review['scenario_id']
            if key in seen or key not in cases:raise ValueError('Duplicate/unknown scenario.')
            seen.add(key);r=cases[key];decision=review['decision'].lower().strip()
            if review['record_hash']!=digest([r['question'],r['evidence_passages']]):raise ValueError('Changed scenario.')
            if not decision:continue
            if decision not in {'approve','correct','reject'} or not review['reviewer'].strip() or review['attest_reviewed'].lower() not in {'true','yes','1'}:
                raise ValueError('Incomplete human annotation.')
            label=review['corrected_disposition'] if decision=='correct' else r['expected_disposition']
            if label not in {'answerable','correct_premise','insufficient'}:raise ValueError('Invalid disposition.')
            r.update(expected_disposition=label,annotation_status='rejected' if decision=='reject' else 'approved',
                     human_annotation={'reviewer':review['reviewer'],'decision':decision})
    return dataset


HUMAN_FIELDS=('factual_correctness','evidence_support','completeness','relevance','appropriate_abstention')


def blinded_sheets(rows,folder,seed=20261224):
    """No modes, stages, acceptance flags, diagnoses or evaluator scores in packets."""
    folder=Path(folder); items={};mapping={}
    for row in rows:
        if row.get('completion_status')!='complete' or row.get('error'):continue
        for stage,answer,evidence in [('initial',row.get('initial_answer'),row.get('initial_evidence',[])),
            ('final',row.get('final_answer') if row.get('accepted') else None,row.get('evidence',[]))]:
            content={'question':row['question'],'relevant_evidence':evidence,'anonymized_answer':answer or ''}
            key='a'+digest(content)[:20]
            items[key]={'answer_identifier':key,**content,**{f:'' for f in HUMAN_FIELDS},
                        'reviewer':'','reviewer_comments':''}
            mapping[f"{row['row_id']}:{stage}"]=key
    original=list(items.values())
    for i in (1,2):
        ordered=list(original);random.Random(seed+i).shuffle(ordered)
        path=folder/('human_evaluation_sheet.csv' if i==1 else 'human_evaluation_sheet_reviewer2.csv')
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as stream:
                prior={r['answer_identifier']:r for r in csv.DictReader(stream)}
            for item in ordered:
                old=prior.get(item['answer_identifier'])
                if old and old['anonymized_answer']==item['anonymized_answer'] and old['question']==item['question']:
                    for field in (*HUMAN_FIELDS,'reviewer','reviewer_comments'):
                        item[field]=old.get(field,'')
        csv_write(path,ordered,
                  ['answer_identifier','question','relevant_evidence','anonymized_answer',*HUMAN_FIELDS,'reviewer','reviewer_comments'])
    private={'mapping':mapping,'item_hashes':{key:digest({k:v[k] for k in ('question','relevant_evidence','anonymized_answer')}) for key,v in items.items()}}
    write_json(folder/'human_evaluation_mapping_PRIVATE.json',private)
    return private


def _boolean(value):
    value=value.strip().lower()
    if value in {'true','1','yes'}:return True
    if value in {'false','0','no'}:return False
    if value in {'na','n/a',''}:return None
    raise ValueError('Use true/false/NA for human labels.')


def import_human_reviews(rows,mapping,sheets):
    reviews=[];reviewers=[]
    for path in sheets:
        records={};names=set()
        with Path(path).open(encoding='utf-8-sig',newline='') as stream:
            for item in csv.DictReader(stream):
                key=item['answer_identifier']
                if key in records or key not in mapping['item_hashes']:raise ValueError('Unknown/duplicate human answer ID.')
                evidence=json.loads(item['relevant_evidence'])
                if digest({'question':item['question'],'relevant_evidence':evidence,
                           'anonymized_answer':item['anonymized_answer']})!=mapping['item_hashes'][key]:
                    raise ValueError('Blinded answer/evidence changed.')
                if not item['reviewer'].strip():raise ValueError('Human reviewer ID required.')
                names.add(item['reviewer'].strip())
                labels={f:_boolean(item[f]) for f in HUMAN_FIELDS}
                if item['anonymized_answer'].strip():
                    if any(labels[f] is None for f in HUMAN_FIELDS[:4]):raise ValueError('Complete nonempty-answer labels.')
                elif labels['appropriate_abstention'] is None:
                    raise ValueError('Judge whether an empty answer was an appropriate abstention.')
                records[key]=labels
        if len(names)!=1:raise ValueError('One identified reviewer per sheet.')
        reviewers.append(next(iter(names)));reviews.append(records)
    if len(set(reviewers))!=len(reviewers) or not 1<=len(reviews)<=2:
        raise ValueError('Use one or two distinct human reviewers.')
    consensus={};disagreements=[]
    for key in mapping['item_hashes']:
        labels=[r.get(key) for r in reviews]
        if any(v is None for v in labels):continue
        if all(v==labels[0] for v in labels):consensus[key]=labels[0]
        else:disagreements.append(key)
    agreement={f:cohen_kappa([(reviews[0][k][f],reviews[1][k][f]) for k in set(reviews[0])&set(reviews[1])
                            if reviews[0][k][f] is not None and reviews[1][k][f] is not None])
               for f in HUMAN_FIELDS} if len(reviews)==2 else None
    output={}
    def acceptable(labels):
        return all(labels[f] is True for f in HUMAN_FIELDS[:4])
    for mode in ('no_correction','query_refinement','verdictai'):
        recovered=eligible=abstention_ok=abstentions=correct=available=accepted_available=0
        for row in rows:
            if row['mode']!=mode:continue
            before=consensus.get(mapping['mapping'].get(f"{row['row_id']}:initial"))
            after=consensus.get(mapping['mapping'].get(f"{row['row_id']}:final"))
            if after is not None:
                available+=1
                accepted_available+=bool(row.get('accepted'))
                correct+=bool(row.get('accepted')) and acceptable(after)
                if not row.get('accepted'):
                    abstentions+=1;abstention_ok+=after['appropriate_abstention'] is True
            if before is not None and after is not None and row.get('initial_answer') and not acceptable(before):
                eligible+=1
                recovered+=bool(row.get('accepted')) and acceptable(after) and bool(row.get('correction_attempted'))
        output[mode]={'human_verified_accepted_answer_accuracy':ratio(correct,accepted_available),
            'human_verified_answer_coverage':ratio(correct,available),
            'human_verified_recovery':ratio(recovered,eligible),'appropriate_abstention':ratio(abstention_ok,abstentions)}
    return {'reviewers':reviewers,'consensus_items':len(consensus),'unresolved_disagreement_ids':disagreements,
            'agreement':agreement,'metrics':output,
            'note':'Disagreements/unreviewed items excluded with explicit denominators; adjudicate before confirmatory claims. '
                   'Withheld drafts are not presented as accepted answers; empty answers are not perfectly grounded.'}
