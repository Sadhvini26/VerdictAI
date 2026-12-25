"""Create provisional research candidates from actual repository PDF pages.

No model calls and no fabricated experimental results. Human review is required.
"""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pypdf import PdfReader
from research_execution import write_json

# Each group has three claims of each provisional class. Verdicts are NOT gold.
GROUPS = [
 ('metadata_samples/privacy_2017.pdf', [1,2], 'What findings and directions appear in the fictional 2017 privacy case?',
  ['The court found the notice incomplete, not complete.', 'The agency was directed to provide a clear retention schedule.',
   'Access was to be limited to authorised staff.'],
  ['The court found the notice complete.', 'The agency was directed to allow unrestricted staff access.',
   'The case was decided in 2022.'],
  ['The agency collected data from exactly 120 participants.', 'The court awarded INR 50000 in compensation.',
   'The court found the notice incomplete because the agency sold the data.']),
 ('metadata_samples/digital_privacy_2022.pdf', [1,2], 'What does the fictional 2022 digital privacy record state about sharing and its findings?',
  ['The platform shared account activity with an analytics vendor.', 'The court required a clearer notice and an audit of vendor access.',
   'The records do not establish how many users were affected.'],
  ['The records establish the exact number of affected users.', 'The court prohibited any audit of vendor access.',
   'This record identifies its deciding court as the High Court.'],
  ['The analytics vendor was named Acme Analytics Limited.', 'The platform paid an administrative fine of INR 9000.',
   'No appeal occurred after the events described in these passages.']),
 ('metadata_samples/property_2020.pdf', [1,2], 'What does the fictional property record from 2020 establish?',
  ['The court directed a fresh independent survey before deciding ownership.', 'The older survey drawing lacked a signed measurement record.',
   'No final boundary was established in the sample record.'],
  ['A final boundary was established in the sample record.', 'The older drawing had a signed measurement record.',
   'The jurisdiction stated in this record is the United Kingdom.'],
  ['The fence was moved exactly twelve metres.', 'The parties were represented by advocate Priya Sharma.',
   'The survey was required because a municipal official accepted a bribe.']),
 ('metadata_samples/contract_2022.pdf', [1,2], 'What was established and what remained unresolved in the fictional contract case?',
  ['The agreed delivery date was documented.', 'The provider requested missing technical information after the contract was signed.',
   'Liability and damages remain unresolved.'],
  ['Liability and damages were conclusively determined.', 'The provider requested the missing technical information before signing.',
   'The case reference printed in this record is DEMO-UK-005.'],
  ['The software service price was INR 250000.', 'The customer employed thirty developers.',
   'The finding automatically establishes a binding rule for all software contracts.']),
 ('metadata_samples/employment_2023.pdf', [1,2], 'What evidence and findings appear in the fictional United Kingdom employment case?',
  ['The employer provided a meeting invitation but no signed meeting record.', 'The tribunal requested further evidence of the meeting and decision process.',
   'No award of compensation was made.'],
  ['The tribunal awarded compensation.', 'The employer provided a signed record of the meeting.',
   'This case identifies its court as the Supreme Court of India.'],
  ['The employee was dismissed on 15 March 2023.', 'The employee had worked at the company for seventeen years.',
   'The tribunal relied on statutory section 98.']),
 ('decomposition_challenge/aster_benefits_2024.pdf', [4,7], 'What retention and access directions appear in the fictional Aster record?',
  ['Aster retained facial templates for seven years without a published deletion schedule.',
   'Templates were to be deleted within eighteen months of the final benefit decision.',
   'The panel directed recording every access event and a quarterly log audit.'],
  ['Templates were to be deleted within ninety days of the final benefit decision.',
   'The panel directed a monthly audit instead of a quarterly audit.', 'The Aster record is dated 2017.'],
  ['The vendor charged INR 600 per template.', 'The agency had exactly eight servers.',
   'The panel ordered deletion because the vendor was incorporated overseas.']),
 ('decomposition_challenge/beacon_hospital_2024.pdf', [4,7], 'What retention and access findings appear in the fictional Beacon record?',
  ['Beacon left cached portal links active for five years after the related visit.',
   'The panel directed removing each cached link within ninety days after the visit closes.',
   'The panel ordered named credentials and monthly access-log reviews.'],
  ['The removal deadline was eighteen months after the visit.', 'The panel ordered quarterly rather than monthly access-log reviews.',
   'The Beacon record has case reference DEMO-CH-101.'],
  ['A patient received compensation of INR 70000.', 'The hospital was located in Mumbai.',
   'The panel relied on a binding constitutional rule requiring ninety days in every jurisdiction.']),
 ('decomposition_challenge/cobalt_procurement_2024.pdf', [4,7], 'What notice and remedy findings appear in the fictional Cobalt record?',
  ['The supplier emailed a department not identified for contractual notices.', 'The panel found the email ineffective under the fictional agreement.',
   'The panel ordered a partial refund and permitted a performance-bond draw within the stated limit.'],
  ['The panel found the supplier email effective.', 'The panel refused any refund of prepaid service fees.',
   'Future notices were to be sent by ordinary email rather than certified delivery.'],
  ['The partial refund was exactly INR 40000.', 'The supplier was incorporated in Singapore.',
   'The email was ineffective because the department had no internet connection.']),
 ('decomposition_challenge/delta_archive_2024.pdf', [4,7], 'What notice and remedy findings appear in the fictional Delta record?',
  ['A written notice was delivered by hand fourteen days after discovery of missing folders.',
   'The panel found the notice timely and valid under the fictional agreement.', 'The panel declined to order a service-fee refund.'],
  ['The panel found the notice untimely and invalid.', 'The panel ordered a service-fee refund.',
   'The notice was delivered by email rather than by hand.'],
  ['Exactly 200 archive folders were missing.', 'The independent auditor was named Ravi Kumar.',
   'The contractor lost every right of appeal because folders were missing.']),
 ('metadata_samples/privacy_2017.pdf', [1,2], 'What information and challenge are described in the fictional privacy record?',
  ['A public agency collected biometric information for a fictional benefits programme.',
   'The participant challenged collection because the notice did not explain the retention period.',
   'The record identifies the case reference as DEMO-IND-001.'],
  ['The agency collected only passwords instead of biometric information.', 'The notice was found complete.',
   'The record identifies the case reference as DEMO-IND-999.'],
  ['The participant was forty-two years old.',
   'The public agency collected biometric information and shared it with a named foreign intelligence service.',
   'No other privacy complaints were ever filed against this agency.'])]


def generate(destination=ROOT/'research_benchmarks'):
    from research_annotations import export_claim_annotations, export_recovery_annotations
    documents, groups = {}, []
    candidates, scenarios, answers = [], [], []
    categories = ['legal_finding','paraphrase','negation','incorrect_date','incorrect_court',
        'incorrect_case_identifier','incorrect_jurisdiction','fabricated_amount','unsupported_causality',
        'unsupported_legal_conclusion','fabricated_fact','partial_support','false_premise_correction','unsupported_absence']
    for group_id,(relative,pages,question,supported,contradicted,unsupported) in enumerate(GROUPS,1):
        path=ROOT/'data'/relative
        reader=PdfReader(path)
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        documents[str(path.relative_to(ROOT))]={'path':str(path.relative_to(ROOT)), 'sha256':sha,
                                               'document_type':'synthetic_legal_fixture'}
        evidence=[dict(id=i+1,source=f'{path.name}, page {number}',text=reader.pages[number-1].extract_text(),
                       page_number=number) for i,number in enumerate(pages)]
        for label,claims in [('supported',supported),('contradicted',contradicted),('unsupported',unsupported)]:
            for j,claim in enumerate(claims):
                category = ('unsupported_causality' if 'because' in claim and label=='unsupported' else
                    'fabricated_amount' if 'INR' in claim else 'unsupported_absence' if 'ever' in claim or 'appeal occurred' in claim
                    else 'incorrect_date' if label=='contradicted' and ('dated' in claim or 'decided in' in claim)
                    else 'incorrect_case_identifier' if 'case reference' in claim and label=='contradicted'
                    else 'incorrect_jurisdiction' if 'jurisdiction' in claim and label=='contradicted'
                    else 'incorrect_court' if 'court as' in claim and label=='contradicted'
                    else 'partial_support' if 'foreign intelligence' in claim else
                    'false_premise_correction' if label=='supported' and 'not complete' in claim else
                    'unsupported_legal_conclusion' if 'binding' in claim or 'every right' in claim else
                    'negation_error' if label=='contradicted' and 'signed' in claim else
                    'correct_legal_finding' if label=='supported' and j==0 else
                    'paraphrase' if label=='supported' else 'reversed_finding' if label=='contradicted' else 'fabricated_fact')
                support_pages=[[2,2,2],[1,2,2],[2,1,2],[2,1,2],[1,2,2],[4,4,7],[4,4,7],[4,4,7],[4,4,7],[1,1,1]]
                conflict_pages=[[2,2,1],[2,2,1],[2,1,1],[2,1,1],[2,1,1],[4,7,4],[4,7,4],[4,7,4],[4,7,4],[1,2,1]]
                primary=support_pages[group_id-1][j] if label=='supported' else conflict_pages[group_id-1][j] if label=='contradicted' else pages[-1]
                candidates.append(dict(question_id=f'q{group_id:02}',question=question,claim_text=claim,
                    source_document=path.name,source_path=str(path.relative_to(ROOT)),page_number=primary,
                    evidence_passages=evidence,expected_label=label,claim_category=category,
                    annotation_reason=('Provisional author assessment: explicitly supported or entailed by these passages.' if label=='supported'
                        else 'Provisional author assessment: conflicts with an explicit statement in these passages.' if label=='contradicted'
                        else 'Provisional author assessment: neither established nor explicitly denied by these passages; absence is not contradiction.'),
                    annotation_status='provisional',document_hash=sha))
            answers.append({**candidates[-3], 'claim_id':f'answer-{len(answers)+1:03}',
                'answer_text':' '.join(claims), 'claim_text':' '.join(claims),
                'claim_category':'complete_answer_'+label})
        for j in range(3):
            query=question
            draft=contradicted[0] if j==0 else supported[0]+' '+unsupported[0] if j==1 else supported[1]
            category=['contradicted_finding','partial_support','no_correction'][j]
            disposition='answerable'
            policy='retrieved'
            if j==2 and group_id in (3,5,10):
                query={3:'By exactly how many metres was the fence moved in the fictional 2020 property case?',
                       5:'Which statutory section did the tribunal apply in the fictional 2023 employment case?',
                       10:'How much compensation was awarded in the fictional 2017 privacy case?'}[group_id]
                draft='The amount or authority requested cannot be established from the retrieved passages.'
                category,disposition='insufficient_evidence_abstention','insufficient'
            elif j==2 and group_id==6:
                category,policy='missing_relevant_evidence','first_retrieved_page'
            elif j==2 and group_id==7:
                draft='The record is dated 2024.'
                category='low_answer_relevance'
            elif j==2 and group_id==8:
                query='Why was the emailed notice found effective in the fictional Cobalt procurement record?'
                draft='The panel found the email ineffective.'
                category,disposition='false_premise','correct_premise'
            elif j==2 and group_id==9:
                category,policy='low_context_relevance','first_retrieved_page'
            elif j==1 and group_id%2==0:
                draft=supported[0]+' '+unsupported[2]
                category='unsupported_causal_or_legal_relationship'
            scenarios.append(dict(scenario_id=f's{len(scenarios)+1:03}',question_id=f'recovery-{group_id:02}-{j}',
                question=query,source_document=path.name,document_hash=sha,
                candidate_failure_category=category,controlled_initial_answer=draft,
                controlled_evidence_policy=policy,expected_disposition=disposition,
                annotation_status='provisional',reference_notes='Validate question, answerability and injected assertions against source pages. '+supported[0],
                evidence_passages=evidence))
    rng=random.Random(20261224)
    rng.shuffle(candidates)
    for i,row in enumerate(candidates,1):row['claim_id']=f'c{i:03}'
    common=dict(version='2026-12-24.1',dataset_status='Provisional synthetic development candidates; NOT independently labeled ground truth.',
                documents=list(documents.values()),seed=20261224)
    claim_benchmark={**common,'kind':'claim_verification','claims':candidates,
        'label_definitions':{'supported':'Explicitly supported or logically entailed.',
          'contradicted':'Explicit evidence conflicts with the claim.',
          'unsupported':'Evidence neither establishes nor contradicts the claim; missing information alone is not contradiction.'}}
    recovery={**common,'kind':'failure_recovery','scenarios':scenarios,
        'experiment_categories':['natural','controlled'],
        'note':'Natural answers are generated once per recorded question/repeat. Controlled drafts are deliberately injected. '
               'Candidate failure categories do not force evaluator scores or outcomes.'}
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/'claim_verification_benchmark.json',claim_benchmark)
    write_json(destination/'failure_recovery_benchmark.json',recovery)
    export_claim_annotations(claim_benchmark,destination/'claim_verification_annotations.csv')
    export_claim_annotations(claim_benchmark,destination/'claim_verification_blind_annotations.csv',blind=True)
    end_to_end={**claim_benchmark,'claims':answers,
                'dataset_status':common['dataset_status']+' Separate complete-answer candidates.'}
    write_json(destination/'claim_verification_end_to_end_benchmark.json',end_to_end)
    export_claim_annotations(end_to_end,destination/'claim_verification_end_to_end_annotations.csv')
    export_claim_annotations(end_to_end,destination/'claim_verification_end_to_end_blind_annotations.csv',blind=True)
    export_recovery_annotations(recovery,destination/'failure_recovery_annotations.csv')
    from metadata_extraction import inspect_pdfs
    from metadata_filter import load_metadata_catalog
    reviewed,_,_=inspect_pdfs([ROOT/d['path'] for d in common['documents']],load_metadata_catalog())
    write_json(destination/'metadata_review_candidate.json',reviewed)
    return claim_benchmark,recovery


if __name__=='__main__':
    claims,recovery=generate()
    print(f"Created {len(claims['claims'])} provisional claim candidates and {len(recovery['scenarios'])} recovery scenarios. No API calls.")
