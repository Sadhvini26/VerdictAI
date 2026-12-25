"""Generate reproducible synthetic PDFs and page labels for retrieval research.

Run from the repository root: python tools/generate_decomposition_challenge.py
All cases, institutions, findings and remedies below are fictional.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "decomposition_challenge"
BENCHMARK = ROOT / "decomposition_challenge_benchmark.json"

COMMON = (
    "This is an invented teaching record. The review panel describes the documents "
    "it received, the arguments it considered, and the limited order in this example. "
    "The parties disagreed about the weight of internal notes and later explanations. "
    "The panel separated its factual observations from background descriptions. "
    "A procedural reference on this page should not be treated as an additional "
    "finding or remedy. This fictional record is not a judgment and does not state "
    "the law of any jurisdiction."
)

CASES = {
    "aster_benefits_2024.pdf": {
        "name": "Aster benefits register",
        "case": "DEMO-CH-101",
        "pages": {
            1: "The Aster benefits register review concerns an invented public assistance platform. The record contains intake forms, storage inventories, vendor arrangements and administrative correspondence. The panel organized those materials by issue so that each question could be considered separately. Background submissions included general references to privacy, consent, retention, access, delivery, and audit practice. No merits determination is made on this introductory page.",
            2: "CONSENT FINDING. The Aster benefits register captured facial templates from applicants while a preselected consent box remained marked on its intake screen. The panel found that this default did not provide a voluntary choice. It directed the agency to use a separate unchecked consent control before collecting any new facial template. This finding concerns the intake decision only; the later storage and vendor questions are addressed on other pages.",
            3: "The procedural record for the Aster benefits register lists interviews with intake staff, a copy of the application screen, and the agency's written response. It explains how the panel admitted those exhibits and why a late spreadsheet was excluded. The procedural chronology mentions consent, retention and access as headings in the parties' submissions but records no additional finding on any of those issues.",
            4: "RETENTION FINDING. The Aster benefits register kept facial templates for seven years without a published deletion schedule. The panel found that the unexplained period was excessive in this fictional record. It ordered the agency to delete the templates within eighteen months of the applicant's final benefit decision and to publish the schedule. The eighteen-month period applies to this Aster record only.",
            5: "Aster's technical appendix describes server zones, backup cycles and document numbering. The appendix is background to the contested storage question, not a finding about a permissible storage period. It also lists terms such as consent, access, remedy, delivery and notice in a glossary. The glossary does not set an obligation for either party.",
            6: "The panel heard a witness explain how administrative employees requested help from an outside service provider. A second witness described the filing of incident tickets and routine monthly meetings. Neither witness offered a quantified damages figure. These descriptive materials do not resolve which staff could inspect the records or what audit mechanism the panel required.",
            7: "ACCESS FINDING. Aster's service vendor could open applicant templates without an event log identifying the employee or purpose. The panel found that unrestricted vendor viewing prevented meaningful review. It directed Aster to record every access event and perform a quarterly audit of the resulting log. This order is distinct from the consent control and deletion schedule.",
            8: "The Aster benefits register record ends with a list of admitted exhibits and a reminder that these invented facts illustrate retrieval across pages. The fictional panel did not decide any question outside the three identified findings. This summary is not a real court judgment and must not be cited as legal authority.",
        },
    },
    "beacon_hospital_2024.pdf": {
        "name": "Beacon hospital portal",
        "case": "DEMO-CH-102",
        "pages": {
            1: "The Beacon hospital portal review concerns an invented patient website. The record includes enrollment screens, cached links, contractor reports and correspondence. The panel separated issues about permission, data lifecycle and staff oversight. Several exhibits use the general terms privacy, consent, retention, access, notice and audit. This introduction gives context and states no final disposition.",
            2: "CONSENT FINDING. Beacon placed laboratory histories on a portal visible to newly registered users without obtaining a separate patient authorization for publication. The panel found that enrollment in the hospital did not itself authorize portal publication. It required an affirmative patient authorization step before any new laboratory history was posted. This finding is about publication, not storage duration.",
            3: "Beacon submitted patient support tickets and an internal memo about the launch sequence. The panel used them to identify the disputed timeline. The memo's headings include consent, retention, access and remedy, but its checklist is not the panel's final finding. The record on this page describes the exhibits rather than the outcome.",
            4: "RETENTION FINDING. Beacon left cached portal links active for five years after the related visit. The panel found that this exceeded the period justified by the hospital's stated purpose. It directed Beacon to remove each cached link within ninety days after the visit closes. That ninety-day rule belongs to this fictional Beacon record, not to Aster's benefits register.",
            5: "The technology exhibit describes a portal cache, password resets and ordinary help-desk work. It discusses how staff generated weekly status reports. A list of vocabulary includes consent, retention, access, delivery and notice; none of those words in the technology exhibit establishes the panel's remedy. The contested findings are stated on separate pages.",
            6: "The panel considered a contractor's training slides and an unsigned draft policy. It recorded why the draft was not treated as an adopted policy. A proposed audit worksheet was included for context but did not specify the final frequency of log review. No damages calculation was supplied by the parties.",
            7: "ACCESS FINDING. A Beacon contractor used a bulk export account that did not identify which employee viewed each patient record. The panel found that the shared credential obstructed oversight. It ordered Beacon to assign named credentials and review access logs every month. The monthly review differs from the quarterly audit required in the Aster record.",
            8: "The Beacon hospital portal record closes with its exhibit index and the scope of the fictional review. Only the separately marked findings describe the panel's orders. This invented summary is not a real judgment and cannot establish legal authority.",
        },
    },
    "cobalt_procurement_2024.pdf": {
        "name": "Cobalt procurement contract",
        "case": "DEMO-CH-103",
        "pages": {
            1: "The Cobalt procurement contract review concerns an invented supply agreement. The record includes a delivery calendar, messages, invoices and bond papers. The panel separated performance, notice and remedy questions. Its introductory outline mentions delivery, notice, consent, retention, access and audit because several parties used similar administrative forms. This page provides no merits finding.",
            2: "DELIVERY FINDING. Cobalt's supplier delivered the ordered scanners ninety days after the contractual deadline because its own inventory allocation failed. The panel attributed the delay to the supplier and applied the contract's liquidated-damages cap of two percent of the order price. It did not treat the delay as excused by the buyer's earlier request for a status update.",
            3: "A scheduling appendix lists meeting dates, document identifiers and inspection requests. The parties used this timeline while disputing delivery and notice. It describes what was filed but does not determine whether a notice was effective or what relief followed. Readers should use the issue-specific findings rather than treating this appendix as an order.",
            4: "NOTICE FINDING. Cobalt's supplier emailed its delay notice to a department that the agreement did not identify for contractual notices. The panel found the email ineffective under the fictional agreement. It required future delay notices to be sent by certified delivery to the contract administrator. The finding is confined to the supplier's notice in this record.",
            5: "Cobalt's accounting appendix itemizes ordinary invoices, transport costs and tax entries. It repeats headings for delivery, notice and remedy to align with the parties' pleadings. Those headings do not supply the panel's remedial decision. The appendix does not amend the deadline, cure the defective notice, or define new rights.",
            6: "The panel received a bank letter about the existence of a performance bond and a draft settlement worksheet. Both were admitted as background. The draft uses numbers that were not adopted as an award. No consent, retention or access finding is made here despite those terms appearing in the common administrative template.",
            7: "REMEDY FINDING. For the Cobalt supplier's delayed scanners, the panel ordered a partial refund of prepaid service fees and permitted the buyer to draw on the performance bond up to the contract's stated limit. This remedy is separate from the two-percent liquidated-damages cap and the certified-notice direction.",
            8: "The Cobalt procurement record ends with an exhibit list and a statement of its fictional nature. It does not describe any actual contract or court decision. The invented result should be used only to test page retrieval, not as legal authority.",
        },
    },
    "delta_archive_2024.pdf": {
        "name": "Delta archive migration",
        "case": "DEMO-CH-104",
        "pages": {
            1: "The Delta archive migration review concerns an invented records contract. The file contains a completion certificate, notice receipts and remediation documents. The panel addressed delivery, notice and remedy as distinct issues. It used a standard outline that also lists privacy, consent, retention and access as unrelated background terms. This page identifies the dispute but makes no merits finding.",
            2: "DELIVERY FINDING. Delta's contractor certified completion even though several required archive folders were still absent from the destination system. The panel found delivery incomplete and imposed the agreement's one-percent milestone penalty. The missing folders, rather than a calendar delay alone, were the basis of this finding.",
            3: "The Delta chronology records site visits, a project meeting and the filing of a witness statement. The parties discussed delivery and notices during those events. This chronology does not decide the effectiveness of any notice or specify a remedy. It should not be read as replacing the issue-specific findings.",
            4: "NOTICE FINDING. Delta's records office delivered a written defect notice to the named contract representative by hand fourteen days after discovering the missing folders. The panel found that notice timely and valid under the fictional agreement. This differs from the ineffective email in the Cobalt procurement record.",
            5: "A technical appendix explains folder checksums and migration logs. It includes a glossary of delivery, notice, remedy, consent and access terminology used by the parties. The appendix establishes no independent finding about timeliness or relief. The panel's decisions appear on the separately marked findings pages.",
            6: "The panel examined an unsigned service proposal, a bank inquiry and a preliminary reconciliation sheet. These were relevant to the history of the dispute but did not constitute an adopted settlement. The record gives no independent damages figure on this page and does not create any privacy obligation.",
            7: "REMEDY FINDING. The panel ordered Delta's contractor to restore the missing archive folders and submit the completed migration to an independent audit. It declined to order a refund of the service fee. This restoration-and-audit remedy differs from the partial refund and bond draw in the Cobalt record.",
            8: "The Delta archive migration file ends with a list of admitted exhibits. It is an invented retrieval fixture, not a real court judgment or statement of law. The panel made no ruling beyond the issue-specific findings in this summary.",
        },
    },
}


def _pdf_line(text: str) -> bytes:
    escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    return f'({escaped}) Tj T*\n'.encode('ascii')


def write_pdf(path: Path, data: dict) -> None:
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
    })
    font_ref = writer._add_object(font)
    for number, finding in sorted(data['pages'].items()):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F1'): font_ref})
        })
        header = [
            'FICTIONAL CASE SUMMARY - NOT A REAL COURT JUDGMENT',
            f"Court: Illustrative Review Panel", "Year: 2024",
            f"Case reference: {data['case']}", "Jurisdiction: India",
            "Topic: Administrative Review", f"Record: {data['name']}",
            f"Page: {number}", "",
        ]
        body = [finding, COMMON, COMMON]
        lines = header[:]
        for paragraph in body:
            lines.extend(textwrap.wrap(paragraph, width=94))
            lines.append('')
        if len(lines) > 52:
            raise ValueError(f'{path.name} page {number} does not fit: {len(lines)} lines')
        stream = DecodedStreamObject()
        stream.set_data(b'BT /F1 9 Tf 45 750 Td 13 TL\n' +
                        b''.join(_pdf_line(line) for line in lines) + b'ET\n')
        page[NameObject('/Contents')] = writer._add_object(stream)
    writer.add_metadata({'/Title': data['name'], '/Subject': 'Synthetic retrieval fixture'})
    with path.open('wb') as file:
        writer.write(file)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in CASES.items():
        write_pdf(DEST / name, data)
    cases = [
        {'query': 'Compare the Aster benefits register and Beacon hospital portal: what did each panel find about consent, retention, and access, and what did it order for each issue?',
         'relevant': [('aster_benefits_2024.pdf', p) for p in (2, 4, 7)] + [('beacon_hospital_2024.pdf', p) for p in (2, 4, 7)]},
        {'query': 'Compare the Cobalt procurement contract with the Delta archive migration: what were the delivery, notice, and remedy findings in each record?',
         'relevant': [('cobalt_procurement_2024.pdf', p) for p in (2, 4, 7)] + [('delta_archive_2024.pdf', p) for p in (2, 4, 7)]},
        {'query': 'How did the Aster and Beacon records differ on retention periods and access-log oversight?',
         'relevant': [('aster_benefits_2024.pdf', p) for p in (4, 7)] + [('beacon_hospital_2024.pdf', p) for p in (4, 7)]},
        {'query': 'How did Cobalt and Delta differ on the validity of notice and the final remedy?',
         'relevant': [('cobalt_procurement_2024.pdf', p) for p in (4, 7)] + [('delta_archive_2024.pdf', p) for p in (4, 7)]},
        {'query': 'What consent control did the Aster panel require, and what notice method did the Cobalt panel require?',
         'relevant': [('aster_benefits_2024.pdf', 2), ('cobalt_procurement_2024.pdf', 4)]},
        {'query': 'Across Aster, Beacon, Cobalt and Delta, compare the required access audit, named credentials, performance-bond relief and archive restoration.',
         'relevant': [('aster_benefits_2024.pdf', 7), ('beacon_hospital_2024.pdf', 7),
                      ('cobalt_procurement_2024.pdf', 7), ('delta_archive_2024.pdf', 7)]},
        {'query': 'What did the Aster panel find about the preselected consent box?',
         'relevant': [('aster_benefits_2024.pdf', 2)]},
    ]
    output = {
        'description': 'Fictional challenge corpus for paired query-decomposition retrieval evaluation.',
        'sha256': {name: hashlib.sha256((DEST / name).read_bytes()).hexdigest()
                   for name in sorted(CASES)},
        'cases': [{'query': item['query'],
                   'relevant': [[name, str(page)] for name, page in item['relevant']]}
                  for item in cases],
    }
    BENCHMARK.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {len(CASES)} PDFs and {len(cases)} labelled questions.')


if __name__ == '__main__':
    main()
