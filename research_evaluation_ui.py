"""Separate, opt-in Gradio research controls; no benchmark runs at startup."""
import json
from pathlib import Path

from research_execution import ROOT, read_json


def _folder(name):
    path=Path(name)
    path=path if path.is_absolute() else ROOT/'.runtime/research'/path
    path=path.resolve()
    if not path.is_relative_to(ROOT):raise ValueError('Use an output folder inside this workspace.')
    return path


def _files(folder):
    return [str(p) for p in sorted(folder.glob('*')) if p.is_file() and p.suffix in {'.json','.csv','.md','.png','.svg'}]


def build_research_tab(application):
    import gradio as gr
    from claim_verification_benchmark import run_evaluation, rescore, DEFAULT_BENCHMARK as CLAIMS
    from failure_recovery_benchmark import run_comparison, human_score, DEFAULT_BENCHMARK as RECOVERY
    from research_annotations import (import_claim_annotations, import_recovery_annotations,
        export_claim_annotations, csv_write)
    from research_execution import write_json

    gr.Markdown('Research evaluation is opt-in. Candidate labels are provisional, not ground truth. '
                'Default runs are dry runs without API calls. Natural and controlled experiments '
                'must use separate output folders. No result is guaranteed to improve.')
    with gr.Accordion('A. Claim Verification Evaluation',open=True):
        benchmark=gr.File(label='Claim benchmark JSON (blank: bundled 90 provisional candidates)',file_types=['.json'],type='filepath')
        preview_button=gr.Button('Load and preview claims')
        preview=gr.Dataframe(headers=['claim_id','claim_text','annotation_status','expected_label'],interactive=False)
        status=gr.Markdown()
        def show(path):
            data=read_json(path or CLAIMS)
            return [[r[k] for k in ('claim_id','claim_text','annotation_status','expected_label')] for r in data['claims']], \
                f"{len(data['claims'])} candidates. Approved: {sum(r['annotation_status']=='approved' for r in data['claims'])}. " \
                'Only approved labels enter official quality metrics.'
        preview_button.click(show,inputs=benchmark,outputs=[preview,status])
        mode=gr.Dropdown(['direct','end_to_end'],value='direct',label='Evaluation mode (separate result folders)')
        start=gr.Number(value=1,precision=0,label='First claim (1-based)')
        count=gr.Number(value=1,precision=0,label='Number of claims')
        output=gr.Textbox(value='claims-pilot',label='Output folder name / resume folder')
        live=gr.Checkbox(value=False,label='Send real Groq requests (unchecked = dry run)')
        budget=gr.Number(value=5,precision=0,label='Maximum HTTP requests this invocation, including retries')
        delay=gr.Number(value=2,label='Minimum seconds between requests')
        run_button=gr.Button('Run claim evaluation');resume_button=gr.Button('Resume claim evaluation')
        report=gr.Markdown();matrix=gr.Image(label='Human-approved confusion matrix');bars=gr.Image(label='Per-class metrics')
        downloads=gr.Files(label='Private result/annotation artifacts (keep checkpoint from blinded reviewers)')
        def execute(path,which,first,n,folder,send,max_requests,wait,resume=False,progress=gr.Progress()):
            try:
                destination=_folder(folder)
                _,document=run_evaluation(path or CLAIMS,destination,mode=which,start=int(first),limit=int(n),
                    live=send,resume=resume,max_requests=int(max_requests),delay=float(wait),progress=progress)
                return document.read_text(encoding='utf-8'),str(destination/'claim_verification_confusion_matrix.png'), \
                    str(destination/'claim_verification_metrics.png'),_files(destination)
            except Exception as exc:raise gr.Error(f'Research evaluation stopped: {type(exc).__name__}: {exc}')
        inputs=[benchmark,mode,start,count,output,live,budget,delay]
        outputs=[report,matrix,bars,downloads]
        run_button.click(execute,inputs=inputs,outputs=outputs,concurrency_id='research',concurrency_limit=1)
        def resume_claim(*args,progress=gr.Progress()):return execute(*args,resume=True,progress=progress)
        resume_button.click(resume_claim,inputs=inputs,outputs=outputs,concurrency_id='research',concurrency_limit=1)
        annotation=gr.File(label='Completed human claim-annotation CSV',file_types=['.csv'],type='filepath')
        attest=gr.Checkbox(value=False,label='I attest these decisions are from manual human source review')
        approve=gr.Button('Import human approvals/corrections and rescore saved predictions')
        approved_file=gr.File(label='Human-reviewed benchmark JSON')
        def import_labels(path,sheet,confirmed,folder):
            if not sheet:raise gr.Error('Upload the completed human annotation sheet.')
            destination=_folder(folder)
            data=import_claim_annotations(read_json(path or CLAIMS),sheet,attest=confirmed)
            saved=destination/'human_reviewed_benchmark.json';write_json(saved,data)
            if (destination/'checkpoint.json').exists():rescore(saved,destination)
            return str(saved)
        approve.click(import_labels,inputs=[benchmark,annotation,attest,output],outputs=approved_file)

    with gr.Accordion('B. Failure Diagnosis Comparison',open=True):
        gr.Markdown('Mode A: no correction; Mode B: one conventional query refinement; '
                    'Mode C: production VerdictAI diagnosis. Index exactly the nine benchmark PDFs '
                    'with reviewed metadata before a live recovery run. Shared initial stages are checkpointed.')
        recovery_benchmark=gr.File(label='Recovery benchmark JSON (blank: bundled 30 scenarios)',file_types=['.json'],type='filepath')
        category=gr.Dropdown(['controlled','natural'],value='controlled',label='Experiment category (never pooled)')
        first=gr.Number(value=1,precision=0,label='First scenario (1-based)')
        number=gr.Number(value=1,precision=0,label='Number of scenarios')
        repeats=gr.Slider(1,3,value=1,step=1,label='Recorded repeats per question')
        recovery_output=gr.Textbox(value='recovery-controlled-pilot',label='Output / resume folder')
        recovery_live=gr.Checkbox(value=False,label='Send real Groq requests (unchecked = dry run)')
        recovery_budget=gr.Number(value=10,precision=0,label='Maximum HTTP requests this invocation')
        recovery_delay=gr.Number(value=2,label='Minimum request spacing, seconds')
        run_recovery=gr.Button('Run failure diagnosis comparison');resume_recovery=gr.Button('Resume failure diagnosis comparison')
        recovery_report=gr.Markdown();latency=gr.Image(label='Recovery latency');rates=gr.Image(label='Model-accepted recovery rate')
        recovery_downloads=gr.Files(label='Private recovery results, graphs and blinded sheets')
        def execute_recovery(path,kind,begin,n,reps,folder,send,max_requests,wait,resume=False,progress=gr.Progress()):
            try:
                destination=_folder(folder)
                _,document=run_comparison(path or RECOVERY,destination,category=kind,start=int(begin),limit=int(n),
                    repeats=int(reps),live=send,resume=resume,max_requests=int(max_requests),delay=float(wait),
                    application=application,progress=progress)
                return document.read_text(encoding='utf-8'),str(destination/'recovery_latency_comparison.png'), \
                    str(destination/'recovery_rate_comparison.png'),_files(destination)
            except Exception as exc:raise gr.Error(f'Recovery experiment stopped: {type(exc).__name__}: {exc}')
        rinputs=[recovery_benchmark,category,first,number,repeats,recovery_output,recovery_live,recovery_budget,recovery_delay]
        routputs=[recovery_report,latency,rates,recovery_downloads]
        run_recovery.click(execute_recovery,inputs=rinputs,outputs=routputs,concurrency_id='research',concurrency_limit=1)
        def resume_recover(*args,progress=gr.Progress()):return execute_recovery(*args,resume=True,progress=progress)
        resume_recovery.click(resume_recover,inputs=rinputs,outputs=routputs,concurrency_id='research',concurrency_limit=1)
        sheets=gr.Files(label='Completed blinded human evaluation CSV(s)',file_types=['.csv'],type='filepath')
        import_button=gr.Button('Import independent answer reviews')
        human_report=gr.JSON(label='Human-verified outcomes and reviewer agreement')
        def human(folder,files):
            if not files:raise gr.Error('Upload one or two independently completed reviewer sheets.')
            return human_score(_folder(folder),files)
        import_button.click(human,inputs=[recovery_output,sheets],outputs=human_report)
