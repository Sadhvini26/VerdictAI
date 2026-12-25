"""Sanitized research exports and 300-DPI figures; never invent predictions."""
from pathlib import Path
from statistics import mean

from research_annotations import csv_write, blinded_sheets
from research_execution import write_json
from research_statistics import (LABELS, RECOVERY_MODES, classification_metrics,
    cluster_interval, recovery_metrics)


def fmt(value):
    if isinstance(value,dict):
        if 'numerator' in value:
            return f"{value['numerator']}/{value['denominator']} ({value['percent']:.2f}%)" if value['value'] is not None else 'N/A (zero denominator)'
        value=value.get('mean',value.get('value'))
    return 'N/A' if value is None else f'{value:.4f}'


def _plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                         'savefig.dpi':300,'figure.dpi':150,'font.family':'DejaVu Sans'})
    return plt


def _save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(Path(path).with_suffix('.svg'),bbox_inches='tight',facecolor='white')
    _plotting().close(fig)


def plot_claims(summary,folder):
    plt=_plotting();folder=Path(folder)
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    if summary['scored_claims']:
        values=summary['confusion_matrix'];image=ax.imshow(values,cmap='Blues',vmin=0)
        fig.colorbar(image,ax=ax,label='Claim count')
        for i,row in enumerate(values):
            for j,value in enumerate(row):ax.text(j,i,str(value),ha='center',va='center')
        ax.set_xticks(range(3),LABELS,rotation=25,ha='right');ax.set_yticks(range(3),LABELS)
        ax.set_xlabel('Predicted label');ax.set_ylabel('Human-approved label')
    else:
        ax.text(.5,.5,'No scored human-approved claims\nAnnotations or inference pending',ha='center',va='center',transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title('Claim verification: confusion matrix')
    _save(fig,folder/'claim_verification_confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(6.5,4))
    if summary['scored_claims']:
        for j,metric in enumerate(('precision','recall','f1')):
            xs=[i+(j-1)*.24 for i in range(3)]
            values=[summary['per_class'][label][metric]['value'] for label in LABELS]
            ax.bar(xs,[v if v is not None else 0 for v in values],width=.24,label=metric)
            for x,v in zip(xs,values):
                if v is None:ax.text(x,.02,'N/A',rotation=90,ha='center')
        ax.set_xticks(range(3),LABELS);ax.set_ylim(0,1.1);ax.legend();ax.set_ylabel('Score')
    else:
        ax.text(.5,.5,'No scored human-approved claims',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off()
    ax.set_title('Claim verification: per-class metrics')
    _save(fig,folder/'claim_verification_metrics.png')


def export_claims(rows,folder,meta,*,mode,state=None,bootstrap_samples=1000):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    summary=classification_metrics(rows)
    approved=[r for r in rows if r.get('annotation_status')=='approved'
              and r.get('completion_status')=='complete' and not r.get('error')]
    paths={name:(('accuracy',) if name=='accuracy' else ('macro_f1','value'))
           for name in ('accuracy','macro_f1')}
    def number(rs,key):
        value=classification_metrics(rs)[key]
        return value['value']
    summary['confidence_intervals']={metric:cluster_interval(approved,
        lambda rs,m=metric:number(rs,m),samples=bootstrap_samples)
        for metric in ('accuracy','macro_precision','macro_recall','macro_f1','false_acceptance_rate','false_rejection_rate')}
    summary['processing_seconds']=__import__('research_statistics').describe([r.get('processing_seconds') for r in rows if not r.get('error')])
    summary['processing_seconds_ci']=cluster_interval(approved,
        lambda rs:mean(r['processing_seconds'] for r in rs) if rs else None,samples=bootstrap_samples)
    summary['evaluation_mode']=mode
    attempts=(state or {}).get('http_attempts',[])
    summary['http_attempts']=len(attempts)
    summary['token_usage_coverage_requests']=sum(bool(r.get('usage')) for r in attempts)
    summary['waiting_seconds']=sum(r.get('seconds',0) for r in (state or {}).get('wait_events',[]))
    summary['status_counts']={status:sum(r['completion_status']==status for r in rows)
                             for status in ('complete','pending','incomplete','error')}
    for label in LABELS:
        summary['per_class'][label]['confidence_intervals']={metric:cluster_interval(approved,
            lambda rs,l=label,m=metric:classification_metrics(rs)['per_class'][l][m]['value'],samples=bootstrap_samples)
            for metric in ('precision','recall','f1')}
    summary['warning']=('Provisional labels do not enter official quality metrics. Cluster intervals are exploratory; '
                        'few synthetic source documents limit generalization. API/schema errors are not predictions.')
    write_json(folder/'claim_verification_results.json',{'metadata':meta,'mode':mode,'rows':rows})
    csv_write(folder/'claim_verification_results.csv',rows)
    write_json(folder/'claim_verification_summary.json',summary)
    lines=['# Claim verification evaluation',f'Mode: **{mode}**. Quality status: {summary["quality_status"]}.',
        'Case status counts: '+str(summary['status_counts']),
        summary['warning'],'| Measure | Result |','|---|---:|']
    for name in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','completion_rate','error_rate',
                 'false_acceptance_rate','false_rejection_rate','unsupported_detection_rate','contradicted_detection_rate'):
        lines[-1]+=f'\n| {name} | {fmt(summary[name])} |'
    lines+=['| Class | Precision | Recall | F1 | Gold support |','|---|---:|---:|---:|---:|']
    for label in LABELS:
        values=summary['per_class'][label]
        lines[-1]+='\n| '+label+' | '+' | '.join(fmt(values[m]) for m in ('precision','recall','f1'))+f" | {values['support']} |"
    lines+=['## Timing and inference errors','Processing time excludes explicitly recorded pacing/backoff waits. '
        'The private checkpoint retains HTTP attempt status, actual returned token usage (when available), failed attempts and wait durations. '
        'No failed request is counted as a correct label. Undefined metrics remain N/A.',
        f"Selected claims: {len(rows)}; human-approved: {summary['approved_claims']}; scored: {summary['scored_claims']}.",
        '## Statistical interpretation','Confidence intervals resample source documents, retaining claims/questions within their document clusters. '
        'Repeated/related claims are not independent samples. No automated significance or paper-superiority claim is made.',
        '## Next step','Review the annotation CSV manually, import approved/corrected labels, then rescore saved predictions without another API call. '
        'Use a new, independently validated held-out set after tuning on these development fixtures.']
    (folder/'claim_verification_report.md').write_text('\n\n'.join(lines),encoding='utf-8')
    plot_claims(summary,folder)
    return summary


def plot_recovery(summary,folder):
    plt=_plotting();folder=Path(folder)
    graphs=[('recovery_rate_comparison.png','Model-accepted recovery (%)','failure_recovery_completed'),
        ('recovery_latency_comparison.png','Mean recovery active seconds','recovery_active_seconds'),
        ('retrieval_calls_comparison.png','Mean additional retrieval calls','retrieval_calls'),
        ('generation_calls_comparison.png','Mean additional synthesis calls','generation_calls'),
        ('groundedness_comparison.png','Mean model groundedness','final_groundedness')]
    for filename,label,metric in graphs:
        fig,ax=plt.subplots(figsize=(6.5,4))
        values=[summary[mode][metric].get('percent',summary[mode][metric].get('mean')) for mode in RECOVERY_MODES]
        if any(v is not None for v in values):
            ax.bar(range(3),[v if v is not None else 0 for v in values],color=['#777777','#4477AA','#228833'])
            for i,v in enumerate(values):
                ax.text(i,(v or 0),f'{v:.3f}' if v is not None else 'N/A',ha='center',va='bottom')
            ax.set_xticks(range(3),['No correction','Query refinement','VerdictAI']);ax.set_ylabel(label)
            ax.margins(y=.2)
        else:
            ax.text(.5,.5,'No completed applicable observations\nNo experimental values generated',
                    ha='center',va='center',transform=ax.transAxes);ax.set_axis_off()
        ax.set_title(label+'\n'+summary['experiment_category'])
        _save(fig,folder/filename)


def export_recovery(rows,folder,meta,category,*,state=None,bootstrap_samples=1000):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    summary=recovery_metrics(rows);summary['experiment_category']=category
    summary['metadata']=meta
    attempts=(state or {}).get('http_attempts',[])
    summary['actual_http_requests']=len(attempts)
    summary['actual_http_failures']=sum(r.get('error') is not None or (r.get('status') or 0)>=400 for r in attempts)
    from research_statistics import ratio
    summary['actual_http_failure_rate']=ratio(summary['actual_http_failures'],len(attempts))
    summary['token_usage_when_returned'] = ({name:sum((r.get('usage') or {}).get(name,0) for r in attempts)
        for name in ('prompt_tokens','completion_tokens','total_tokens')} if any(r.get('usage') for r in attempts) else None)
    summary['token_usage_coverage_requests']=sum(bool(r.get('usage')) for r in attempts)
    summary['waiting_seconds']=sum(r.get('seconds',0) for r in (state or {}).get('wait_events',[]))
    summary['invocation_wall_seconds']=sum(r.get('wall_seconds',0) for r in (state or {}).get('invocations',[]))
    summary['status_counts']={status:sum(r['completion_status']==status for r in rows)
                             for status in ('complete','pending','error')}
    if state:
        from datetime import datetime
        summary['calendar_elapsed_seconds']=(datetime.fromisoformat(state['updated_utc'])-
                                             datetime.fromisoformat(meta['started_utc'])).total_seconds()
    # Bootstrap paired rate/operation reductions with whole source documents retained.
    groups={}
    for row in rows:
        if row.get('completion_status')=='complete' and not row.get('error'):
            groups.setdefault(row['pair_id'],{})[row['mode']]=row
    pairs=[g for g in groups.values() if {'query_refinement','verdictai'}<=g.keys()]
    paired=[{'source_document':g['verdictai']['source_document'],
             'recovered_b':bool(g['query_refinement'].get('accepted') and g['query_refinement'].get('initial_eligible_failure')),
             'recovered_c':bool(g['verdictai'].get('accepted') and g['verdictai'].get('initial_eligible_failure')),
             'eligible':bool(g['verdictai'].get('initial_eligible_failure'))} for g in pairs]
    summary['paired_recovery_difference_ci']=cluster_interval(paired,
        lambda rs:(sum(r['recovered_c']-r['recovered_b'] for r in rs)/sum(r['eligible'] for r in rs))
        if any(r['eligible'] for r in rs) else None,samples=bootstrap_samples)
    write_json(folder/'failure_recovery_results.json',{'metadata':meta,'category':category,'rows':rows})
    csv_write(folder/'failure_recovery_results.csv',rows)
    write_json(folder/'failure_recovery_summary.json',summary)
    lines=['# Failure diagnosis and adaptive correction evaluation',f'Experiment category: **{category}**.',
        'Mode-observation status counts: '+str(summary['status_counts']),
        'Natural generations, deliberately injected drafts and scripted offline tests must never be pooled. '
        'All modes share each recorded initial draft/evidence/review; correction methods have one opportunity. '
        'Mode B and C use the same filtered corpus and production corrective-retrieval budget.',
        '| Metric | No Correction | Query Refinement | VerdictAI |','|---|---:|---:|---:|']
    for metric in ('initial_acceptance','final_acceptance','failure_recovery_completed','failure_recovery_all_attempts',
        'abstention','answer_coverage_all_attempts','initial_groundedness','final_groundedness','remaining_unsupported',
        'remaining_contradicted','correction_attempts','retrieval_calls','generation_calls','evaluation_calls',
        'recovery_active_seconds','recovery_wall_seconds','accounted_active_seconds','accounted_wall_seconds',
        'completion','api_or_evaluation_error_rate'):
        lines[-1]+='\n| '+metric+' | '+' | '.join(fmt(summary[m][metric]) for m in RECOVERY_MODES)+' |'
    for key in ('recovery_active_seconds','accounted_active_seconds'):
        for statistic in ('n','median','p95','standard_deviation'):
            lines[-1]+='\n| '+key+' '+statistic+' | '+' | '.join(fmt(summary[m][key][statistic]) for m in RECOVERY_MODES)+' |'
    lines+=['## Timing and operations',summary['quality_note'],
        'Active processing excludes enforced waits but includes failed-call processing; wall time includes waits. '
        'Shared initialization is accounted to each mode, not rerun independently. Instrumented HTTP requests '
        'include synthesis internals and retries; token counts are only provider-returned usage. Missing usage is null, not zero cost. '
        'Synthesis invocations and HTTP generation requests are distinct. Failed/incomplete pairs cannot establish speed gains.',
        '## Human review','Give only the shuffled human_evaluation_sheet CSVs to independent reviewers. Keep the PRIVATE mapping '
        'and experimental verdicts hidden. Import completed sheets for separate human-verified metrics. No reviewer annotations are fabricated.',
        '## Statistical limitations','Document-cluster bootstrap intervals and question-aggregated McNemar results are exploratory. '
        'Small synthetic samples, correlated judgments, unequal corrective actions and provider variability limit inference. '
        'No automatic significance statement is made. A faster abstention does not demonstrate faster correct answering.']
    (folder/'failure_recovery_report.md').write_text('\n\n'.join(lines),encoding='utf-8')
    if rows:blinded_sheets(rows,folder,seed=meta.get('random_seed',20261224))
    plot_recovery(summary,folder)
    return summary
