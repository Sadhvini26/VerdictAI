"""Reproduce paper figures from saved retrieval runs. No model or network calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retrieval_metrics import score_pages

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SOURCES = {
    'metadata': ROOT / 'metadata-ablation-20261215T135327556826Z.json',
    'small_decomposition': ROOT / '.runtime/evaluations/decomposition-ablation-20261215T150656452835Z.json',
    'challenge_decomposition': ROOT / '.runtime/evaluations/decomposition-ablation-20261216T154311373128Z.json',
}
METRICS = ('precision', 'recall', 'f1', 'hit', 'rr', 'returned_precision')
COLORS = ('#31688E', '#D27A20')


def checked(item, relevant, k):
    """Recompute metrics from page identities and check the stored observations."""
    calculated = score_pages(item['pages'], relevant, k)
    for key, value in calculated.items():
        if key in item and isinstance(value, (int, float)):
            if abs(item[key] - value) > 1e-10:
                raise ValueError(f'Stored and recomputed {key} differ.')
    return {**item, **calculated}


def summarize(data, kind):
    if kind == 'metadata':
        rows = [checked(r, data['cases'][r['case']]['relevant'], data['k']) for r in data['rows']]
        result = {}
        for mode in ('unfiltered', 'filtered'):
            samples = [r for r in rows if r['mode'] == mode]
            groups = [[r for r in samples if r['case'] == case and 'precision' in r]
                      for case in sorted({r['case'] for r in samples})]
            positive = [g for g in groups if g]
            negatives = [r for r in samples if 'negative_pass' in r]
            result[mode] = {key: mean(mean(r[key] for r in group) for group in positive)
                            for key in METRICS}
            result[mode].update(median_seconds=median(r['seconds'] for r in samples),
                positive_questions=len(positive), observations=len(samples),
                negative_pass_rate=mean(r['negative_pass'] for r in negatives) if negatives else None)
        return result
    result = {}
    for mode in ('before', 'after'):
        rows = [checked(r[mode], r['relevant'], data['k']) for r in data['rows']]
        positive = [r for r in rows if 'precision' in r]
        result[mode] = {key: mean(r[key] for r in positive) for key in METRICS}
        result[mode].update(mean_seconds_all=mean(r['seconds'] for r in rows),
                            positive_questions=len(positive), questions=len(rows))
    return result


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#DDDDDD', linewidth=.6)
    ax.set_axisbelow(True)


def quality_plot(summary, modes, labels, title, metrics=None):
    metrics = metrics or [('precision', 'Precision@k'), ('recall', 'Recall@k'),
                          ('f1', 'Macro F1@k'), ('returned_precision', 'Returned\nprecision')]
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    x = np.arange(len(metrics))
    for i, mode in enumerate(modes):
        values = [summary[mode][key] for key, _ in metrics]
        bars = ax.bar(x + (i-.5)*.34, values, .32, label=labels[i],
                      color=COLORS[i], edgecolor='black', linewidth=.4,
                      hatch='' if i == 0 else '//')
        ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=9)
    ax.set_xticks(x, [name for _, name in metrics])
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_ylabel('Macro score over positive questions')
    ax.set_title(title, pad=10)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
    style(ax)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT / 'paper_figures'))
    args = parser.parse_args()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif', 'font.size':10,
        'axes.titlesize':11, 'axes.labelsize':10, 'legend.fontsize':9,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none'})
    data = {kind: json.loads(path.read_text(encoding='utf-8')) for kind, path in SOURCES.items()}
    summaries = {kind: summarize(item, kind) for kind, item in data.items()}
    produced = []

    def save(fig, name):
        fig.tight_layout()
        for suffix in ('.png', '.pdf', '.svg'):
            path = folder / (name + suffix)
            fig.savefig(path, dpi=600, bbox_inches='tight', facecolor='white')
            produced.append(path)
        plt.close(fig)

    save(quality_plot(summaries['metadata'], ('unfiltered','filtered'),
         ('Unfiltered','Metadata filtered'), 'Metadata filtering (k = 3)'),
         'fig1_metadata_retrieval_quality')
    save(quality_plot(summaries['challenge_decomposition'], ('before','after'),
         ('Original query','Revised decomposition'), 'Longer synthetic records (k = 6)',
         [('precision','Precision@6'),('recall','Recall@6'),('f1','Macro F1@6'),('rr','MRR@6')]),
         'fig2_decomposition_retrieval_quality')

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.8))
    meta = summaries['metadata']; challenge = summaries['challenge_decomposition']
    comparisons = [([meta[m]['median_seconds'] for m in ('unfiltered','filtered')],
                    ('Unfiltered','Filtered'), 'Metadata filtering', 'Median retrieval time (s)'),
                   ([challenge[m]['mean_seconds_all'] for m in ('before','after')],
                    ('Original\nquery','Revised\ndecomposition'), 'Challenge decomposition', 'Mean pipeline time (s)')]
    for ax, (values, names, title, ylabel) in zip(axes, comparisons):
        bars = ax.bar(range(2), values, color=COLORS, width=.55, edgecolor='black', linewidth=.4)
        bars[1].set_hatch('//')
        ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=4, fontsize=10)
        ax.set_xticks(range(2), names); ax.set_ylim(0, max(values)*1.27)
        ax.set_title(title); ax.set_ylabel(ylabel); style(ax)
    save(fig, 'fig3_retrieval_latency_tradeoffs')

    challenge_data = data['challenge_decomposition']
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    x = np.arange(len(challenge_data['rows']))
    for i, mode in enumerate(('before','after')):
        values = [score_pages(r[mode]['pages'],r['relevant'],challenge_data['k'])['recall']
                  for r in challenge_data['rows']]
        bars = ax.bar(x+(i-.5)*.36, values, .34, color=COLORS[i],
                     label=('Original query','Revised decomposition')[i],
                     hatch='' if i==0 else '//', edgecolor='black', linewidth=.4)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], fontsize=8, padding=3)
    ax.set_xticks(x, [f'Q{i+1}' for i in x]); ax.set_ylim(0,1.2)
    ax.set_yticks(np.arange(0,1.01,.2)); ax.set_ylabel('Recall@6')
    ax.set_title('Per-question recall: all seven challenge questions')
    ax.legend(loc='upper center',ncol=2,frameon=False); style(ax)
    save(fig, 'fig4_decomposition_per_question_recall')

    save(quality_plot(summaries['small_decomposition'], ('before','after'),
         ('Original query','Decomposition'), 'Small synthetic corpus: recall ceiling (k = 4)'),
         'fig5_small_corpus_no_quality_gain')

    manifest = {'status':'Historical development results; no new inference performed.',
        'aggregation':'Positive-question macro quality; repeats averaged within metadata question. Metadata latency median over all observations; decomposition latency mean over all questions.',
        'limitations':['Synthetic development data; no held-out validation.',
            'No statistical confidence intervals inferred from these summary plots.',
            'Decomposition has a larger computation budget.',
            'No verifier-accuracy or repair-latency improvement established.'],
        'sources':{kind:{'path':str(path.relative_to(ROOT)),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'k':data[kind]['k'],'models':data[kind]['models'],
            'row_count':len(data[kind]['rows'])} for kind,path in SOURCES.items()},
        'recomputed_summaries':summaries}
    manifest_path = folder/'figure_data_and_provenance.json'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8'); produced.append(manifest_path)
    csv_path = folder/'decomposition_question_mapping.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['figure_id','question','recall_before','recall_after'])
        for i,r in enumerate(challenge_data['rows'],1):
            writer.writerow([f'Q{i}',r['query'],r['before']['recall'],r['after']['recall']])
    produced.append(csv_path)
    caption_path = folder/'FIGURE_CAPTIONS.md'
    caption_path.write_text('''# Figure captions and reporting limits

Fig. 1. Metadata-filtering comparison at k = 3 on six positive synthetic questions, each repeated three times. Returned precision rises while fixed-cutoff precision, recall and F1 remain unchanged. Quality values are macro averages after averaging repeats within each question.

Fig. 2. Original-query and revised decomposition retrieval at k = 6 on seven questions over four longer synthetic records. The planner was Groq-served openai/gpt-oss-120b. The revised policy was developed on these fixtures and uses additional computation; this is not a held-out or equal-compute evaluation.

Fig. 3. Retrieval latency tradeoffs. Left: median retrieval and reranking over 21 observations per metadata mode, including the negative question. Right: mean planning/retrieval/reranking time over seven challenge questions. Index construction and answer generation are excluded. Different corpora and summary statistics are used; compare bars only within each panel. These diagnostic measurements do not establish controlled end-to-end speedups.

Fig. 4. Recall@6 for all seven challenge questions, including questions with unchanged recall. Question text is provided in decomposition_question_mapping.csv. No difficult or unfavorable questions were removed from the source run.

Fig. 5. Decomposition on the small corpus at k = 4, macro-averaged over nine positive questions. Both modes already attain full labeled recall. Decomposition does not improve these quality metrics; mean time over all eleven questions rises from 4.018 to 5.712 seconds.

All figures are derived from saved JSON page identities and labels, with stored metrics checked against recomputation. No new API calls or experiments are made. PNGs are 600 DPI; PDF and SVG are vector alternatives. Axis origins are zero. Error bars are omitted because these plots do not establish statistical uncertainty or significance. Source hashes and numerical data are in figure_data_and_provenance.json.

There is no graph claiming improved verifier accuracy or faster successful diagnosis: completed independently annotated accuracy data and a completed repair-required comparison are unavailable. Candidate labels, offline tests and model acceptance must not be substituted for those measurements.
''',encoding='utf-8'); produced.append(caption_path)
    archive=folder/'verdictai_paper_figures.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in produced:bundle.write(path,path.name)
    print(json.dumps({'output':str(folder),'figure_count':5,'dpi':600,
                      'archive':str(archive),'new_api_calls':0},indent=2))


if __name__ == '__main__':
    main()
