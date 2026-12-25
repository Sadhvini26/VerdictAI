"""Paired, page-level retrieval ablation for labelled corpora."""

from statistics import mean, median
from time import perf_counter

from retrieval_metrics import page_ids, score_pages, validate_k


METRICS = ('precision', 'recall', 'f1', 'hit', 'rr', 'returned_precision')


def compare_retrieval(cases, retrieve, k=3, repetitions=3, timer=perf_counter):
    """Compare identical retrieval pipelines with metadata filtering toggled.

    The caller prepares both indexes before invoking this function. Time covers
    retrieval and reranking; setup, generation and evaluation are excluded.
    """
    validate_k(k)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('Repetitions must be a positive integer.')
    rows = []
    for case_index, case in enumerate(cases):
        for repeat in range(repetitions):
            modes = ('unfiltered', 'filtered') if (case_index + repeat) % 2 == 0 else ('filtered', 'unfiltered')
            for mode in modes:
                start = timer()
                nodes = retrieve(case['query'], mode == 'filtered')
                seconds = timer() - start
                pages = page_ids(nodes)[:k]
                rows.append({'case': case_index, 'query': case['query'], 'repeat': repeat + 1,
                             'mode': mode, 'pages': pages, 'seconds': seconds,
                             **score_pages(pages, case['relevant'], k)})
    return rows


def summarize(rows):
    """Average repeats per query first, then macro-average positive queries."""
    result = {}
    for mode in ('unfiltered', 'filtered'):
        samples = [row for row in rows if row['mode'] == mode]
        case_ids = sorted({row['case'] for row in samples})
        positive = [[row for row in samples if row['case'] == case and 'precision' in row]
                    for case in case_ids]
        positive = [group for group in positive if group]
        negatives = [row for row in samples if 'negative_pass' in row]
        result[mode] = {metric: mean(mean(row[metric] for row in group) for group in positive)
                        for metric in METRICS} if positive else {}
        result[mode].update(positive_queries=len(positive),
                            negative_pass_rate=mean(row['negative_pass'] for row in negatives) if negatives else None,
                            median_seconds=median(row['seconds'] for row in samples) if samples else None)
    return result


def render_comparison(rows, k, repetitions):
    from html import escape

    results = summarize(rows)
    names = {'precision': 'Precision@k', 'recall': 'Recall@k', 'f1': 'F1@k',
             'hit': 'Hit rate@k', 'rr': 'MRR@k', 'returned_precision': 'Returned precision',
             'negative_pass_rate': 'Negative-query pass rate', 'median_seconds': 'Median retrieval seconds'}
    lines = [f'## Metadata-filtering ablation (k={k}, {repetitions} paired repeats)',
             'Both modes use the same corpus, hybrid retriever, reranker, candidate limit and page cutoff. '
             'Filtered indexes are prepared before timing. Runs alternate order. '
             'Timing includes retrieval and reranking; it excludes index construction, answer generation and evaluation.',
             '', '| Metric | Unfiltered | Filtered | Filtered minus unfiltered |',
             '|---|---:|---:|---:|']
    for metric, label in names.items():
        before, after = results['unfiltered'].get(metric), results['filtered'].get(metric)
        if before is None or after is None:
            values = ('N/A', 'N/A', 'N/A')
        else:
            values = (f'{before:.3f}', f'{after:.3f}', f'{after-before:+.3f}')
        lines.append(f'| {label} | {values[0]} | {values[1]} | {values[2]} |')
    lines += ['', '### Per-run results', '| Query | Repeat | Mode | Pages | Precision | Recall | Seconds |',
              '|---|---:|---|---|---:|---:|---:|']
    for row in rows:
        pages = ', '.join(f'{name} p.{page}' for name, page in row['pages']) or 'None'
        precision = f"{row['precision']:.3f}" if 'precision' in row else 'N/A'
        recall = f"{row['recall']:.3f}" if 'recall' in row else 'N/A'
        cells = [row['query'], row['repeat'], row['mode'], pages, precision, recall,
                 f"{row['seconds']:.3f}"]
        lines.append('| ' + ' | '.join(escape(str(cell)).replace('|', '&#124;') for cell in cells) + ' |')
    lines += ['', 'Relevance labels must enumerate all relevant indexed pages. Negative queries are scored '
              'separately. These results compare metadata filtering within the current pipeline; '
              'they are not a historical comparison with the published system.']
    return '\n'.join(lines)
