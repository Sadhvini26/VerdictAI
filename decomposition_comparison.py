"""Paired, same-corpus retrieval evaluation; no answer generation or gold leakage."""
from html import escape
from statistics import mean
from time import perf_counter
from collections import Counter

from query_decomposition import QueryPlan, decompose_query
from retrieval_metrics import page_ids, score_pages, validate_k, normalize_page


METRICS = ('precision', 'recall', 'f1', 'hit', 'rr', 'returned_precision')


def compare_retrieval(cases, prepare, retrieve, k=3, planner=decompose_query):
    """prepare runs once per question, outside both timers; only planner sees query."""
    validate_k(k)
    rows = []
    for index, case in enumerate(cases):
        context = prepare(case['query'])
        pair = {}
        # Alternate execution order to reduce systematic first-run advantage.
        modes = ('before', 'after') if index % 2 == 0 else ('after', 'before')
        for mode in modes:
            start = perf_counter()
            plan = (planner(case['query']) if mode == 'after' and context is not None
                    else QueryPlan(status='skipped_no_matches') if context is None else QueryPlan())
            result = retrieve(context, case['query'], plan) if context is not None else []
            nodes, diagnostics = result if isinstance(result, tuple) else (result, {})
            pages = page_ids(nodes)[:k]
            elapsed = perf_counter() - start
            pair[mode] = dict(pages=pages, seconds=elapsed, plan=plan.as_dict(),
                              **score_pages(pages, case['relevant'], k))
            if 'candidate_pages' in diagnostics:
                candidates = diagnostics['candidate_pages']
                pair[mode]['candidate_pages'] = candidates
                gold = set(map(normalize_page, case['relevant']))
                pair[mode]['candidate_recall'] = (
                    len(set(map(normalize_page, candidates)) & gold) / len(gold)
                    if gold else None)
        rows.append(dict(query=case['query'], relevant=case['relevant'], **pair))
    return rows


def render_comparison(rows, k):
    def safe(text):
        return escape(str(text)).replace('|', '&#124;').replace('\n', ' ').replace('\r', ' ')
    positives = [r for r in rows if 'precision' in r['before']]
    lines = [f'## Before vs after query decomposition (k={k})',
        'Before: original query only. After: original query plus up to three subqueries, '
        'merged, reranked, and selected with limited coverage for each subquery. Both use the same metadata-filtered '
        'corpus, candidate limit per retrieval, relevance labels and final unique-page limit.',
        'After can perform up to four hybrid retrievals and one planner call; compute budgets are not equal. '
        'The merged rerank pool is capped at the baseline candidate limit, with candidates drawn from each query. '
        'After also reranks up to eight candidates per subquery, so its reranking budget is larger. '
        'Changes may be positive, zero or negative. This is a rerun of the previous pipeline, not a historical measurement.',
        '', '| Metric | Before | After | Change (after - before) |', '|---|---:|---:|---:|']
    labels = ('Precision@k', 'Recall@k', 'F1@k', 'Hit rate@k', 'MRR@k', 'Returned precision')
    for key, label in zip(METRICS, labels):
        if positives:
            before, after = (mean(r[mode][key] for r in positives) for mode in ('before','after'))
            lines.append(f'| {label} | {before:.3f} | {after:.3f} | {after-before:+.3f} |')
    if rows:
        before, after = (mean(r[mode]['seconds'] for r in rows) for mode in ('before','after'))
        lines.append(f'| Mean seconds (all queries) | {before:.2f} | {after:.2f} | {after-before:+.2f} |')
    ceiling_count = sum(r['before']['tp'] == min(k, len(set(map(normalize_page, r['relevant']))))
                        for r in positives)
    statuses = Counter(r['after']['plan']['status'] for r in rows)
    lines += ['', f'Baseline already reaches the labelled recall ceiling at k={k} for '
              f'{ceiling_count}/{len(positives)} positive queries. Those queries cannot improve recall at this k.',
              'Planner outcomes: ' + ', '.join(f'{safe(status)}={count}' for status,count in sorted(statuses.items()))]
    lines += ['', 'Precision@k divides by k, including missing slots. Returned precision divides by actual pages returned. '
        'Metric averages exclude negative queries. F1 is averaged per query. '
        'Timing includes decomposition but excludes index construction; single runs with alternating order '
        'are diagnostic, not controlled latency measurements. Candidate recall counts relevant pages in the merged pool '
        'before reranking and does not use labels to select pages.', '', '### Per-query comparison',
        '| Query | Before P / R | After P / R | After candidate recall | Recall change | Seconds before / after |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        b, a = row['before'], row['after']
        candidate_recall = a.get('candidate_recall')
        candidate_text = f'{candidate_recall:.3f}' if candidate_recall is not None else 'N/A'
        if 'precision' in b:
            lines.append(f"| {safe(row['query'])} | {b['precision']:.3f} / {b['recall']:.3f} | "
                         f"{a['precision']:.3f} / {a['recall']:.3f} | {candidate_text} | "
                         f"{a['recall']-b['recall']:+.3f} | {b['seconds']:.2f} / {a['seconds']:.2f} |")
        else:
            lines.append(f"| {safe(row['query'])} | {'PASS' if b['negative_pass'] else 'FAIL'} | "
                         f"{'PASS' if a['negative_pass'] else 'FAIL'} | {candidate_text} | N/A | "
                         f"{b['seconds']:.2f} / {a['seconds']:.2f} |")
    lines += ['', '### Retrieval traces']
    for row in rows:
        lines += ['', '**' + safe(row['query']) + '**']
        for mode in ('before', 'after'):
            item = row[mode]
            pages = ', '.join(f'{name} p.{page}' for name,page in item['pages']) or 'None'
            lines.append(f'- {mode.title()} pages: {safe(pages)}')
        plan = row['after']['plan']
        lines.append('- Planner status: ' + safe(plan['status']))
        lines.extend('- Subquery: ' + safe(q) for q in plan['subqueries'])
        if plan['warning']:
            lines.append('- ' + safe(plan['warning']))
    lines += ['', 'No answer-quality improvement is measured here. Gold page labels are never passed to the planner. '
        f'At k={k}, a query with more than {k} relevant pages cannot reach full recall. '
        'Use the same larger k for both modes when studying broader evidence coverage.']
    return '\n'.join(lines)
