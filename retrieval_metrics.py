"""Page-level retrieval benchmark; independent of answer generation."""
import json
import hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter
from html import escape


def validate_k(k):
    if type(k) is not int or k < 1:
        raise ValueError('k must be a positive integer')


def normalize_page(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Each relevant page must be [filename, page label].')
    name, page = value
    if not isinstance(name, str) or not name.strip() or isinstance(page, bool) or not isinstance(page, (str, int)) or not str(page).strip():
        raise ValueError('Page references require a filename and a non-empty page label.')
    return (Path(name.replace('\\', '/')).name, str(page).strip())


def page_ids(nodes):
    result = []
    for item in nodes:
        node = getattr(item, 'node', item)
        m = node.metadata
        name = m.get('file_name') or m.get('filename')
        page = m.get('page_label')
        if page is None or page == '':
            page = m.get('page_number')
        if not name or page is None:
            raise ValueError('Retrieved node is missing filename or page metadata')
        key = normalize_page((name, page))
        if key not in result:
            result.append(key)
    return result


def unique_page_nodes(nodes, k):
    """Keep the highest-ranked chunk for each of the first k distinct pages."""
    validate_k(k)
    result, seen = [], set()
    for node in nodes:
        key = page_ids([node])[0]
        if key not in seen:
            result.append(node)
            seen.add(key)
            if len(result) == k:
                break
    return result


def score_pages(retrieved, relevant, k=3):
    validate_k(k)
    ranked = list(dict.fromkeys(map(normalize_page, retrieved)))[:k]
    gold = set(map(normalize_page, relevant))
    if not gold:
        return {'negative_pass': not ranked, 'returned': len(ranked)}
    tp = len(set(ranked) & gold)
    p = tp / k
    r = tp / len(gold)
    return {'precision': p, 'recall': r, 'f1': 2*p*r/(p+r) if p+r else 0.0,
            'hit': float(tp > 0), 'rr': next((1/i for i,x in enumerate(ranked,1) if x in gold),0.0),
            'returned_precision': tp/len(ranked) if ranked else 0.0,
            'returned': len(ranked), 'tp': tp}


def load_benchmark(path=None):
    return json.loads(Path(path or Path(__file__).with_name('retrieval_benchmark.json')).read_text(encoding='utf-8'))


def validate_corpus(upload_dir, base_nodes, benchmark):
    available = set(page_ids(base_nodes))
    if not available:
        raise ValueError('Index PDFs before running a benchmark.')
    if not isinstance(benchmark, dict) or not isinstance(benchmark.get('cases'), list) or not benchmark['cases']:
        raise ValueError('Benchmark must contain a non-empty cases list.')
    for case in benchmark['cases']:
        if not isinstance(case, dict) or not isinstance(case.get('query'), str) or not case['query'].strip() or not isinstance(case.get('relevant'), list):
            raise ValueError('Each case requires a non-empty query and a relevant page list (empty only for negative queries).')
        gold = set(map(normalize_page, case['relevant']))
        if gold - available:
            raise ValueError(f'Relevant pages are not indexed: {sorted(gold - available)}')
    expected = benchmark.get('sha256', {})
    if not isinstance(expected, dict):
        raise ValueError('sha256 must map filenames to content hashes.')
    if expected and {p[0] for p in available} != set(expected):
        raise ValueError('Indexed filenames do not match the benchmark corpus.')
    for name, digest in expected.items():
        path = Path(upload_dir) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Benchmark PDF content mismatch: {name}. Re-index the original PDFs.')


def run_benchmark(cases, retrieve, k=3):
    validate_k(k)
    rows = []
    for case in cases:
        for mode in ('unfiltered', 'filtered'):
            start = perf_counter()
            pages = page_ids(retrieve(case['query'], mode == 'filtered'))[:k]
            elapsed = perf_counter() - start
            rows.append({'query': case['query'], 'mode': mode, 'pages': pages,
                         'seconds': elapsed, **score_pages(pages, case['relevant'], k)})
    return rows


def render_report(rows, k=3):
    def cell(value):
        return escape(str(value)).replace('|', '&#124;').replace('\n', ' ').replace('\r', ' ')
    lines = [f'## Page-level retrieval benchmark (k={k})',
             'Precision@k uses a fixed k denominator; returned precision uses actual unique pages returned. Missing slots count as misses. Negative queries are evaluated separately.',
             'Pages are ranked by their highest-scoring retrieved chunk. Metrics cover the hybrid candidate pool, not an exhaustive ranking of every page. Averages are macro averages over positive queries; relevance labels must enumerate all relevant pages in the indexed corpus.',
             '', '| Mode | Precision@k | Recall@k | F1@k | Hit rate@k | MRR@k | Returned precision |',
             '|---|---:|---:|---:|---:|---:|---:|']
    keys = ('precision','recall','f1','hit','rr','returned_precision')
    for mode in ('unfiltered','filtered'):
        subset = [r for r in rows if r['mode']==mode and 'precision' in r]
        if subset:
            lines.append('| '+mode+' | '+' | '.join(f'{mean(r[x] for r in subset):.3f}' for x in keys)+' |')
    lines += ['', '### Per-query results', '| Query | Mode | Precision | Recall | Hit | RR | Retrieved pages | Seconds* |', '|---|---|---:|---:|---:|---:|---|---:|']
    for r in rows:
        pages = ', '.join(f'{n} p.{p}' for n,p in r['pages']) or 'None'
        metrics = [f'{r[x]:.3f}' for x in ('precision','recall','hit','rr')] if 'precision' in r else ['N/A']*4
        lines.append('| '+' | '.join(map(cell, [r['query'],r['mode'],*metrics,pages,f"{r['seconds']:.2f}"]))+' |')
    lines += ['', '### No-relevant-page tests']
    for r in rows:
        if 'negative_pass' in r:
            lines.append(f"- {r['query']} — {r['mode']}: {'PASS' if r['negative_pass'] else 'FAIL'} ({r['returned']} pages)")
    lines += ['', '*Diagnostic elapsed time includes filtered index construction where applicable; not a controlled latency benchmark.', 'No answer generation or LLM-based evaluation was performed.']
    return '\n'.join(lines)
