"""Request-local evidence provenance and presentation; no extra API calls."""
import copy
import json
import math
import re
from contextvars import ContextVar
from html import escape

_trace = ContextVar('retrieval_trace', default=None)


def record_retrieval(sparse_nodes, dense_nodes):
    trace = _trace.get()
    if trace is None:
        return
    for method, nodes in [('BM25', sparse_nodes), ('DPR', dense_nodes)]:
        for scored in nodes:
            trace.setdefault(scored.node.node_id, set()).add(method)


def collect_evidence(nodes, trace):
    records = []
    for rank, scored in enumerate(nodes, 1):
        node = scored.node
        meta = node.metadata or {}
        score = scored.score
        records.append(dict(id=f'E{rank}', rank=rank, node_id=node.node_id,
            filename=meta.get('file_name') or meta.get('filename') or 'uploaded PDF',
            page=meta.get('page_label', meta.get('page_number')),
            case=meta.get('case'), topic=meta.get('topic'),
            methods=sorted(trace.get(node.node_id, ())),
            score=float(score) if score is not None and math.isfinite(float(score)) else None,
            text=node.get_content()))
    return records


def query_with_evidence(engine, query, filters=None):
    from llama_index.core.schema import QueryBundle
    bundle = QueryBundle(query_str=query)
    trace = {}
    token = _trace.set(trace)
    try:
        nodes = engine.retrieve(bundle)
    finally:
        _trace.reset(token)
    records = collect_evidence(nodes, trace)
    # Clone after reranking: never mutate indexed nodes or their embeddings.
    labelled = copy.deepcopy(nodes)
    for scored, record in zip(labelled, records):
        scored.node.set_content(f"[{record['id']}]\n{record['text']}")
    response = engine.synthesize(bundle, labelled)
    response.source_nodes = nodes  # evaluator sees original, unmodified evidence
    metadata = dict(response.metadata or {})
    metadata['verdictai_evidence'] = records
    metadata['verdictai_filters'] = copy.deepcopy(filters or {})
    metadata['verdictai_query'] = query
    response.metadata = metadata
    return response


def citation_status(answer, records):
    ids = set(re.findall(r'\[E\d+\]', str(answer)))
    valid = {f"[{r['id']}]" for r in records}
    return sorted(ids & valid), sorted(ids - valid)


def render_evidence(response):
    meta = getattr(response, 'metadata', None) or {}
    if 'verdictai_evidence' not in meta:
        return ''
    records = meta['verdictai_evidence']
    cited, unknown = citation_status(response, records)
    def safe(value):
        # Escape HTML and Markdown punctuation in untrusted PDF content.
        return re.sub(r'([\\`*_\[\]#|])', r'\\\1', escape(str(value)))
    lines = ['### Retrieval explanation',
             '**Retrieval query:** ' + safe(meta.get('verdictai_query', '')),
             '**Applied metadata filters:** ' + safe(json.dumps(meta.get('verdictai_filters', {}), ensure_ascii=False)),
             '**Citation ID check:** ' + ('Unknown IDs: ' + safe(', '.join(unknown)) if unknown else ('All cited IDs exist.' if cited else 'No inline evidence IDs found.')),
             'Citation ID checks do not verify claim support. Scores are raw reranker scores, not confidence probabilities.']
    for r in records:
        score = 'unavailable' if r['score'] is None else f"{r['score']:.4f}"
        methods = ' + '.join(r['methods']) or 'not tracked'
        lines += [f"#### [{r['id']}] — {safe(r['filename'])}, page {safe(r['page'] if r['page'] is not None else 'unknown')}",
                  f"Rank: {r['rank']} · Retrieval: {methods} · Reranker score: {score}",
                  'Case: ' + safe(r['case'] or 'unknown'),
                  'Topic: ' + safe(r['topic'] or 'unknown'),
                  '\n'.join('> ' + safe(line) for line in r['text'].splitlines()), '']
    if not records:
        lines.append('No evidence passages retrieved.')
    return '\n\n'.join(lines)
