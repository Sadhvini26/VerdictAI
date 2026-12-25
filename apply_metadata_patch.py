"""Apply the VerdictAI changes to the upstream main app.py. Run from repo root."""
from pathlib import Path
import ast
import textwrap

def patch(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected upstream app.py; cannot safely locate: ' + old[:100])
        source = source.replace(old, new, 1)
    replace('from evaluation import evaluate_response', '''from metadata_filter import (load_metadata_catalog, attach_metadata,
    extract_query_metadata, parse_explicit_filters, select_nodes)
from evaluation import evaluate_response''')
    replace('embed_model: HuggingFaceEmbedding | None = None', '''embed_model: HuggingFaceEmbedding | None = None
corpus_base_nodes = []
corpus_all_nodes = []
metadata_catalog = {}''')
    start = source.index('        node_dict = {node.node_id: node for node in all_nodes}')
    end = source.index('        return f"Indexed', start)
    block = textwrap.dedent(source[start:end])
    block = block.replace('query_engine = RetrieverQueryEngine.from_args(', 'engine = RetrieverQueryEngine.from_args(').replace('query_engine.update_prompts(', 'engine.update_prompts(')
    helper = 'def build_query_engine(base_nodes, all_nodes, embedding):\n' + textwrap.indent(block, '    ') + '    return engine\n\n\n'
    source = source[:start] + '''        corpus_base_nodes = base_nodes
        corpus_all_nodes = all_nodes
        query_engine = build_query_engine(base_nodes, all_nodes, embedding)
''' + source[end:]
    replace('def process_pdf(files:', helper + 'def process_pdf(files:')
    replace('    global query_engine\n    try:', '    global query_engine, corpus_base_nodes, corpus_all_nodes, metadata_catalog\n    try:')
    replace('        base_nodes = SentenceSplitter(', '''        metadata_catalog = load_metadata_catalog()
        documents = attach_metadata(documents, metadata_catalog)
        base_nodes = SentenceSplitter(''')
    replace('        query_engine = None\n        return f"Indexing failed:', '''        query_engine = None
        corpus_base_nodes = []
        corpus_all_nodes = []
        metadata_catalog = {}
        return f"Indexing failed:''')
    replace('def _query_and_evaluate(query: str)', 'def _query_and_evaluate(query: str, engine=None)')
    replace('    assert query_engine is not None\n    response = query_engine.query(query)', '    engine = engine if engine is not None else query_engine\n    assert engine is not None\n    response = engine.query(query)')
    replace('def query_model(user_query: str) -> str:', 'def query_model(user_query: str, explicit_filters: str = "") -> str:')
    replace('    outcome = run_feedback_loop(', '''    try:
        filters = extract_query_metadata(query, metadata_catalog)
        filters.update(parse_explicit_filters(explicit_filters))
        base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
        LOGGER.info("Metadata filters=%s; eligible base chunks=%s/%s", filters, len(base), len(corpus_base_nodes))
        if not base:
            return f"Insufficient context: no documents match metadata filters {filters}."
        active_engine = (build_query_engine(base, children, embed_model)
                         if filters and len(base) != len(corpus_base_nodes) else query_engine)
    except Exception as exc:
        LOGGER.exception("Metadata filtering failed")
        return f"Metadata filtering failed: {exc}"

    outcome = run_feedback_loop(''')
    replace('        run_once=_query_and_evaluate,', '        run_once=lambda q: _query_and_evaluate(q, active_engine),')
    replace('    submit_button = gr.Button("Ask")', '''    metadata_input = gr.Textbox(label="Optional explicit metadata filters (JSON)",
                                placeholder='{"court": "Supreme Court", "year": 2017}')
    submit_button = gr.Button("Ask")''')
    replace('submit_button.click(query_model, inputs=user_query,', 'submit_button.click(query_model, inputs=[user_query, metadata_input],')
    replace('user_query.submit(query_model, inputs=user_query,', 'user_query.submit(query_model, inputs=[user_query, metadata_input],')
    ast.parse(source)
    return source

def main():
    path = Path('app.py')
    backup = Path('app.baseline.py.bak')
    original = path.read_text(encoding='utf-8')
    updated = patch(original)
    if backup.exists():
        raise SystemExit('Backup already exists; refusing to overwrite it.')
    backup.write_text(original, encoding='utf-8')
    path.write_text(updated, encoding='utf-8')
    print('Patched app.py; original saved to app.baseline.py.bak')

if __name__ == '__main__':
    main()
