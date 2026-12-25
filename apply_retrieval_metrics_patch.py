"""Apply after Enhancement 1B, with Enhancement 2 rolled back."""
import ast
from pathlib import Path


def patch(source):
    if 'approve_review(' not in source or 'select_nodes(' not in source or 'def build_query_engine(' not in source:
        raise ValueError('Expected Enhancement 1B application.')
    if 'from explainable_retrieval import' in source:
        raise ValueError('Restore app.step2.py.bak before applying this patch.')
    anchor = 'with gr.Blocks(title="Legal Query RAG") as demo:'
    ui = '    user_query.submit(query_model, inputs=[user_query, metadata_input], outputs=response_output)'
    if source.count(anchor)!=1 or source.count(ui)!=1 or 'def benchmark_retrieval(' in source:
        raise ValueError('Unexpected app structure or already patched; no changes written.')
    helper = '''from retrieval_metrics import load_benchmark, validate_corpus, run_benchmark, render_report
from llama_index.core.schema import QueryBundle


def benchmark_retrieval():
    if query_engine is None:
        return "Index all five benchmark PDFs first."
    try:
        benchmark = load_benchmark()
        validate_corpus(UPLOAD_DIR, corpus_base_nodes, benchmark)
        def retrieve(query, filtered):
            engine = query_engine
            if filtered:
                filters = extract_query_metadata(query, metadata_catalog)
                base, children = select_nodes(corpus_base_nodes, corpus_all_nodes, filters)
                if not base:
                    return []
                if len(base) != len(corpus_base_nodes):
                    engine = build_query_engine(base, children, embed_model)
            return engine.retrieve(QueryBundle(query_str=query))
        return render_report(run_benchmark(benchmark["cases"], retrieve, k=3), k=3)
    except Exception as exc:
        LOGGER.exception("Retrieval benchmark failed")
        return f"Retrieval benchmark failed: {exc}"


'''
    source=source.replace(anchor,helper+anchor,1)
    source=source.replace(ui,ui+'''
    gr.Markdown("## Retrieval evaluation (synthetic benchmark)")
    benchmark_button = gr.Button("Run retrieval benchmark")
    benchmark_output = gr.Markdown()
    benchmark_button.click(benchmark_retrieval, outputs=benchmark_output)
''',1)
    ast.parse(source)
    return source


def main():
    path=Path('app.py'); backup=Path('app.step3.py.bak')
    if backup.exists():
        raise SystemExit('Backup exists; refusing to overwrite.')
    original=path.read_text(encoding='utf-8')
    updated=patch(original)
    backup.write_text(original,encoding='utf-8')
    path.write_text(updated,encoding='utf-8')
    print('Patched app.py; original saved to app.step3.py.bak')

if __name__=='__main__':
    main()
