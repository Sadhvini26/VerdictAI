"""Patch the already installed Enhancement 1; never rerun the original patch."""
import ast
from pathlib import Path


def patch(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Cannot locate unique anchor: ' + old[:100])
        source = source.replace(old, new, 1)
    replace('from evaluation import evaluate_response', 'from metadata_extraction import inspect_pdfs, approve_review\nfrom evaluation import evaluate_response')
    replace('def process_pdf(files: list[Any] | None) -> str:', '''def review_metadata(files, use_groq):
    try:
        paths = _safe_pdf_paths(files)
        complete = None
        if use_groq:
            llm = Groq(model=GROQ_MODEL, api_key=_require("GROQ_API_KEY"))
            complete = lambda prompt: llm.complete(prompt).text
        reviewed, state, warnings = inspect_pdfs(paths, load_metadata_catalog(), complete)
        status = "Review all fields before indexing. Unknown values may remain null."
        if warnings:
            status += "\\n\\n" + "\\n".join(warnings)
        return json.dumps(reviewed, indent=2, ensure_ascii=False), state, False, status
    except Exception as exc:
        LOGGER.exception("Metadata extraction failed")
        return "", None, False, f"Metadata extraction failed: {exc}"


def process_pdf(files: list[Any] | None, reviewed_json="", review_state=None, confirmed=False) -> str:''')
    replace('import logging', 'import json\nimport logging')
    # Replace ingestion up to chunking, accepting either original loader or earlier debug edits.
    start = source.index('        paths = _safe_pdf_paths(files)', source.index('def process_pdf('))
    end = source.index('        base_nodes = SentenceSplitter(', start)
    source = source[:start] + '''        paths = _safe_pdf_paths(files)
        files_by_name, approved = approve_review(paths, reviewed_json, review_state, confirmed)
        _, embedding = _initialize_models()
        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        copied = []
        documents = []
        for name, data in files_by_name.items():
            destination = UPLOAD_DIR / name
            destination.write_bytes(data)
            copied.append(destination)
            pages = SimpleDirectoryReader(input_files=[str(destination)]).load_data(num_workers=1)
            for page in pages:
                page.metadata["file_name"] = name
                page.metadata["file_path"] = str(destination)
            documents.extend(pages)
        metadata_catalog = approved
        documents = attach_metadata(documents, metadata_catalog)
''' + source[end:]
    replace('    upload_button.click(process_pdf, inputs=pdf_input, outputs=upload_output)', '''    use_groq = gr.Checkbox(label="Allow Groq to read PDF excerpts for metadata extraction", value=False)
    extract_button = gr.Button("Extract metadata")
    metadata_review = gr.Textbox(label="Review and edit metadata (JSON)", lines=16)
    review_state = gr.State(None)
    confirmed = gr.Checkbox(label="I reviewed the metadata against the PDFs", value=False)
    review_status = gr.Textbox(label="Metadata review status", interactive=False, lines=4)
    extract_button.click(review_metadata, inputs=[pdf_input, use_groq],
                         outputs=[metadata_review, review_state, confirmed, review_status])
    pdf_input.change(lambda: ("", None, False, "Extract metadata for the current PDFs."),
                     outputs=[metadata_review, review_state, confirmed, review_status])
    metadata_review.input(lambda: False, outputs=confirmed)
    upload_button.click(process_pdf, inputs=[pdf_input, metadata_review, review_state, confirmed],
                        outputs=upload_output)''')
    replace('gr.Button("Upload and index")', 'gr.Button("Confirm and index")')
    ast.parse(source)
    return source


def main():
    path = Path('app.py')
    backup = Path('app.step1b.py.bak')
    if backup.exists():
        raise SystemExit('Backup already exists; refusing to apply twice.')
    original = path.read_text(encoding='utf-8')
    if 'select_nodes(' not in original or 'metadata_catalog' not in original:
        raise SystemExit('Enhancement 1 must be installed first.')
    updated = patch(original)
    backup.write_text(original, encoding='utf-8')
    path.write_text(updated, encoding='utf-8')
    print('Patched app.py; original saved to app.step1b.py.bak')

if __name__ == '__main__':
    main()
