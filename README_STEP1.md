# VerdictAI — Enhancement 1: Metadata filtering

This package extends the upstream Legal Query RAG research repository (https://github.com/wahidur028/Legal-Query-RAG). It is not a standalone application. The five PDFs are synthetic research fixtures, not authentic judgments or legal advice. Keep the original repository and attribution.

## Install

1. Commit or back up any local work in the repository. Extract this ZIP and copy the contents of `verdictai_step1` into the existing `Legal-Query-RAG` root (merge `data` and `tests` folders; do not replace those folders).
2. From the repository root, run `python apply_metadata_patch.py`. It reads your existing `app.py`, checks expected source anchors and Python syntax, saves `app.baseline.py.bak`, and writes the modified `app.py`. It targets the upstream main version inspected for this package, not an already modified application. If it cannot find an anchor, it stops before writing changes. Never blindly overwrite a locally modified app.
3. Run `python -m unittest discover -s tests -p "test_metadata_filter.py" -v` (10 tests). Run `python -m py_compile app.py metadata_filter.py`.
4. With the original environment and API keys configured, run `python app.py`. Upload all five PDFs in `data/metadata_samples` together and click Upload and index.
5. Try the questions below. The terminal logs the extracted filters and eligible base chunk count. The table lists expected eligible **documents**, not chunk counts or final answer quality.

| Question | Expected eligible files |
|---|---|
| Explain privacy | privacy_2017.pdf, digital_privacy_2022.pdf |
| Supreme Court cases from 2022 | digital_privacy_2022.pdf, contract_2022.pdf |
| Privacy in India in 2017 | privacy_2017.pdf |
| Property disputes in India | property_2020.pdf |
| Explain DEMO-UK-005 | employment_2023.pdf |
| Judgments from 2099 | none; no answer generation |
| Summarize the available evidence | all five |

Optional JSON filters in the UI: `{"court":"High Court","year":2020}`. Explicit values override automatic constraints for the same fields; other automatic constraints remain. Unknown explicit values produce zero matches. Omit the optional field for automatic extraction.

## Implementation details

- The catalog is keyed by exact PDF basename. Keep names unique and manually verify the metadata of any new PDF. Unknown files remain searchable without filters but lack catalog fields. This is not automatic document metadata extraction.
- The query extractor recognizes known catalog values and standalone years. It does not understand negation, date ranges, aliases, or whether a topic/year is merely mentioned. Use the explicit field for precise filters. Multiple values in a field use OR; different fields use AND.
- The code selects base nodes and associated IndexNode children before creating BM25 and FAISS retrieval structures. It reuses the original index construction and evaluation/refinement loop. New metadata is excluded from embedding/LLM text to reduce baseline confounding; the PDFs themselves include metadata headers.
- Filtered index construction may repeat embedding work; this is a correctness-first implementation, not a latency optimization. The original no-filter engine is reused when the eligible collection is unchanged. Do not claim improved accuracy/latency without measuring it on labeled real documents.
- Only the 10 pure-Python metadata tests and syntax checks have been run here. The full LlamaIndex/FAISS/Gradio pipeline, API calls, and the patch against your local checkout have not been executed here. No requirements changes are necessary for the new module itself.

## Rollback

Restore `app.py` from `app.baseline.py.bak` (after preserving any later edits), or restore your own Git commit. The other upstream modules are unchanged.
