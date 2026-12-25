# VerdictAI Enhancement 1B — metadata extraction and review

This is an incremental update for the already installed Enhancement 1. Do not rerun apply_metadata_patch.py or replace metadata_filter.py or the test corpus.

## Install
1. Stop the app. Back up or commit your local work.
2. Copy this package's contents into the existing Legal-Query-RAG root; merge the tests directory.
3. Run `python apply_metadata_review_patch.py`. It checks expected code anchors, validates syntax, and backs up app.py as app.step1b.py.bak. If it refuses to patch, do not force it; inspect your local app.py. It replaces the PDF loading block, including earlier temporary debugging edits inside that block.
4. Run `python -m unittest discover -s tests -p "test_metadata*.py" -v` and `python -m py_compile app.py metadata_extraction.py`.
5. Start `python app.py`.

## Use
- Upload PDFs. Select **Allow Groq to read PDF excerpts for metadata extraction** only if you are permitted to send the document excerpts to the external provider. Do not upload confidential material. The existing generation pipeline also sends retrieved text to Groq.
- Click **Extract metadata**. Explicit header labels are extracted locally. If some fields are absent and the Groq checkbox is enabled, the existing Groq model fills missing fields. A malformed model response falls back to the local labels, with a warning.
- Review/edit the JSON and check the status box for warnings. Unknown scalar fields can be null; unknown topics use []. Tick **I reviewed the metadata against the PDFs**, then click **Confirm and index**. Changing the review text resets the confirmation. Changing files invalidates the review. The index is built using the exact reviewed bytes and approved metadata. The approved catalog lives in memory for the current index; legal_metadata.json is not overwritten. A fresh upload requires review again.
- Ask questions as before. Existing explicit query filters, hybrid retrieval and evaluation are unchanged.

## Test cases
1. Upload the five existing synthetic PDFs: extract with Groq disabled. The labels should match legal_metadata.json with no mismatch warnings.
2. Upload a COPY of property_2020.pdf renamed privacy_2017.pdf (do not overwrite the real fixture). Extraction should show High Court, 2020, DEMO-IND-003, Property/Land Dispute and report catalog mismatches. The proposed metadata uses the text, not the filename. If you approve the actual property labels, a 2017 filter must not select it. Prefer fixing the filename as well.
3. Upload the original sample_legal_document.pdf if available. Without Groq, only the explicit case reference is found, and other absent fields remain unknown. With Groq enabled, missing topic labels may be proposed. Check them against the PDF; do not infer a judgment year from the case ID.
4. Try confirming without reviewing, or replace a file after reviewing. Indexing must refuse.
5. Repeat the seven previous filtering scenarios with the five correctly named PDFs.

## Scope and limitations
- No new dependencies: pypdf and the LlamaIndex Groq client already appear in upstream requirements.txt. No OpenAI key is needed for metadata extraction; the old evaluator is still unchanged and may be unavailable.
- Extracts the first three pages and final page, with a 16,000-character cap for Groq. OCR and full-document metadata extraction are not implemented. The explicit-label parser is a heuristic, and the model can make errors. Human review is required; a warning is not proof of a mismatch, and a reviewer can deliberately correct labels. No automatic authenticity verification is performed.
- The file hash binds approval to exact bytes, not legal accuracy. Duplicate basenames are rejected. Approved labels replace the active in-memory query catalog, but are not persisted to disk. Query parsing limitations from Enhancement 1 remain.
- This is the existing single-user research app with global indexes, not a multi-user deployment. Filtered indexes may still rebuild during queries.
- Tested 11 new tests (actual sample PDF parsing, mismatch detection, review, hash binding, mock model callback, syntax/anchor patch fixture) and 10 previous tests. The actual Groq network call, Gradio UI, and full LlamaIndex/FAISS integration were not run here. Your local app.py may differ; the patch checks anchors and refuses mismatches before writing.

Rollback: restore app.py from app.step1b.py.bak, preserving later edits if needed.
