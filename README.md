# Legal Query RAG (LQ-RAG)

[![Validate repository](https://github.com/wahidur028/Legal-Query-RAG/actions/workflows/validate.yml/badge.svg)](https://github.com/wahidur028/Legal-Query-RAG/actions/workflows/validate.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2025.3542125-blue)](https://doi.org/10.1109/ACCESS.2025.3542125)

Research-code repository for **“Legal Query RAG,”** published in *IEEE Access* 13 (2025), 36978–36994.

LQ-RAG explicitly incorporates an agent-based iterative refinement mechanism during inference. It first generates an initial response to a user query and then utilizes an evaluation agent to assess its quality based on contextual relevance and factual grounding. If the response does not meet predefined criteria, the evaluation agent provides feedback to the prompt-engineering agent, which modifies the query to improve the next response. This iterative feedback loop continues until the evaluation scores approach optimal values. 

> **Research and safety notice:** This is a research prototype, not legal advice. It can be wrong. Do not use it as the sole basis for a legal decision, and do not upload confidential or privileged material to an untrusted deployment.

## Architecture described in the paper

Section IV, Figure 1, and Algorithms 1-3 of the paper define two connected components: a **Fine-Tuning Layer** and a **RAG Layer with recursive feedback**.

### 1. Fine-Tuning Layer

The paper first prepares two domain-adapted models before runtime retrieval begins.

**Embedding-model path**

1. Collect an unstructured legal corpus, denoted by `C_legal`.
2. Preprocess a subset, `C_sub-legal`, and divide it into manageable passages.
3. Use an LLM-based data generator to create synthetic query-context pairs, `D_synthetic`, with identifiers linking every generated query to its source passage.
4. Split the synthetic dataset into training and evaluation sets.
5. Fine-tune GIST Large Embedding v0 with Multiple Negatives Ranking Loss so matched query-context embeddings move closer while unmatched pairs move farther apart.
6. Evaluate and retain the resulting legal-domain embedding model.

**Generative-model path**

1. Prepare a legal question-answering dataset, `D_QA`, and a general instruction dataset, `D_Instr`.
2. Fine-tune LLaMA-3-8B separately on the two datasets using LoRA.
3. Linearly merge the two fine-tuned variants into the paper's Hybrid Fine-tuned Model (HFM).
4. Evaluate the merged model on domain-specific evaluation datasets.

### 2. RAG Layer and recursive feedback

1. Ingest the remaining legal corpus, `C_rem`, and convert it into document objects.
2. Split the documents into chunks, encode them with the fine-tuned embedding model, create a FAISS index, and store the index in the vector database.
3. Embed the user's legal query with the same embedding model.
4. Use the ReAct agent described in the paper to select query-engine tools.
5. Retrieve candidate passages through hybrid search: BM25 supplies lexical matches and dense passage retrieval supplies semantic matches from the vector index.
6. Combine the retrieved candidates, select the top results, and rerank them to produce `C_re-ranked`.
7. Construct a prompt from the system instructions, original user query, and reranked context.
8. Generate an initial response with the HFM.
9. Send that exact query-response-context combination to the GPT-4 evaluation agent. Using the paper's evaluation procedure, the agent measures context relevance, groundedness, and answer relevance.
10. Return the response when all bounded criteria are satisfied.
11. Otherwise, send the query and evaluation feedback to the prompt-engineering agent, produce a modified query, and repeat retrieval, reranking, generation, and evaluation until the criteria pass or the feedback budget is exhausted.

Figure 1 and the Section IV prose state that a modified query returns to the RAG pipeline and repeats retrieval and generation. Algorithm 3 presents this loop in abbreviated form without restating every retrieval operation inside the loop.

## Requirements

- Python 3.11
- A Groq API key for answer generation and query refinement
- An OpenAI API key for the TruLens evaluator
- Internet access on first run to download the embedding and reranker models
- Sufficient disk space and memory for the selected Hugging Face models
- A non-confidential PDF for smoke testing

## Installation

### Windows Command Prompt

```bat
git clone https://github.com/wahidur028/Legal-Query-RAG.git
cd Legal-Query-RAG

py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The final command must report:

```text
No broken requirements found.
```

### Linux or macOS

```bash
git clone https://github.com/wahidur028/Legal-Query-RAG.git
cd Legal-Query-RAG

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

## Deterministic validation

Run these commands after installation and before adding API keys:

```bash
python -m compileall -q app.py evaluation.py prompt.py query_agents.py research_policy.py scripts tests
python -m unittest discover -s tests -v
python scripts/audit_repository.py
```

Expected results:

- Compilation completes without output.
- The test runner ends with `Ran 10 tests` and `OK`.
- The audit may report four known duplicate-PDF groups as warnings, but must end with `Repository audit passed`.

These checks do not download models, call external APIs, index a PDF, or reproduce the paper’s experiments.

## Configure API keys

Create a local `.env` file from the provided template:

```bat
copy .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Edit `.env` and enter new or test-only credentials:

```dotenv
GROQ_API_KEY=
OPENAI_API_KEY=
```

Never commit `.env`, paste keys into an issue, or reuse a previously exposed token. `HF_TOKEN` is optional and should remain empty unless a selected Hugging Face model requires authentication.

For `GROQ_API_KEY`, an explicit value in the project's `.env` takes precedence
over an inherited environment variable. Other settings keep normal environment
precedence. Restart the application after changing credentials. Startup logs show
the key source and last four characters only; starting the server alone does not
make a Groq chat request.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq generator and query-refinement model |
| `OPENAI_EVALUATOR_MODEL` | `gpt-4o-mini` | TruLens RAG-triad evaluator model |
| `EMBEDDING_MODEL` | `avsolatorio/GIST-large-Embedding-v0` | Dense embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-large` | Cross-encoder reranker |
| `MAX_REFINEMENTS` | `2` | Maximum refined queries after the original query |
| `MIN_ANSWER_RELEVANCE` | `0.60` | Minimum required evaluator score |
| `MIN_CONTEXT_RELEVANCE` | `0.50` | Minimum required evaluator score |
| `MIN_GROUNDEDNESS` | `0.60` | Minimum required evaluator score |
| `ALLOW_UNGROUNDED_FALLBACK` | `false` | Permit a model-only fallback |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Local bind address |
| `GRADIO_SERVER_PORT` | `7860` | Local port |
| `GRADIO_SHARE` | `false` | Create a public Gradio share link |
| `GRADIO_MAX_FILE_SIZE` | `20mb` | Maximum upload size |

The embedding and reranker are downloaded from Hugging Face on first use.
After a complete download, the app loads their cached snapshots directly, so
later runs do not need to resolve `huggingface.co`. If the cache is missing or
incomplete, connect to Hugging Face once and rerun. Keep the same model IDs
for before/after research comparisons; changing models changes the experiment.

The score thresholds reproduce the original prototype’s nominal cutoffs. They are not universally validated legal-safety guarantees. Calibrate them using protected human annotations before treating them as scientific or operational decision thresholds.

## Controlled smoke test

Use new test-only API keys and a small, non-confidential PDF.

```bat
python app.py
```

Then:

1. Open `http://127.0.0.1:7860`.
2. Upload the test PDF.
3. Click **Upload and index**.
4. Confirm that the interface reports the number of indexed documents and base chunks.
5. Ask a question whose answer is clearly present in the PDF.
6. Confirm that the response includes an evaluation and retrieved source labels.
7. Ask one question that is not supported by the PDF and verify that the application refines, stops, or abstains instead of silently presenting an unsupported answer as grounded.
8. Stop the server with `Ctrl+C`.

The first run can take time because the embedding and reranker models must be downloaded. A successful launch alone is not a successful smoke test; document indexing, retrieval, generation, evaluation, and failure behavior must all be observed.

## Failure behavior

If indexing fails with Windows error 1455 (paging file too small), Windows
has insufficient available commit memory to load the configured model weights.
Close memory-heavy applications, or open **Advanced system settings > Performance
Settings > Advanced > Virtual memory** and enable a system-managed paging file
on a drive with sufficient free space. Restart Windows if requested. Start one
app server and index again. The app checks obvious shortages before mapping
cached model weights and reports recovery steps; it does not change Windows
settings or silently replace the research models.

- Missing or invalid PDFs produce an indexing error and clear the active query engine.
- Missing `GROQ_API_KEY` prevents model initialization.
- Missing `OPENAI_API_KEY` labels the generated response as unverified.
- Evaluator failure stops refinement instead of spending more generation calls without feedback.
- Missing metrics never count as a quality pass.
- Refinement stops when the query does not change or the configured budget is exhausted.
- Unsupported answers are withheld by default unless `ALLOW_UNGROUNDED_FALLBACK=true` is explicitly enabled.

## Legal evidence evaluation and failure diagnosis

The Ask form has an optional **Legal evidence evaluation and failure diagnosis**
checkbox. When enabled, Groq extracts factual claim units from the generated
answer and assesses each against numbered retrieved passages. The app validates
the passage IDs and the review structure, checks answer relevance and context
relevance, and accepts the answer only when every claim is marked supported and
all configured thresholds pass. This is model-assisted evidence checking, not
verification of legal correctness or completeness. Passage IDs are validated;
whether a passage truly supports a paraphrase remains a model judgment.
An additional audit checks causal and absence wording in the original answer,
even when claim extraction splits the wording into separate facts. It requires
an exact source quote and explicit model confirmation of the relationship or
scope; missing or invalid audit evidence marks that statement unsupported.
This adds a model call when such wording is detected. Quote matching validates
the text location; semantic support still depends on the model assessment.
The stricter audit replaces a duplicate claim verdict and controls the final
feedback. Unsupported causal or absence wording triggers direct revision.
When all claims pass but relevance scores are low, a separate review checks
whether the answer corrects a false premise. This reassessment requires a
matching source quote and does not override rejected claim-support verdicts.
If relevance remains low, a separate false-premise decision can accept a
supported correction. It requires exact text anchors in the question, answer
and retrieved passage, plus confirmation that all requested parts are resolved.
The UI reports this acceptance basis explicitly and retains the original
numeric scores. This classification remains a model judgment; exact text
matching validates the cited text, not the semantic contradiction itself.

`failure_diagnosis.py` chooses a bounded action from the review. With sufficient,
relevant context, unsupported or contradicted answer text is repaired directly.
`claim_repair.py` first rebuilds the answer using only supported claims with
valid passage references. Rejected claims are removed and no new free-form
sentences are generated. If there are no reusable supported claims, the fallback
selects exact source excerpts and validates each quote. Weak or insufficient
context can trigger one additional search in the same filtered index, followed
by an excerpt-based answer. Every repair is reviewed again; deleting an
unsupported clause does not automatically establish that the question is fully
answered.
Unavailable evaluation or an unresolved failure withholds the answer. The UI
shows the claim verdicts, diagnosis and action. At most one correction cycle is
performed. Uncheck the box to use the existing TruLens evaluation path.
The current diagnosis policy version is `2026-12-21.2`.
Version `2026-12-21.2` adds one bounded format-repair retry for malformed
context responses, preserving quote validation and recording each attempt.
Provider failures and valid insufficiency decisions do not get that retry.
Stage-specific error details distinguish failed second reviews from shared
context failures. A valid empty source selection is an abstention rather
than a parser error; it can still be a false rejection under human review.
The active implementation uses `legal_review_agent.py` and
`failure_diagnosis.py`; the older `legal_evaluation_agent.py` and its patch
script are retained as historical files and are not called by the Ask path.

## Failure diagnosis latency check

Run `python app.py`, index the PDFs, and use **Failure diagnosis latency check**.
Enter one answerable question and start with one paired repeat. Both methods
share the initial draft, evidence and claim review. One query-refinement cycle
is compared with one targeted-diagnosis correction. Decomposition is disabled;
index construction is outside timing. The method order alternates over repeats.

Measured times and diagnostic drafts are saved in `.runtime/latency/`. Shared
initialization time is assigned to both modes and added to their recovery time.
These are component-accounted times, not independent end-to-end deployment runs.
Helper counts exclude synthesis internals and SDK retries. Failed or incomplete
pairs are retained but excluded from timing averages. Rate limits stop the run.

Diagnosis may save unnecessary retrieval and regeneration when evidence already
suffices, but extra reviews can also increase latency. A question that needs no
correction cannot demonstrate recovery savings. Check final answers and model
acceptance alongside timings; faster abstention is not faster correct answering.
Model acceptance is not an independent quality score or legal verification.

The answer-policy paper comparisons, three-way experiments, candidate datasets,
review-packet scoring and special full-run launcher have been removed. User
downloads and saved runtime results are retained as records; the application
no longer resumes or scores those experiments.

## Repository layout

```text
.
├── app.py                         # Gradio UI and RAG orchestration
├── evaluation.py                  # Direct TruLens RAG-triad evaluation
├── query_agents.py                # Groq query refinement and optional fallback
├── prompt.py                      # Document-grounded synthesis prompt
├── research_policy.py             # Pure threshold and feedback-loop logic
├── requirements.txt               # Direct and compatibility dependency pins
├── notebooks/                     # Historical demonstration and fine-tuning notebooks
├── data/                          # Bundled PDFs and dataset documentation
├── scripts/audit_repository.py    # Repository safety and structure audit
├── tests/test_evaluation.py       # Direct-evaluation regression tests
├── tests/test_research_policy.py  # Feedback-policy regression tests
└── .github/workflows/validate.yml # GitHub Actions validation workflow
```

Runtime uploads, local API keys, virtual environments, caches, and model files must remain outside version control.

## Reproducibility boundary

This repository currently supports inspection and testing of the repaired demonstration pipeline. It does **not** yet provide an independent, one-command reconstruction of every table and figure in the paper.

Publication-grade reproduction additionally requires:

- Dataset provenance, licenses, checksums, and immutable data splits
- Exact model checkpoints and Hugging Face revisions
- Training and inference configurations and random seeds
- A complete environment lock and hardware record
- Baseline implementations under matched evaluation conditions
- Raw retrieved lists, answers, evaluator outputs, latency, cost, and failure logs
- Metric scripts and prespecified statistical analysis
- A one-command benchmark runner that rebuilds tables and figures from immutable artifacts

Live Groq and OpenAI outputs are not bit-for-bit reproducible because hosted models and provider infrastructure can change. Record model names, prompts, configuration, dates, and raw responses for every formal experiment. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the detailed evidence boundary.

## Security

An earlier notebook revision contained a Hugging Face token. Removing it from the current tree or rewriting branch history does not revoke the credential or erase copies held by existing clones and forks. The token owner must revoke it at Hugging Face and inspect provider usage.

The repository audit detects several common credential formats, but automated scanning is not proof that no secret exists. See [SECURITY.md](SECURITY.md) for the incident procedure.

## Page-level retrieval evaluation

After indexing PDFs, use **Retrieval evaluation** to upload a JSON benchmark and
choose `k`. For example:

```json
{"cases": [{"query": "What does the contract say about termination?", "relevant": [["contract.pdf", "2"], ["contract.pdf", "5"]]}]}
```

Each query must list every relevant page in the indexed corpus, using the filename
and page label shown in source citations. An empty `relevant` list means the query
has no relevant page; it does not mean labels are unknown. Labels require human
review: the app cannot calculate meaningful recall for unlabelled questions.
Unknown page references and malformed cases are rejected. An optional `sha256`
object maps every corpus filename to its SHA-256 hash to pin corpus contents.
Without a custom JSON file, the bundled five-PDF synthetic benchmark is used.

Both normal queries (k=3) and benchmark queries rerank the hybrid candidate chunks
before retaining the best chunk from each of the first k distinct pages. This
changes the original top-three-chunks behavior and can change generated answers.
Each retrieval method requests up to max(5, 3*k) candidates, bounded by index size;
this is not exhaustive page ranking. The benchmark compares filtered and
unfiltered retrieval without answer generation or query refinement.

Precision@k divides relevant returned pages by k; recall@k divides them by the
total labelled relevant pages. Returned precision divides by the actual number
of unique returned pages. For two relevant pages returned at k=3, these scores
are 0.667, 1.0 and 1.0 respectively. Positive-query scores are macro averaged;
negative queries have separate pass/fail results. The report also includes F1,
Hit Rate and MRR. Synthetic benchmark results do not establish real-world legal
retrieval quality.

Query decomposition is optional in the Ask flow. It plans up to three
subquestions, searches the same metadata-filtered index for the original and
each subquestion, merges candidates, reranks them against the original
question, and reserves a small number of final pages for each subquestion.
Each subquestion reranks at most eight merged candidates. If planning fails or
produces no useful subquestions, the original
query runs alone. This can add one Groq call and up to three searches; it does
not guarantee a retrieval or answer-quality improvement.

## Context sufficiency before generation

The Ask flow retrieves pages first and asks Groq whether those passages contain
enough information to answer every part of the question. A sufficient verdict
requires citations that match the retrieved text. If evidence is missing or the
assessment fails, the app reports insufficient context without generating an
answer. Supported context is passed unchanged to answer generation and the
existing TruLens evaluation. When an initial insufficiency finding concerns a
why/how question, a focused second review checks for a directly contradicted
premise, so the answer can correct it when the passage states the opposite.
This adds one Groq call per retrieval attempt and sometimes a second review;
is a model judgment, so it should be checked against labelled questions before
using its decisions as a quality measure.

## Research comparison

Index the five PDFs in `data/metadata_samples/`, using reviewed metadata, then
open **Research comparison**. Leave the benchmark file blank for the bundled
labelled questions or upload a JSON file whose page labels cover your own indexed
corpus. Choose the same `k` for both modes and run three paired repeats. The
downloadable JSON includes the questions, page labels, corpus hashes, model
names, every retrieved page ranking, per-run timing and summary scores.

The comparison toggles metadata filtering while keeping the current hybrid
retriever, reranker, candidate limit, corpus and page cutoff fixed. Its main
table reports precision, recall, F1, hit rate and MRR differences. Negative
queries have a separate pass rate. These are paired runs of the current code,
not measurements of the earlier published system. The bundled PDFs are
synthetic fixtures, so paper claims about legal retrieval quality require a
separately labelled real corpus and a documented sampling protocol. Report
absolute scores as well as changes, including zero or negative changes.

The current experiment measures retrieval only. Use separate human labels for
answer accuracy, sufficiency decisions and legal-evaluator judgments before
making claims that those features improved answer quality.

For a harder demonstration, upload all four PDFs from
`data/decomposition_challenge/`, click **Extract metadata**, review and confirm
the extracted fields, and click **Confirm and index**. Then click **Run
decomposition comparison** with the benchmark file blank and `k=6`. The app
selects `decomposition_challenge_benchmark.json` by matching the exact PDF
hashes. The four synthetic PDFs contain 32 extractable pages, overlapping
vocabulary, and seven labelled questions. Rebuild them, if needed, with
`python tools/generate_decomposition_challenge.py`; this also regenerates the
matching benchmark hashes. They are fictional retrieval fixtures, not legal
authorities or evidence of real-world quality.

For the original five-PDF sample, a blank benchmark selects
`decomposition_benchmark.json`; set `k=4` for its four-page questions. A custom
corpus requires an uploaded benchmark JSON. The control compares the original
query with the planned query set using the same filtered index and final page
cutoff, and saves page rankings, plans and timings to JSON.
The merged candidate pool sent to the CPU reranker is capped at the same size
as the baseline pool; the decomposed mode still performs additional searches
and a planner call, plus a short reranking pass for each subquestion. The
report shows candidate recall before reranking for decomposed queries, which
helps distinguish missed search candidates from missed final rankings. On the
challenge corpus the run can take several minutes,
depending on CPU speed.
The decomposed mode can use more retrieval and model calls, so its timing and
resource costs must be reported alongside retrieval metrics. Planner failures
are shown as fallback runs. This comparison is a rerun of the current
pipeline, not a historical measurement of an earlier system.

## Release policy

Do not publish a formal release until all of the following are complete:

- The repository audit correction is committed and passes locally and in GitHub Actions.
- CI performs a real clean installation and `pip check`, not only dependency resolution.
- A deterministic offline integration test exercises the complete internal pipeline.
- A controlled live smoke test succeeds with temporary keys and a non-confidential PDF.
- Model revisions, environment information, and test evidence are recorded.
- All relevant copyright holders approve and commit an appropriate license.

## Citation

```bibtex
@ARTICLE{10887211,
  author={Wahidur, Rahman S. M. and Kim, Sumin and Choi, Haeung and Bhatti, David S. and Lee, Heung-No},
  journal={IEEE Access},
  title={Legal Query RAG},
  year={2025},
  volume={13},
  pages={36978--36994},
  doi={10.1109/ACCESS.2025.3542125}
}
```

GitHub-compatible citation metadata is provided in [CITATION.cff](CITATION.cff).

## Licensing status

This public repository does not currently contain an authorized `LICENSE` file and therefore must not be described as open source. The relevant copyright holders should agree on the licensing scope for the software, documentation, notebooks, and bundled data before a release is published. Software licenses such as Apache-2.0 or MIT do not automatically grant redistribution rights for third-party documents or datasets.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes affecting research behavior must include deterministic tests and a clear statement of their compatibility with the published method.

## Research evaluation and paper draft

See [README_RESEARCH_EVALUATION.md](README_RESEARCH_EVALUATION.md) for the optional claim-verification and three-policy recovery experiments, annotation procedures, dry runs, rate-limit checkpoints and reports. These tools reuse the application's production review and diagnosis functions. Provisional benchmark labels and dry runs are not measured accuracy or evidence of a performance improvement.

[VERDICTAI_RESEARCH_PAPER_DRAFT.md](VERDICTAI_RESEARCH_PAPER_DRAFT.md) separates inspected implementation, completed historical retrieval measurements and answer-quality experiments that remain pending. The earlier [PROJECT_APPLICATION_RESEARCH_SUMMARY.md](PROJECT_APPLICATION_RESEARCH_SUMMARY.md) and snapshot record the audit before these additional research tools were added.
