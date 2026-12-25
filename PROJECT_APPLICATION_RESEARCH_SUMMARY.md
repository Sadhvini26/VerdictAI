# Legal Query RAG / VerdictAI: audited application and research summary

**Historical document notice ? 25 December 2026:** The standalone claim/recovery research evaluation tools, provisional benchmark files and diagnosis latency-comparison interface have been removed. Production claim verification and failure diagnosis remain active. Benchmark-tool and 90-claim/30-scenario descriptions below record the earlier implementation, not currently available functionality. Saved historical measurements remain unchanged.

**Audit date:** 24 December 2026.  
**Workspace:** `C:\sadh\lq\Legal-Query-RAG`.

This document describes the files and measurements currently available in this workspace. Code inspection, local dataset inspection and a fresh offline test run support the implementation statements. Historical JSON artifacts support the numerical observations explicitly attributed to them. Neither a model verdict nor a passing software test establishes legal correctness or improvement over a published system.

The accompanying `PROJECT_AUDIT_SNAPSHOT.json` records non-secret configuration, installed package versions, PDF counts/hashes, notebook inventory, source-file hashes and test results. No API keys are included.

## 1. Project purpose and contribution boundary

The application is a legal-document question-answering prototype. A user uploads text-bearing PDFs, reviews document metadata, indexes the documents and asks questions. The system retrieves passages, checks whether they answer the question, generates a response, evaluates answer claims against the passages and optionally performs one diagnosis-directed correction. It returns an accepted response, a correction of a false premise, an insufficiency message, or a withheld-answer/evaluation-error message.

The current implementation combines:

1. Human-reviewed legal metadata extraction and filtering before retrieval.
2. Page-preserving PDF extraction and hierarchical text chunking.
3. BM25 and dense retrieval, with cross-encoder reranking.
4. Optional decomposition of complex questions and diversified evidence selection.
5. An evidence-based context sufficiency gate before generation.
6. Model-assisted claim extraction and claim-support review.
7. Additional checks for selected causal and absence assertions.
8. Deterministic failure diagnosis and bounded repair/retrieval.
9. Page-level retrieval evaluation and a focused recovery-latency diagnostic.

The repository is associated with the article identified in `CITATION.cff` as *Legal Query RAG*, IEEE Access, 2025, volume 13, pages 36978–36994, DOI `10.1109/ACCESS.2025.3542125`. This is the repository's citation metadata. The current audit does not independently reproduce the article's training or reported results.

In particular, the application does not currently execute the paper-described fine-tuning and model-merging pipeline, deploy its historical custom checkpoints, use a ReAct agent in the active Ask path, or require GPT-4 for the default claim-review path. Literature-level novelty must be assessed separately; implementation alone does not establish novelty.

## 2. Active implementation map

| File | Active responsibility |
|---|---|
| `app.py` | Gradio interface, PDF indexing, retrieval engines, question routing, claim-review orchestration and evaluation controls |
| `metadata_extraction.py` | Header-based metadata extraction, optional Groq extraction, metadata validation and byte-hash-bound review |
| `metadata_filter.py` | Metadata catalog, field matching, explicit filter parsing and selection of base/child nodes |
| `query_decomposition.py` | Bounded subquery planning, fallback and candidate merging |
| `prompt.py` | Evidence-constrained answer-generation prompt |
| `context_sufficiency.py` | Evidence-based answerability check, quote validation and false-premise recheck |
| `legal_review_agent.py` | Claim units, passage references, support review, sensitive-statement audit, relevance/false-premise review and output rendering |
| `failure_diagnosis.py` | Deterministic policy selecting accept, revise, retrieve or abstain |
| `claim_repair.py` | Retention of supported claim text and validated source-excerpt fallback |
| `query_agents.py` | Groq helper calls, query refinement and optional ungrounded fallback |
| `evaluation.py` | Optional direct TruLens/OpenAI relevance and groundedness scoring |
| `research_policy.py` | Threshold structures and the separate legacy query-feedback loop |
| `retrieval_metrics.py` | Unique-page identities, benchmark validation and page-level metrics |
| `research_comparison.py` | Paired metadata-filtering ablation |
| `decomposition_comparison.py` | Original-query versus decomposed retrieval diagnostic |
| `diagnosis_latency.py` | Shared-initialization comparison of query-refinement recovery and targeted diagnosis |
| `evaluation_usage.py` | Context-local helper invocation counting |
| `api_configuration.py` | Explicit project Groq credential precedence and safe credential metadata |
| `provider_limits.py` | Recognition and propagation of provider throttling |
| `model_cache.py`, `model_memory.py` | Local model-cache resolution and Windows commit-memory preflight |

`legal_evaluation_agent.py` is an older implementation; it is not the evaluator imported by the current Ask path. `explainable_retrieval.py` contains provenance/citation utilities, but `app.py` does not import or invoke them. Do not describe its BM25-versus-dense provenance panel as an active UI feature. Patch scripts, `README_STEP*` documents and `.bak` files are historical implementation material, not additional active services.

The two-/three-way answer-policy comparison modules, their candidate question files, reviewer-packet workflow and `run_all_questions.py` launcher have been removed. Their saved historical results remain under `.runtime/evaluations/`; the current app does not resume or score them.

## 3. Application workflow

```mermaid
flowchart TD
    A[Upload text-bearing PDFs] --> B[Extract and review metadata]
    B --> C[Confirm exact PDF bytes and metadata]
    C --> D[Create page-aware base and child chunks]
    D --> E[Dense FAISS index and BM25 index]
    Q[User question and optional filters] --> F[Select metadata-matching corpus]
    F --> P[Optional bounded query decomposition]
    E --> R[Hybrid retrieval and reranking]
    P --> R
    R --> S{Sufficient retrieved evidence?}
    S -->|No| I[Insufficiency or evaluation-unavailable response]
    S -->|Yes| G[Generate document-grounded draft]
    G --> V[Extract and review claims]
    V --> X[Deterministic failure diagnosis]
    X -->|Supported| O[Return accepted answer]
    X -->|Wording or relationship failure| H[Repair with existing evidence]
    X -->|Weak or missing evidence| J[One additional filtered search]
    H --> K[Review revised answer]
    J --> H
    K --> L{Accepted?}
    L -->|Yes| O
    L -->|No| W[Withhold answer]
```

This diagram summarizes the default claim-review route. Implementation has additional stop cases: a failed evaluator withholds, an unchanged refinement may stop, and source selection can legitimately return no supported repair.

### 3.1 Ingestion and metadata review

Only available `.pdf` paths are accepted. Duplicate PDF basenames are rejected during metadata inspection. Metadata sampling reads the first three pages and the last page, without duplicating a page. Text is extracted using pypdf. A document with no extractable sampled text is rejected; OCR is not implemented.

The supported metadata fields are `court`, `year`, `case`, `jurisdiction` and `topic`. Local extraction looks for standalone labels. Optional Groq extraction fills unknown fields from a bounded excerpt of up to 16,000 characters; it is opt-in in the UI. Missing values can remain unknown. The current year validator accepts years from 1800 through 2199.

Users edit the JSON and explicitly confirm it. SHA-256 hashes bind the review to the exact uploaded bytes; changing PDFs after review requires another review. Approval checks schema and hashes, not whether the user's metadata is semantically correct. Catalog mismatches produce warnings.

Approved PDFs are copied into `.runtime/uploads/`, and their page documents receive the approved fields. The active metadata catalog and index are process-global. Indexing a new set replaces the runtime upload set and active index. They are not isolated per user. The vector index is not persisted for automatic reuse after restarting the application.

### 3.2 Chunking, embeddings and hybrid retrieval

Page metadata is preserved. `SentenceSplitter` creates base chunks of 512 tokens with 64-token overlap. Child chunks use sizes 128 and 256 with 32-token overlap. `IndexNode` references connect child representations to base nodes.

The configured embedding is `avsolatorio/GIST-large-Embedding-v0`. The embedding dimension is discovered using an embedding probe when building the index, rather than fixed in the FAISS constructor. `faiss.IndexFlatL2` supplies exact dense nearest-neighbour search; BM25 retrieves base chunks lexically. Recursive dense retrieval and BM25 results are combined by node-ID union. This union is not reciprocal-rank fusion or a learned weighted ensemble.

For final page cutoff `k`, the candidate limit per retrieval branch is `max(5, 3k)`, bounded by available nodes. At the ordinary Ask cutoff `k=3`, that limit is 9. `BAAI/bge-reranker-large` reranks the merged evidence, followed by unique-page selection. A page is identified by filename and page label; its highest-ranked retrieved chunk represents it. This ranks retrieved candidates, not every page exhaustively.

Structured legal metadata fields are excluded from the additional embedding/LLM metadata serialization. Their original textual appearances in PDF headers remain in the document text. The embedding and reranker weights are loaded lazily and shared in-process; shallow reranker copies avoid duplicating weights across engines.

### 3.3 Metadata filtering

Query parsing detects standalone years and matches normalized catalog values for the other fields. It matches whole terms and prefers longer known values. Values within a field use OR semantics; different fields use AND semantics. Explicit JSON filters override automatically extracted filters for the same field.

Only matching base nodes and their children are used to build the filtered engine. No matches produce an insufficiency response. The normal Ask route can build a filtered index during the request; this setup cost is separate from the prepared-index metadata ablation timing.

The parser is catalog-backed and lexical. It is not a general legal named-entity recognizer, and complex disjunctive scopes can be represented imperfectly by simple field conjunctions.

### 3.4 Optional decomposition

Decomposition is off by default. A JSON planner returns either no subqueries for a simple query or two/three distinct retrieval questions. The prompt asks it to preserve applicable courts, years, entities, jurisdictions, negations and constraints. Structural validation does not formally prove that the model preserved every semantic constraint.

Retrieval runs on the original query and up to three subqueries, within the already filtered corpus. Candidates are deduplicated and, when over budget, drawn round-robin from query streams. The merged pool is capped at `2 * max(5, 3k)`. It is reranked against the original question. Additional reranking considers up to `min(8, 2k)` candidates for each subquery. Selection retains the top global page, allocates a limited per-subquery quota when the cutoff permits it, and fills remaining positions from the global ranking. Coverage of every subquery is not guaranteed.

Planner parsing/provider failure falls back to original-query retrieval with a warning. Decomposition uses more retrievals and reranking than its original-query comparator. It is therefore not an equal-compute ablation.

### 3.5 Context sufficiency and generation

The context gate checks whether retrieved evidence answers every requested part. A positive verdict must include valid zero-based passage indices and exact contiguous source quotes; matching tolerates whitespace variation and enforces word boundaries. Context beyond 60,000 characters is not assessed.

One format-repair retry is permitted for malformed responses or invalid quotes. A valid insufficiency response is not retried merely to obtain a positive verdict. Selected why/how questions receive a separate false-premise check when the initial decision is insufficient. An explicitly opposite finding can support correcting the question, but must not be used to answer a separate missing amount/date/outcome.

Generation uses the original question and retrieved context, with LlamaIndex's compact response synthesizer. The prompt prohibits invented authorities, dates, findings and citations, asks for uncertainty to be stated, and directs correction of explicitly false premises. This is prompt-based control, not a proof against hallucination or prompt injection.

## 4. Claim-level legal evidence evaluation

The Legal Evaluation Agent is a specialized workflow using the configured general-purpose Groq model. It is not a separately trained legal verifier.

1. Extract factual/legal claim units from the generated answer, including amounts, dates, negations, findings, limitations and causal links. Ignore headings and formatting.
2. Review each unit against numbered retrieved passages. Allowed verdicts are `supported`, `contradicted` and `unsupported`.
3. Validate the JSON structure, unique valid claim IDs, passage IDs, nonempty reasons, context sufficiency and numeric relevance scores. Missing or malformed individual verdicts are downgraded to unsupported; some structural failures stop evaluation.
4. Audit selected original sentences containing causal/absence patterns. Supported audit verdicts require explicit-support confirmation and source quotes that match retrieved text. Nonmatching evidence is rejected.
5. Reconcile duplicate audited statements so a stricter rejected audit cannot be outvoted by the general review. Nonidentical paraphrases can still remain separate units.
6. Recheck low relevance for otherwise supported answers; where appropriate, validate a false-premise correction using anchors in the question, answer and source.

The ordinary review accepts paraphrases and checks passage IDs; it does not require exact quotations for every supported claim. Exact quote checks apply to the context gate, sensitive-statement audit, premise anchors and source-excerpt repair. A quote match proves text location, not semantic entailment.

The current limits are 20,000 answer characters, 1–40 extracted claim units and 2,000 characters per extracted unit. The sensitive-statement detector uses a selected regular-expression vocabulary, not exhaustive semantic detection. The system can misclassify disclaimers or valid inferences, overlook differently worded absence claims, or provide an inaccurate explanation of support. These are evaluation limitations, not grounds to report its verdicts as truth.

Claim groundedness is the fraction of final reviewed claim units marked supported. Units are model-generated and sometimes audit-augmented; a support score is not human-annotated factual accuracy, calibration, or an atomic-claim recall measure.

## 5. Failure diagnosis and repair

The current policy identifier is `2026-12-21.2`. In priority order:

| Condition | Action |
|---|---|
| Evaluation unavailable | Abstain/withhold |
| Context insufficient according to review | Request additional filtered retrieval |
| Contradicted claim | Revise with evidence |
| Rejected causal/absence audit | Revise the rejected wording |
| Unsupported claim with relevant context | Repair using existing evidence |
| Unsupported claim with weak context | Request additional filtered retrieval |
| Fully supported, validated false-premise correction | Accept correction |
| Weak context relevance | Request additional filtered retrieval |
| Low answer relevance | Revise |
| All checks pass | Accept without correction |

Default relevance thresholds are 0.60 for the answer and 0.50 for context; the configured groundedness threshold is 0.60. The diagnosis policy nevertheless rejects any unsupported or contradicted claim, so 60% support does not suffice for final acceptance.

Repair first retains supported, validly cited claim text, deduplicates it and drops rejected units. If no reusable supported text exists, or a source-based correction is required, the model selects source excerpts. Each excerpt must match a cited passage; fabricated or stitched quotes fail validation. This fallback copies source text rather than generating a free-form new answer. A valid empty excerpt selection causes abstention.

The production claim-review route allows at most one correction cycle, followed by another review. It does not keep rewriting until acceptance. Additional retrieval stays within the original metadata-filtered engine. It merges new evidence at page level with existing evidence, and can return no new pages. Repair is rechecked even when it uses previously supported text. Unresolved review failures withhold the answer.

## 6. Optional legacy evaluation route

The UI enables legal evidence evaluation and failure diagnosis by default. Unchecking it uses the separate TruLens/OpenAI route. That route requires an OpenAI API key and uses direct answer relevance, groundedness and per-context relevance calls. The default evaluator identifier is `gpt-4o-mini`, not GPT-4.

Its `MAX_REFINEMENTS=2` setting permits up to three complete retrieve/check/generate/evaluate attempts, stopping on success, an unavailable evaluation or an unchanged query. This setting does not expand the claim-review route's one-correction budget. A separately configured ungrounded fallback is disabled by default.

The legacy route can display an existing response under an unverified/insufficient-support warning when evaluation fails or thresholds are unmet. Its display behavior must not be described as identical to the claim-review route's withheld-answer behavior. The application does not create a TruLens recorder database.

## 7. Current models and environment

| Item | Audited value |
|---|---|
| Configured hosted generator/planner/claim reviewer | `openai/gpt-oss-20b`, served by Groq |
| Historical hosted model in many earlier artifacts | `openai/gpt-oss-120b`, served by Groq |
| Embedding model | `avsolatorio/GIST-large-Embedding-v0` |
| Reranker | `BAAI/bge-reranker-large` |
| Optional OpenAI/TruLens model | `gpt-4o-mini` |
| Python | 3.11.9 |
| OS observation | Windows, build 26300; snapshot preserves Python's platform string |
| CPU | Intel Core i7-8665U, nominal 1.90 GHz, 8 logical processors |
| Physical RAM reported by Windows | Approximately 15.82 GiB |
| LlamaIndex core | 0.14.24 |
| Gradio | 5.49.1 |
| Sentence Transformers / Transformers | 5.1.2 / 4.57.6 |
| FAISS CPU / NumPy | 1.15.0 / 2.3.5 |
| pypdf | 6.10.0 |
| Installed PyTorch | 2.15.0; this is an environment observation, not a direct pin in requirements.txt |

The model name beginning `openai/` is a Groq-served model identifier. The default claim-review route does not require an OpenAI API key. It does depend on a hosted general-purpose LLM and a Groq key.

JSON helpers use temperature 0 and JSON-object mode; other helper agents use temperature 0.2. Helper output limits default to 1,024 tokens for JSON and 512 otherwise. Claim extraction/review requests up to 4,096 tokens; excerpt repair requests up to 1,024. Main synthesis uses wrapper defaults rather than an explicitly recorded application temperature/output-token cap. No experiment-wide generation seed or immutable hosted-model revision is enforced.

The explicit `GROQ_API_KEY` in project `.env` overrides an inherited stale Groq key. Other variables retain normal environment precedence. Startup logs show only the key source and last four characters. Groq clients use zero SDK retries, and provider throttling stops the latency diagnostic. The decomposition planner can fall back instead of propagating its own failure.

Local Hugging Face snapshots are preferred when complete. Windows preflight checks available commit memory against local checkpoint size and reports obvious shortages. It does not prove sufficient loading headroom, modify the paging file or substitute a smaller model. Free disk space is not equivalent to available commit memory.

## 8. Data actually present

| Group | PDF files | Aggregate pages | Role |
|---|---:|---:|---|
| `data/` directly | 16 | 4,795 | Legacy convenience collection; 12 unique byte hashes, incomplete provenance |
| `data/metadata_samples/` directly | 5 | 10 | Fictional legal summaries used by the small retrieval benchmark |
| `data/decomposition_challenge/` | 4 | 32 | Synthetic longer records with separated issues/findings and distractor vocabulary |
| `data/metadata_samples/mismatch_test/` | 1 | 2 | Renamed-content metadata mismatch fixture; not an independent legal case |

The five small fixtures contain approximately 959 whitespace-separated extracted words. The four challenge PDFs contain approximately 7,596. Word counts are extraction observations, not tokenizer counts. The legacy aggregate includes duplicates, and pypdf emitted structural-recovery warnings while parsing some legacy PDFs. Presence in the folder does not establish clean text, licensing or use in the measured experiments.

Legacy duplicate groups are `contracts_01.pdf`/`Doc10.pdf`, `contracts_02.pdf`/`Doc9.pdf`, `criminal_01.pdf`/`Doc8.pdf`, and `criminal_02.pdf`/`Doc7.pdf`. The mismatch fixture named `privacy_2017.pdf` has the same bytes as `property_2020.pdf`. It is deliberately unsuitable for filename-based truth assumptions.

| Retained benchmark | Cases | Positive / negative | Expected corpus |
|---|---:|---:|---|
| `retrieval_benchmark.json` | 7 | 6 / 1 | Five small synthetic PDFs |
| `decomposition_benchmark.json` | 11 | 9 / 2 | Five small synthetic PDFs |
| `decomposition_challenge_benchmark.json` | 7 | 7 / 0 | Four longer synthetic PDFs |

Gold retrieval labels are filename/page pairs. Optional benchmark hashes bind them to PDF contents. Negative queries have an empty relevant-page list. Gold labels are used to score retrieval, not supplied to the decomposition planner. These authored, previously inspected synthetic corpora are development fixtures, not an independently validated real-judgment held-out test set.

## 9. Retrieval metrics and experimental protocols

For gold page set `G`, returned unique pages `R_k`, and `TP = |G ∩ R_k|`:

```text
Precision@k         = TP / k
Recall@k            = TP / |G|
Returned precision  = TP / |R_k|, or 0 if nothing is returned
F1@k                = 2PR / (P+R), or 0 when P+R is zero
Hit@k               = 1 if at least one relevant page is returned, else 0
RR@k                = reciprocal rank of the first relevant page, else 0
Candidate recall    = relevant pages present in merged candidate pool / |G|
```

Precision uses a fixed `k` denominator, so missing positions count against it. Returned precision uses actual returned pages. F1 is calculated per question before macro averaging. Negative queries are excluded from positive-query averages and pass only when no page is returned. At most `k/|G|` recall is possible when more than `k` pages are relevant.

The simple retrieval benchmark can include construction of a filtered index in its timing. The paired metadata ablation prepares/reuses engines before timing, alternates mode order and repeats questions; timing includes retrieval/reranking, not generation or engine setup. Its summary averages repeats within each question and then averages positive questions; repeats are not independent questions. Median retrieval time includes all recorded queries.

The decomposition comparison prepares the filtered context outside the timers, alternates before/after order and includes planning/retrieval/reranking in elapsed time. It does not generate answers or measure answer correctness. Extra subquery retrieval/reranking makes the compute budget unequal.

## 10. Numerical observations supported by saved files

These are historical within-code diagnostic measurements, not a reproduction of published results and not a fresh rerun of today's code. Do not combine results across model/algorithm versions.

### 10.1 Metadata filtering

Source: `metadata-ablation-20261215T135327556826Z.json`; `k=3`, three paired repeats, six positive questions and one distinct negative question, 42 recorded retrieval observations.

| Metric | Unfiltered | Filtered |
|---|---:|---:|
| Precision@3 | 0.7778 | 0.7778 |
| Recall@3 | 0.9167 | 0.9167 |
| F1@3 | 0.8190 | 0.8190 |
| Hit@3 | 1.0000 | 1.0000 |
| MRR@3 | 1.0000 | 1.0000 |
| Returned precision | 0.7778 | 1.0000 |
| Negative-query pass rate | 0.0000 | 1.0000 |
| Median retrieval seconds | 10.7053 | 2.6079 |

Filtering removed irrelevant returned pages and improved the negative case on these small fixtures. It did not increase fixed-k precision or recall. The timing is prepared-index retrieval timing, not whole application response time. The root artifact and its runtime copy are not independent replications.

### 10.2 Query decomposition

The small benchmark at `k=4` already reached mean recall 1.0. In `decomposition-ablation-20261215T150656452835Z.json`, decomposition did not change precision/recall and increased mean elapsed time from 4.0178 to 5.7123 seconds. This non-improvement should be retained when discussing the results.

On the longer seven-question challenge, several early runs also showed no precision/recall change. After changing candidate selection, the saved balanced-selection run `decomposition-ablation-20261216T154311373128Z.json` recorded:

| Metric, k=6 | Original query | Decomposition |
|---|---:|---:|
| Precision@6 | 0.4762 | 0.5238 |
| Recall@6 | 0.8214 | 0.8810 |
| F1@6 | 0.5694 | 0.6218 |
| MRR@6 | 0.9048 | 0.9286 |
| Returned precision | 0.4762 | 0.5238 |
| Mean seconds | 50.4837 | 101.2562 |

This supports a retrieval-coverage gain on that development fixture, with substantially more processing time. It does not establish improved answer quality, equal-budget superiority, statistical significance, or generalization to unseen legal corpora. The selection policy was developed using these fixtures; they should not be presented as untouched test data.

### 10.3 Claim review, repair and latency

The current offline suite passed **139 tests, zero failures/errors/skips**, on this audit. It covers metrics, metadata integrity, decomposition, context assessment, claim-schema validation, false premises, causal audits, repair, withheld answers, API configuration, memory checks and latency error handling.

In particular, controlled repair tests execute the production diagnosis, repair and review-parsing functions with scripted model JSON. They confirm replacement of a contradicted finding with a valid source excerpt, removal of invented compensation while retaining a supported finding, rejection of fabricated repair quotations, and withholding after a failed second review. No Groq/OpenAI inference calls were sent in that test run. These tests establish code behavior under controlled inputs, not live evaluator accuracy.

There are eight focused latency JSON files in `.runtime/latency/` at audit time. Seven stopped at provider rate limits. The one completed pair, `diagnosis-latency-20261223T121428274629Z.json`, used Groq's 20B model and accepted the initial answer in both modes:

| Measure | Query refinement | Targeted diagnosis |
|---|---:|---:|
| Accounted seconds | 12.5139 | 12.5140 |
| Recovery seconds | 0.001221 | 0.001329 |
| Recovery retrievals / generations | 0 / 0 | 0 / 0 |

No repair was needed. The tiny difference is bookkeeping-scale and is not evidence of a recovery speedup or slowdown. Rate-limited attempts cannot be treated as completed answer times. **No completed error-free pair requiring recovery currently establishes a diagnosis latency improvement.**

## 11. Focused latency-check design

`check_diagnosis_latency` compares two recovery policies for one question over one to three repeats. Each repeat shares original retrieval, context assessment, initial synthesis and initial claim assessment. The two policies both use the same claim reviewer and one correction opportunity:

- Query refinement: if needed, create one changed retrieval query, retrieve in the same filtered corpus, assess context for the original question, regenerate for that original question and review without further correction. An unchanged query can stop.
- Targeted diagnosis: invoke the production policy; repair text directly if evidence suffices or perform one evidence search when warranted, then review the correction.

Shared elapsed time is assigned to each method, and measured recovery time is added to it. These are component-accounted times, not independently deployed end-to-end response times. Engine construction and decomposition are excluded. Order alternates across repeats.

The diagnostic records retrieval and generation calls plus helper invocations. Helper counts exclude synthesis internals and SDK retries and are not total API calls or token costs. Failed/incomplete pairs are saved but excluded from paired timing averages. Model acceptance is reported separately; faster abstention is not faster correct answering. If neither policy needs recovery, the report explicitly says savings were not exercised. Runtime outputs are stored under `.runtime/latency/`; this tool does not currently resume an interrupted paired run.

## 12. Historical notebooks, reproducibility and limitations

`notebooks/Finetune_Llama3_with_LLaMA_Factory.ipynb` is a historical Colab-style QLoRA example using a 4-bit Llama-3-8B-Instruct base, LoRA, `identity,alpaca_gpt4_en`, learning rate `5e-5`, batch size 2, gradient accumulation 4 and three epochs. It also describes adapter export. These are notebook settings, not evidence that the current project trained and validated a new legal model.

`notebooks/lqa_rag.ipynb` contains historical RAG experimentation, including `wahid028/GIST-Law-Embed`, `wahid028/llama-3-merged-linear`, a ReAct-tool example and older TruLens instrumentation. Those paths are not called by `app.py`.

Important limits for a paper:

- Synthetic development data and incomplete legacy-document provenance; no established protected real-document train/development/test split.
- No independently annotated claim-support benchmark or quantified verifier false-positive/false-negative rates.
- Generation and review can use the same hosted model, creating correlated errors.
- Lexical sensitive-statement detection and strict source requirements can miss or overreject claims; claim splitting and audit augmentation affect denominators.
- Removing rejected text may make an answer incomplete; another model review is helpful but does not prove completeness.
- No demonstrated legal-correctness guarantee, calibrated confidence, human-expert equivalence or retrieval/answer accuracy generalization.
- No demonstrated latency reduction for failed-answer recovery, controlled token-cost study, or statistical significance analysis.
- Some normal requests build filtered indexes; historical timing scopes differ. Do not pool them as one response-time metric.
- `.runtime/` artifacts and local `.env` are ignored by Git. Reproduction requires explicitly packaging sanitized run records and a dependency/environment snapshot.
- The local app has a process-global index, no implemented authentication or per-user corpus isolation, and can send document passages to external providers. It is not a hardened multi-user legal service.
- A CI workflow and repository-audit script exist, but this audit did not establish a passing CI deployment. The workflow currently performs a dependency dry-run rather than a full dependency installation before testing.
- No root `LICENSE` was found. Check software and document redistribution rights before releasing a research package.

## 13. Defensible paper wording and next validation

**Implementation description:**

> We implement a document-grounded legal question-answering prototype integrating reviewed metadata filtering, hierarchical hybrid retrieval, optional query decomposition, claim-level evidence review and bounded failure diagnosis. A hosted language model extracts and evaluates answer claims against retrieved passages. A deterministic policy accepts supported responses, repairs rejected text using existing evidence, performs one additional filtered retrieval when warranted, or withholds unresolved answers. Revised responses undergo another evidence review.

**Results description supported by this workspace:**

> On small synthetic development fixtures, metadata filtering increased returned-page precision while preserving fixed-k precision and recall. A revised decomposition policy improved page-level retrieval precision and recall on a longer synthetic challenge at increased processing time. Controlled offline tests validated claim-review and correction control flow. Provider-rate-limit failures and a completed no-recovery timing pair did not establish a diagnosis latency reduction. Independent answer-quality evaluation remains necessary.

Before stronger claims, use licensed/deduplicated unseen documents; independently validate all gold pages and claim labels; obtain blinded human judgments with disagreement handling; freeze methods before evaluating the test set; keep model/provider versions and timing boundaries consistent; measure matched recovery cases with correct final answers; and report failures, abstentions, token use, repeated-run variability and uncertainty. These are recommended future steps, not completed experiments.

## 14. Audit evidence

- Current configuration, source hashes, PDF inventory, notebook inventory and package versions: `PROJECT_AUDIT_SNAPSHOT.json`.
- Fresh test summary: `.runtime/audits/test-summary-20261224.json`.
- Verbose offline test results: `.runtime/audits/test-results-20261224.txt`.
- Recomputed historical retrieval and latency summaries: `.runtime/audits/measurement-summary-20261224.json`.
- Raw metadata measurements: `metadata-ablation-20261215T135327556826Z.json`.
- Raw decomposition measurements: `.runtime/evaluations/decomposition-ablation-*.json`.
- Focused latency records: `.runtime/latency/diagnosis-latency-*.json`.

The numerical summaries were recalculated from saved JSON; no new model-performance experiment was run during this audit. Source inspection and test execution do not turn previous diagnostic runs into independent evidence of superiority over the associated paper.
