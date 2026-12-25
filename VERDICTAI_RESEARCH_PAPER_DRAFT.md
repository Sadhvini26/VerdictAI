# VerdictAI: Metadata-Constrained Legal Retrieval with Claim-Level Evidence Review and Bounded Failure Diagnosis

**Historical document notice ? 25 December 2026:** The standalone claim/recovery research evaluation tools, provisional benchmark files and diagnosis latency-comparison interface have been removed. Production claim verification and failure diagnosis remain active. Benchmark-tool and 90-claim/30-scenario descriptions below record the earlier implementation, not currently available functionality. Saved historical measurements remain unchanged.

**Implementation and evidence cutoff: 24 December 2026.** This draft follows the requested paper structure. Values in Section VI come from saved local experiment artifacts, recalculated in `.runtime/audits/measurement-summary-20261224.json`. They are historical measurements, not fresh live experiments performed while writing this draft. New evaluation software and provisional datasets are described separately from completed performance experiments. Author names, affiliation and venue formatting must be supplied by the authors.

## Abstract

Legal retrieval-augmented generation requires control over document scope, evidence support and corrective processing. This paper describes VerdictAI, a prototype built on the Legal-Query-RAG repository. The system combines human-reviewed document metadata, lexical and dense retrieval, cross-encoder reranking, optional query decomposition, context sufficiency assessment, claim-level evidence review and bounded failure diagnosis. A diagnosis policy accepts supported responses, repairs unsupported wording, requests additional evidence when appropriate, or withholds unresolved answers. Saved development experiments on synthetic documents show that metadata filtering increased returned precision from 0.778 to 1.000 while leaving fixed-cutoff precision and recall unchanged. A revised decomposition policy increased precision from 0.476 to 0.524 and recall from 0.821 to 0.881 on seven challenge questions, while mean retrieval-pipeline latency increased from 50.484 to 101.256 seconds. These observations are current-code ablations rather than a reproduction of the published baseline. Claim-verifier accuracy and successful-recovery latency improvements remain unestablished: independent annotations and completed repair-required comparisons are unavailable. A separate checkpointed evaluation framework has been implemented to measure these outcomes without treating model acceptance as factual correctness.

## Keywords

Legal question answering; retrieval-augmented generation; metadata filtering; query decomposition; claim verification; failure diagnosis; evidence grounding; selective answering.

## I. Introduction

Legal-document question answering requires more than locating passages with similar vocabulary. Questions can refer to a particular jurisdiction, court, year or case; a response can accurately repeat several details yet introduce an unsupported causal relationship or monetary award. A question may also contain a false premise. Consequently, document relevance, statement support and whether a question can be answered are distinct decisions.

Retrieval-augmented generation combines a language model with external information [1]. Legal Query RAG provides the repository foundation for this work and describes an evaluator-guided feedback mechanism [2]. VerdictAI extends the active application with reviewed metadata constraints, bounded decomposition, statement-level evidence assessment and diagnosis-directed correction. Its Legal Evaluation Agent is an orchestration workflow using a configured general-purpose model, rather than a newly trained legal classifier.

The implemented objectives are to constrain retrieval to the requested legal scope, expose evidence support for answer claims, distinguish missing evidence from an explicitly contradicted premise, and bound correction work. The evaluation objectives are separate: determine whether retrieval coverage improves, measure verifier classification against independently approved labels, and compare correction outcomes and processing cost under shared initial conditions.

The available evidence supports limited retrieval improvements on synthetic development fixtures. It does not establish better legal accuracy, faster successful failure recovery, or superiority to the published Legal Query RAG system. Keeping these boundaries explicit is necessary because a stricter policy can reject more answers without producing more correct answers, and rapid abstention can lower latency without improving recovery.

## II. Related Work

Lewis et al. introduced a RAG formulation combining parametric generation with retrieved non-parametric information [1]. Legal Query RAG applies domain-oriented modeling and recursive evaluation feedback to legal question answering [2]. The current application inherits the repository's retrieval and feedback concepts, but the active Ask path does not execute the paper's fine-tuning/model-merging pipeline or establish a reproduction of its reported results.

Self-RAG learns retrieval and critique behavior using reflection tokens [3]. Corrective Retrieval Augmented Generation evaluates retrieved information and can supplement it through web search [4]. VerdictAI instead implements application-level checks and a deterministic, bounded policy; corrective retrieval remains inside the initially metadata-filtered corpus. It does not train reflection tokens or perform external web augmentation.

FActScore evaluates factual precision by decomposing generated text into atomic facts and checking their support [5]. This motivates distinguishing statement support from an answer-level score. VerdictAI uses supported, unsupported and contradicted verdicts, with extra validation for selected causal and absence assertions. Its units are model-extracted claims, so the reported support fraction must not be equated with independently annotated atomic-fact accuracy. FAISS supplies vector-search infrastructure [6]; this implementation uses an exact CPU flat L2 index rather than the GPU configurations evaluated in that reference.

These relationships establish methodological context, not an experimentally demonstrated novelty or performance advantage. The paper's empirical claims are restricted to the artifacts described below.

## III. Proposed Methodology

Let the indexed document collection be D and the input question be q. Reviewed metadata selects an eligible collection Dq. Values within the same metadata field are combined with OR; conditions across different fields are combined with AND. Explicit user filters override automatically inferred values for the corresponding field.

Hybrid retrieval obtains lexical and dense candidate sets from Dq. Candidates are combined by node-ID union, reranked by a cross-encoder and reduced to distinct pages. Optional decomposition produces up to three additional retrieval questions. Their candidates are merged and reranked against the original question. The final page cutoff is identical between the compared retrieval modes, although their computation budgets differ.

A context gate assesses whether the retrieved passages support answering the requested parts. A positive assessment requires validated passage references and matching source quotations. Insufficient or unavailable evidence assessment stops generation. A separate check can recognize an explicitly contradicted premise without assuming that unrelated missing information is available.

When generation proceeds, the answer is decomposed into claim units. Each receives a supported, unsupported or contradicted verdict, evidence references and an explanation. Additional auditing checks selected causal connections and absence assertions. For example, a challenge based on inadequate retention notice and a separate finding of incompleteness do not automatically establish that the court explicitly stated a particular causal rationale.

The diagnostic policy selects acceptance, revision, additional retrieval or abstention. Unsupported wording with relevant existing evidence can be repaired without searching again. Weak or missing evidence can trigger one additional search within Dq. Contradictions trigger revision. The revised answer is reviewed again, and unresolved failures are withheld. The maximum correction budget is one cycle in this claim-review route.

This design separates three concepts: support relative to retrieved passages, adequacy of the answer for the question, and legal correctness. Only the first two are assessed by the implemented model-assisted workflow. Passage support alone does not establish real-world legal validity or completeness.

## IV. System Implementation

### A. Application and document ingestion

The application is implemented in Python with a Gradio interface and LlamaIndex orchestration. The Application tab supports PDF upload, metadata review, indexing, questions, optional decomposition and retrieval evaluation. A separate Research Evaluation tab exposes opt-in experiments. Normal Ask behavior does not automatically launch the research benchmarks.

PDF text is extracted with pypdf while retaining filenames and page labels. Metadata inspection samples the first three pages and the last page. Supported fields are court, year, case, jurisdiction and topic. Local label-based extraction is available; optional Groq extraction fills unknown fields from a bounded text excerpt. Users review editable JSON before indexing. SHA-256 hashes bind approval to the PDF bytes, preventing approval from silently applying to changed files.

Approved documents are copied into the runtime upload directory. The active corpus and index are held in process memory. They are replaced when another corpus is indexed and are not automatically persisted across restarts. OCR and per-user corpus isolation are not implemented.

### B. Chunking, embedding and retrieval

Base chunks use 512 tokens with 64-token overlap. Child representations use 128 and 256 tokens with 32-token overlap, with IndexNode references to their base nodes. The embedding model is `avsolatorio/GIST-large-Embedding-v0`. Its dimension is detected during index construction. Dense retrieval uses FAISS `IndexFlatL2`; BM25 provides lexical retrieval over base chunks. The two streams are united by node identity, rather than reciprocal-rank fusion.

For a final unique-page cutoff k, the retrieval candidate setting is max(5, 3k), bounded by the available nodes. Ordinary Ask uses k = 3, giving a candidate setting of 9. `BAAI/bge-reranker-large` reranks the merged candidates. Final selection retains the first k distinct filename/page-label pairs, represented by their highest-ranked retrieved chunk. This process ranks the retrieved pool, not every page exhaustively.

The metadata parser uses years and normalized catalog values. It is lexical and catalog-backed, not a general legal named-entity model. Filtering selects matching base nodes and their children before constructing the relevant retrieval engine. If no documents match, the system stops rather than returning unrelated material.

### C. Optional question decomposition

`query_decomposition.py` requests a structured plan with either a single-question decision or two/three subqueries. The original question is always retained. Planning instructions preserve applicable dates, jurisdictions, courts, entities and negations, but structural validation does not prove semantic preservation.

Candidates from the original question and subqueries are deduplicated; an oversized pool is sampled round-robin across streams and capped at 2 max(5, 3k). The pool is reranked against the original question. Additional per-subquery reranking considers up to min(8, 2k) candidates, and the selection policy allocates limited subquery coverage before filling from the global ranking. Planning failure falls back to the original question with a recorded warning. Decomposition is off by default and is disabled for the answer-recovery experiments.

### D. Generation and evidence evaluation

The currently configured hosted model is `openai/gpt-oss-20b` served by Groq. Historical decomposition results below used `openai/gpt-oss-120b`. The `openai/` model-name prefix does not mean an OpenAI API key is required. The default claim-review route uses Groq for generation and helper assessments. It still depends on a hosted general-purpose model.

`context_sufficiency.py` checks bounded retrieved text before generation. Positive findings require matching source quotes; one format-repair retry is permitted for malformed responses. Generation uses the original question, retrieved passages and an evidence-constrained prompt through a compact response synthesizer.

`legal_review_agent.py` extracts 1–40 claim units, with a 20,000-character answer bound and a 2,000-character bound per extracted unit. Review results contain claim IDs, statuses, evidence IDs and reasons. Selected causal and absence statements receive a stricter audit; source quotes must match actual retrieved text. Ordinary claim review accepts paraphrases with passage references and does not require an exact quote for every claim. A quotation match validates text location, not entailment.

Groundedness is the fraction of reviewed units marked supported. Answer relevance, context relevance and context sufficiency are also assessed. The default thresholds are 0.60, 0.50 and 0.60 for answer relevance, context relevance and groundedness respectively. Nevertheless, any remaining unsupported or contradicted claim prevents policy acceptance; 60% support alone cannot pass the claim-review route.

### E. Failure diagnosis and adaptive correction

`failure_diagnosis.py` implements a deterministic policy, version `2026-12-21.2`. Context insufficiency or weak evidence can request additional retrieval. Contradictions and rejected causal/absence relationships request revision. Unsupported statements with otherwise relevant evidence can be repaired from existing passages. Fully supported, evidence-validated false-premise corrections can be accepted.

`claim_repair.py` first retains supported, validly cited claims and removes rejected wording. When this is insufficient, a source-excerpt fallback selects exact matching excerpts rather than freely inventing a replacement. Empty valid selections cause abstention. The revised response must pass another review.

The claim route permits one correction cycle. Additional retrieval uses the same metadata-filtered engine and a corrective page limit of six; new pages are combined with existing evidence. With the ordinary three-page initial limit, this can yield at most nine distinct pages. Retrieval may add no pages, in which case existing evidence can still support a wording repair. Unresolved failures and unavailable reviews withhold the answer.

Unchecking legal evidence evaluation invokes the separate legacy TruLens/OpenAI path. That optional route requires an OpenAI key and permits up to two query refinements. It is not the default claim-review implementation and is not interchangeable with the controlled one-correction comparisons.

### F. Implemented research instrumentation

The optional research framework directly reuses production review and correction functions. Direct claim evaluation bypasses claim extraction to isolate classification; a separate end-to-end mode evaluates complete answers including extraction. Strict experiment validation records malformed verdicts as errors rather than converting them into favorable predictions.

Recovery experiments compare no correction, query refinement and VerdictAI diagnosis. Each matched group shares initial passages, draft and claim assessment. The two corrective policies have the same correction-cycle budget and access to the same filtered corpus. Natural initial drafts and explicitly injected controlled failures are separate experiment categories. Controlled cases can bypass a pre-generation stop to test post-generation behavior; this is labeled and is not reported as a naturally occurring error frequency.

Sequential request control provides bounded backoff, request pacing, request budgets, stage caching and checkpoint/resume. Active processing, enforced waiting, wall time, actual HTTP attempts and returned token usage are recorded separately. Human annotation imports, blinded reviewer sheets, agreement calculations, document-cluster bootstrap intervals and paired comparisons are implemented. JSON, CSV, Markdown and 300-DPI PNG/SVG outputs are generated from recorded outcomes. Dry runs produce pending outputs, not synthetic performance values.

## V. Experimental Setup

### A. Environment and reproducibility

The audited environment uses Python 3.11.9 on Windows build 26300, an Intel Core i7-8665U CPU with eight logical processors, and approximately 15.82 GiB physical RAM. Installed versions include LlamaIndex core 0.14.24, Gradio 5.49.1, Sentence Transformers 5.1.2, Transformers 4.57.6, FAISS CPU 1.15.0, NumPy 2.3.5 and pypdf 6.10.0. These are environment observations; they do not prove the historical machine load or immutable hosted-model revision for every saved run.

Local embedding and reranker snapshots are reused. Windows commit-memory checks detect obvious checkpoint-loading shortages; disk free space is not equivalent to available commit memory. Groq throttling and variable provider load affect live experiments. Model settings, source/document hashes, selected cases, timestamps and failures are recorded by the new runner. Hosted-model determinism is not guaranteed by temperature zero or a local sampling seed.

### B. Document collections and completed experiment groups

| Collection / experiment | Actual scope | Role |
|---|---|---|
| Small synthetic PDFs | 5 documents, 10 pages, approximately 959 extracted words | Metadata filtering and initial decomposition development |
| Longer synthetic challenge PDFs | 4 documents, 32 pages, approximately 7,596 extracted words | Multi-issue decomposition development |
| Legacy `data/` PDFs | 16 files, 4,795 aggregate pages, 12 unique byte hashes | Present in the repository; not the benchmark corpus underlying Tables I–III |
| Metadata comparison | 7 questions: 6 positive, 1 negative; 3 paired repeats; k = 3 | 42 retrieval observations, not 42 independent questions |
| Initial decomposition comparison | 11 questions: 9 positive, 2 negative; k = 4 | Small-corpus ceiling diagnostic |
| Revised challenge decomposition | 7 positive questions; k = 6 | Revised balanced-selection development result |
| Completed focused diagnosis comparison | 1 question, 2 policies; no correction required | Acceptance-path timing only |

The small PDFs are explicitly fictional legal summaries. Challenge records are also synthetic and include separated issue/findings passages and distractor vocabulary. They are not actual court judgments. Legacy document presence does not establish licensing, clean extraction or use in the measured experiments.

Metadata filtering is compared with unfiltered retrieval using the same corpus, hybrid retriever, reranker, page limit and relevance labels. Prepared-engine construction is outside the paired metadata retrieval timing. Decomposition comparisons use the same final page limit and filtered corpus, but the decomposed mode can perform additional retrievals, planning and reranking. Thus, equal output cutoffs do not imply equal compute budgets. Timing in decomposition includes planning and retrieval processing but excludes index construction and answer generation.

### C. Retrieval measures

For ranked unique pages Rk, all labeled relevant pages G and t = |Rk intersect G|:

- Precision@k = t / k; missing output positions count as misses.
- Recall@k = t / |G|.
- Returned precision = t / |Rk|; for a positive query with no returned pages, the implementation assigns zero.
- F1@k is the harmonic mean of precision@k and recall@k for each question.
- Hit rate records whether at least one relevant page appears, and reciprocal rank is the inverse rank of the first relevant page.

Reported retrieval averages are macro averages over positive questions. F1 is averaged per question rather than recomputed from averaged precision and recall. Queries with no relevant pages are evaluated separately: returning no page passes the negative test. Gold labels must enumerate every relevant page in the indexed corpus. These metrics evaluate page retrieval, not generated-answer correctness.

### D. New claim and recovery evaluation protocol: implemented, not completed

The new development candidates comprise 90 individual claims, provisionally balanced as 30 supported, 30 unsupported and 30 contradicted; 30 complete-answer candidates for the separate end-to-end mode; and 30 recovery scenarios. They are grounded in extracted pages from nine existing synthetic PDFs. Their proposed labels and reference notes require independent human approval or correction. A blind labeling sheet omits the proposed class to reduce anchoring. These counts describe dataset construction, not completed model classifications.

The claim runner reports three-class accuracy, per-class precision/recall/F1, macro/weighted F1, confusion counts, unsafe-claim detection and false acceptance/rejection with explicit denominators. Formal classification scores require approved labels and completed predictions; incomplete cases and provider/schema failures remain visible.

The recovery runner shares initial conditions across policies and measures additional retrievals, answer generations, helper/HTTP calls, recovery cost and component-accounted latency. No-correction, query-refinement and diagnosis outcomes are scored separately. Acceptance is the model policy verdict. Independent blinded review is required for factual correctness, causal fidelity, question completeness, appropriate abstention and genuine recovery success. Repeated runs remain clustered by source document; small-cluster intervals are exploratory. Abstention is not counted as successful answer recovery.

## VI. Results and Discussion

### A. Metadata filtering

**Table I. Saved metadata ablation, k = 3.**

| Measure | Unfiltered | Filtered | Change |
|---|---:|---:|---:|
| Precision@3 | 0.777778 | 0.777778 | 0.000000 |
| Recall@3 | 0.916667 | 0.916667 | 0.000000 |
| Macro F1@3 | 0.819048 | 0.819048 | 0.000000 |
| Hit rate@3 | 1.000000 | 1.000000 | 0.000000 |
| MRR@3 | 1.000000 | 1.000000 | 0.000000 |
| Returned precision | 0.777778 | 1.000000 | +0.222222 |
| Negative-query pass rate | 0.000000 | 1.000000 | +1.000000 |
| Median retrieval time, seconds | 10.705266 | 2.607889 | -8.097378 |

Source: `metadata-ablation-20261215T135327556826Z.json`. Six positive and one negative question were repeated three times. The negative pass result represents one distinct negative question, not broad negative-query validation.

Filtering removed irrelevant returned pages without increasing the count of relevant pages among the fixed three positions. Therefore, returned precision increased by 22.22 percentage points while precision@3 and recall remained unchanged. A filtered result containing two relevant pages and no irrelevant pages has returned precision 1.0 but precision@3 of 2/3. These metrics answer different questions and should not be conflated.

The observed median retrieval reduction is approximately 75.64%. It applies to this prepared-engine retrieval diagnostic. It excludes engine preparation and answer generation, and does not establish the same reduction in full user-facing latency.

### B. Decomposition on the small corpus

**Table II. Original-query versus decomposed retrieval, k = 4.**

| Measure | Original query | Decomposition | Change |
|---|---:|---:|---:|
| Precision@4 | 0.722222 | 0.722222 | 0.000000 |
| Recall@4 | 1.000000 | 1.000000 | 0.000000 |
| Macro F1@4 | 0.814815 | 0.814815 | 0.000000 |
| Returned precision | 1.000000 | 1.000000 | 0.000000 |
| Mean time across all questions, seconds | 4.017802 | 5.712279 | +1.694476 |

Source: `.runtime/evaluations/decomposition-ablation-20261215T150656452835Z.json`. The baseline already retrieved every labeled relevant page for all nine positive questions. Decomposition could not increase recall above this ceiling and incurred additional cost. This is a negative result for applying decomposition indiscriminately to these simple fixtures.

### C. Revised decomposition on longer synthetic records

**Table III. Balanced subquery selection on seven challenge questions, k = 6.**

| Measure | Original query | Revised decomposition | Change |
|---|---:|---:|---:|
| Precision@6 | 0.476190 | 0.523810 | +0.047619 |
| Recall@6 | 0.821429 | 0.880952 | +0.059524 |
| Macro F1@6 | 0.569388 | 0.621769 | +0.052381 |
| Hit rate@6 | 1.000000 | 1.000000 | 0.000000 |
| MRR@6 | 0.904762 | 0.928571 | +0.023810 |
| Returned precision | 0.476190 | 0.523810 | +0.047619 |
| Mean time, seconds | 50.483694 | 101.256165 | +50.772471 |

Source: `.runtime/evaluations/decomposition-ablation-20261216T154311373128Z.json`, recorded as balanced subquery selection. The planner model was Groq-served `openai/gpt-oss-120b`; these values must not be attributed to the currently configured 20B model.

Precision improved by 4.76 percentage points and recall by 5.95 percentage points. Mean latency increased by approximately 100.57%, or about 2.01 times the original-query mean. This is an evidence-coverage/cost tradeoff rather than an efficiency improvement.

Earlier challenge artifacts dated 15–16 December recorded unchanged precision and recall for prior decomposition/selection variants. The improved variant was developed on these fixtures. Consequently, Table III is a development observation subject to tuning effects, not an independently held-out evaluation or a statistically established improvement over the base paper. The additional planner/retrieval/reranking work also prevents attribution of the gain solely to decomposition at equal compute.

### D. Claim verification and failure diagnosis

**Table IV. Available focused diagnosis latency evidence.**

| Measure | Query refinement policy | Targeted diagnosis policy |
|---|---:|---:|
| Complete paired questions | 1 | 1 |
| Shared initialization, seconds | 12.512634 | 12.512634 |
| Recovery-path overhead, seconds | 0.001221 | 0.001329 |
| Component-accounted total, seconds | 12.513855 | 12.513963 |
| Additional retrievals | 0 | 0 |
| Additional answer generations | 0 | 0 |
| Correction attempted | No | No |
| Model-accepted final answer | Yes | Yes |

Source: `.runtime/latency/diagnosis-latency-20261223T121428274629Z.json`, using Groq-served `openai/gpt-oss-20b`. Seven other saved focused-latency artifacts were rate-limited and do not supply valid completed policy pairs.

Because the initial answer was accepted, neither policy exercised correction. The approximately 0.000108-second difference is acceptance-path bookkeeping and does not demonstrate faster diagnosis or successful recovery. Failed/incomplete provider runs must not be silently omitted to claim a latency advantage.

**Table V. Current evidence status for the new experiments.**

| Quantity | Current defensible value/status |
|---|---|
| Provisional direct-claim candidates | 90; proposed class balance 30/30/30 |
| Provisional complete-answer candidates | 30; separate extraction-inclusive mode |
| Provisional recovery scenarios | 30; natural and controlled categories kept separate |
| Completed, independently labeled new verifier accuracy | N/A; not yet established |
| New verifier macro F1 / false-acceptance rate | N/A; not yet established |
| Independently verified correction success advantage | N/A; not yet established |
| Demonstrated repair-required latency reduction | None established by the available completed comparison |
| Fresh offline software regression suite | 164 tests passed; 52.474 seconds |

The offline suite exercises parsing, schema validation, evidence matching, classification metrics, request pacing/backoff, caching, annotation handling, shared-initial recovery and production adapters with mocked provider responses. It establishes software behavior on those cases, not live semantic accuracy or legal validity. The observed suite emitted non-failing unclosed-event-loop resource warnings during application import.

### E. Limitations and interpretation

The completed retrieval experiments are small, synthetic and used during development. Repeated questions and claims from the same document are correlated. The legacy PDF collection is not an evaluated real-judgment test set. Different historical/current model settings, unequal decomposition budgets, changing hosted services and uncontrolled latency measurements limit comparability.

Generator and reviewer can share the same model and produce correlated errors. Strict causal/absence checks may reject reasonable paraphrases or disclaimers, while selected pattern detection may miss differently worded assertions. A model's supported verdict or a matching quotation is not an independent factual label. False-premise correction should not be penalized simply for rejecting the premise, but evidence of incompleteness must not be stretched into a missing compensation amount or an unsupported explicit causal rationale.

The supported conclusion is that metadata filtering improved returned-page purity on the small fixtures, and revised decomposition improved retrieval coverage at additional cost on the longer fixtures. The implementation provides bounded claim review and correction, but their accuracy and efficiency benefits require the independent, repair-required experiments described in Section V. No numerical superiority over the published Legal Query RAG results is established here.

## VII. Conclusion and Future Work

VerdictAI implements a legal-document RAG workflow combining reviewed metadata scope, hybrid retrieval, cross-encoder reranking, optional bounded decomposition, evidence sufficiency checks, claim-level review and one-cycle diagnosis-directed correction. Saved synthetic retrieval experiments show improved returned precision from metadata filtering and a coverage improvement from revised decomposition, accompanied by greater decomposition latency. Available diagnosis timings do not exercise repair and therefore cannot establish a recovery speedup.

Future work should independently annotate the proposed claims and answerability references, run completed natural and controlled recovery comparisons, and evaluate fresh held-out legal documents with clear provenance. Two blinded reviewers should assess factual support, causal fidelity, completeness, premise correction and appropriate abstention, with disagreements resolved before final quality reporting. Further work includes compute-matched decomposition ablations, broader document/jurisdiction coverage, robust PDF extraction/OCR, persisted indexes, user isolation, calibrated abstention and assessment of generator–reviewer dependence. Genuine improvement should mean better independently verified answers at a measured cost, rather than more model approvals or faster rejection.

## References

[1] P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020. [Publisher record](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html).

[2] R. S. M. Wahidur, S. Kim, H. Choi, D. S. Bhatti, and H.-N. Lee, “Legal Query RAG,” *IEEE Access*, vol. 13, pp. 36978–36994, 2025, doi: 10.1109/ACCESS.2025.3542125. [DOI](https://doi.org/10.1109/ACCESS.2025.3542125); [institutional bibliographic record](https://scholar.gist.ac.kr/handle/local/9035).

[3] A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi, “Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection,” in *International Conference on Learning Representations*, 2024. [Paper](https://arxiv.org/abs/2310.11511).

[4] S.-Q. Yan, J.-C. Gu, Y. Zhu, and Z.-H. Ling, “Corrective Retrieval Augmented Generation,” arXiv:2401.15884, 2024. [Preprint](https://arxiv.org/abs/2401.15884).

[5] S. Min et al., “FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation,” in *Proceedings of EMNLP*, pp. 12076–12100, 2023, doi: 10.18653/v1/2023.emnlp-main.741. [Publisher record](https://aclanthology.org/2023.emnlp-main.741/).

[6] J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search with GPUs,” arXiv:1702.08734, 2017. [Preprint](https://arxiv.org/abs/1702.08734).
