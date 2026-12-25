# VerdictAI: system implementation and experimental setup

Updated 23 December 2026. Claim verification and failure diagnosis remain active.
Answer-policy comparisons against a paper-style baseline and the three-way
experiment workflow have been removed. Existing metadata/decomposition tools
remain available. Historical results are not current improvement claims.

## 1. Scope of the implementation

VerdictAI is a Python application for answering questions from uploaded legal
PDFs. It combines reviewed document metadata, hybrid retrieval, optional query
decomposition, evidence-constrained generation, claim-level review and bounded
failure handling. A Gradio interface provides document ingestion, interactive
questions and paired comparisons with downloadable JSON artifacts.

The original repository already contained hybrid retrieval, recursive chunks,
reranking, generation, evaluation and query refinement. Our additions extend
that application with metadata handling, page-level measurements, decomposition,
claim-level checking, explicit diagnosis and reviewable experiments. The current
implementation does not reproduce the original paper's fine-tuning procedure,
domain-adapted checkpoints or complete evaluation datasets.

The Legal Evaluation Agent is a specialised workflow around a hosted
general-purpose model. It has not been separately trained on legal verification
data. Failure diagnosis is a deterministic policy using that model's verdicts.

## 2. Runtime architecture

```mermaid
flowchart TD
    A[Upload PDFs] --> B[Extract and review metadata]
    B --> C[Validate PDF hashes and index chunks]
    Q[Question and optional explicit filters] --> F[Select eligible documents]
    C --> F
    F --> P{Decomposition enabled?}
    P -->|No| R[Original-question hybrid retrieval]
    P -->|Yes| D[Plan subquestions and merge candidates]
    D --> R2[Rerank and select subquestion evidence]
    R --> S{Context sufficient?}
    R2 --> S
    S -->|No| W[Insufficiency response or evaluation error]
    S -->|Yes| G[Generate from retrieved passages]
    G --> E[Claim extraction and evidence evaluation]
    E --> X[Failure diagnosis]
    X -->|Pass| O[Return answer and review]
    X -->|Contradiction or unsupported relationship| V[Revise answer from evidence]
    X -->|Unsupported claim or weak context| T[Additional search in same filtered corpus]
    V --> E2[Evaluate revised answer]
    T --> E2
    E2 --> J{Accepted?}
    J -->|Yes| O
    J -->|No or unavailable| Z[Withhold answer]
```

The diagram describes the optional legal-review Ask path. The existing broad
triad evaluation/refinement path remains available. In the legal-review path,
there is at most one correction cycle; a second evaluation does not open an
unbounded loop. If additional retrieval returns no new page, an unsupported
draft may instead be revised once using existing evidence.

## 3. Document ingestion and metadata

PDF text is extracted using LlamaIndex's file reader. Each extracted page
retains its filename and page label for source attribution and page-level
evaluation. OCR for scanned documents is not implemented.

Before indexing, `metadata_extraction.py` reads labelled fields for court,
decision year, case reference, jurisdiction and topics. Its sampled excerpt
uses the first three pages and the last page where available. Optional Groq
extraction processes a bounded excerpt of up to 16,000 characters when local
fields are incomplete. The user reviews and confirms the resulting JSON.
SHA-256 hashes bind the reviewed metadata to the exact PDF bytes; a changed
upload requires a new review.

The confirmed fields are attached to nodes. These legal metadata fields are
excluded from embedding and generation metadata text, allowing the filter to
operate without adding their contents as textual retrieval features. Ordinary
source metadata such as filenames may still be included by the framework.

Question metadata is extracted using standalone years and matches against
known catalog values. Explicit JSON filters override matching inferred fields.
Values within one field are alternatives (OR); different fields must all
match (AND). Children are retained only if their base node is eligible. No
matching document leads to an insufficiency response rather than a search
over a different corpus. This is rule-based matching, not a general logical
parser for every possible jurisdiction/date condition.

## 4. Chunking and hybrid retrieval

| Component | Implemented setting |
|---|---|
| Base chunks | `SentenceSplitter`, 512-token target, 64-token overlap |
| Child chunks | 128 and 256 tokens, each with 32-token overlap |
| Parent links | `IndexNode` links child chunks to their base node |
| Embedding | `avsolatorio/GIST-large-Embedding-v0` |
| Embedding dimensionality | 1,024, verified by model output; runtime probes dimension |
| Vector index | FAISS `IndexFlatL2` |
| Sparse retrieval | BM25 over base nodes |
| Dense retrieval | Vector retrieval followed by recursive parent resolution |
| Reranker | `BAAI/bge-reranker-large` cross encoder |
| Branch candidate cap | `c(k) = max(5, 3k)`, bounded by index size |
| Hybrid union | Deduplicate using node ID |
| Final cutoff | First `k` unique pages after ranking |
| Interactive Ask cutoff | `k=3` |

Token targets use the splitter's tokenizer, not a word count. The FAISS index
computes L2 neighbours over the indexed vectors. The benchmark's final ranking
is limited to the retrieved candidate pool; the cross encoder does not rank
every page in the corpus exhaustively. A page is represented by its highest
ranked candidate chunk. Thus page retrieval success does not prove that every
relevant sentence on that page was included in the answer context.

The model cache resolves locally downloaded snapshots before attempting model
downloads. Reranker weights are shared across query engines, with independent
processor settings. Loading locks prevent duplicate concurrent initialization.
Windows commit-memory checks report obvious shortages before mapping weights.
These mechanisms do not change the configured model or Windows paging settings.

## 5. Optional query decomposition

The planner uses a JSON response containing up to three subquestions. It is
instructed to preserve dates, entities, negation and scope while separating
coherent issues. An empty plan denotes a simple question. Invalid JSON,
malformed questions, duplicates or provider failure result in original-query
retrieval. No benchmark relevance labels are supplied to the planner.

The original question and each subquestion search the same index selected
using the original question's metadata. Sparse and dense candidate streams
are interleaved before bounded merging. If the candidate union exceeds the
budget, candidates are taken across the question streams in rounds.
The merged pool has at most `2c(k)` nodes and is reranked against the original
question. Each subquestion additionally reranks at most `min(8, 2k)` of its
eligible merged candidates against that subquestion.

Final selection first retains the leading original-question result. For `s`
nonempty subquestion rankings, it makes `floor((k-1)/s)` rounds of distinct-page
selection across those rankings, then fills remaining slots from the original
ranking. When `k` is small relative to `s`, that quota can be zero; evidence
coverage is not guaranteed for every subquestion. The original candidate
stream participates in merging, but not every original candidate survives a
capped merge.

At `k=6`, the branch cap is 18 and merged reranking is capped at 36 nodes.
Three subquestions can add up to 24 short reranking pairs. Up to four hybrid
searches and a planner call are possible. Consequently, the decomposition
comparison does not use equal compute budgets.

## 6. Context assessment and generation

Before generation, the context checker determines whether the retrieved
passages answer every requested part. A sufficient verdict requires exact
contiguous supporting quotations with valid zero-based passage indices.
Whitespace normalization is permitted; word boundaries prevent matching
`complete` inside `incomplete`. Context input is limited to 60,000 characters.
If a why/how question appears to have a false premise, an additional review can
check for an explicitly opposite finding. A missing separate amount or result
still makes the complete question insufficiently supported.

Provider failure and invalid assessment evidence are reported as evaluation
unavailability. These are not evidence that the documents lack information.
The current prompt was revised after a network-failed experiment and a model
response that incorrectly claimed its supplied passages were absent. Those
changes must not be attributed retroactively to earlier saved results.

Supported context is passed to LlamaIndex compact synthesis using the original
question. The answer prompt prohibits invented authorities, citations, amounts
and facts, requests concise responses and corrections of false assumptions,
and requires fictional summaries to be identified as such. Generation is
nonstreaming. Compact synthesis may require more than one model call if the
assembled context exceeds the model's prompt budget.

## 7. Legal Evaluation Agent

The active module is `legal_review_agent.py`. Its ordinary review uses two
structured model calls:

1. Extract every factual or legal assertion, retaining dates, negations,
   limitations and causal connections. Headings are excluded.
2. Evaluate each claim using numbered retrieved passages, returning supported,
   contradicted or unsupported, passage IDs and an explanation. The evaluator
   also assesses answer relevance, context relevance, question coverage and
   completeness of extraction.

The answer limit is 20,000 characters and extraction must return 1–40 units.
Malformed or missing per-claim verdicts are treated as unsupported. Invalid
global review structure makes evaluation unavailable. The parser validates
passage references, but general semantic support remains a model judgment.

Sensitive causal and absence statements are additionally identified in the
original answer, preventing extraction from silently dropping a connector such
as “because.” Their audit requires explicit model confirmation and a matching
contiguous source quote establishing the relationship or asserted scope.
A stricter audit replaces an exact duplicate claim verdict. A separate audit
unit can be added if the extracted claims omitted that original statement.
The resulting support score therefore concerns reviewed claim/audit units,
not a guaranteed linguistically unique set of atomic propositions.

The displayed groundedness is `supported_units / reviewed_units`. Normal
acceptance requires all reviewed units to be supported, context sufficiency,
and relevance thresholds. An evidence-backed false-premise decision can supply
an explicit alternative acceptance basis when numeric relevance remains low.
It must anchor the assumption in the question, the correction in the answer
and the contradicting text in a retrieved passage, with confirmation that all
requested parts are resolved. Scores remain unchanged and the UI explains
this decision. An unsupported claim cannot be overridden by this route.

These checks assess support in the supplied evidence. They do not establish
legal correctness, validity of the documents, complete retrieval, or freedom
from model error. The agent uses the same configured model family as the
generator in the current Groq experiment.

## 8. Failure diagnosis and bounded correction

| Observed condition | Action |
|---|---|
| Evaluation unavailable | Withhold the answer |
| Initial context insufficient | Stop before generating an answer |
| Post-generation review finds incomplete evidence | Search again in the same filtered corpus |
| Contradicted claim | Revise from existing evidence |
| Unsupported causal/absence statement | Remove or rewrite that assertion directly |
| Other unsupported claim with sufficient, relevant context | Rebuild from supported claims; use validated source excerpts if necessary |
| Unsupported claim with weak context | Additional search in the same filtered corpus |
| Low context relevance | Additional search |
| Low answer relevance | Revise answer |
| Supported, evidence-anchored false-premise correction | Accept with the explicit correction basis |
| All normal acceptance conditions met | Accept |

Additional search uses a refined query, the same filtered engine and up to six
unique-page results; no benchmark labels are used. New evidence is merged with
existing evidence. The corrected answer addresses the original question.
Every revised answer is evaluated again. Unresolved failure is withheld after
the correction budget, and an evaluation outage is recorded as an error.

Policy `2026-12-21.1` replaces free-form answer rewriting with supported-claim
reconstruction. It retains previously supported claim text with valid evidence
IDs and drops rejected assertions; when an audit rejects a relationship, the
repair conservatively avoids sensitive relationship wording in retained claims.
If no claim can be reused, or new evidence must answer a missing part, a model
selects exact source excerpts whose text occurrence is validated before final
review. Reusing supported claims needs no generation call, but still needs
review and can still be withheld if the resulting answer is incomplete.
The latest changes do not retroactively alter the historical results below.

Threshold defaults are answer relevance 0.60, context relevance 0.50 and
groundedness 0.60. Claim-level acceptance is stricter than the groundedness
threshold alone, because every reviewed unit must be supported. These are
prototype defaults, not independently calibrated legal-safety guarantees.

## 9. Model configuration and environment

| Item | Observed configuration |
|---|---|
| Host operating system | Windows; Python reports build `10.0.26300` |
| Processor | Intel Core i7-8665U CPU at 1.90 GHz |
| Logical processors | 8 |
| Installed memory | Approximately 16 GB; earlier OS reading was 15.82 GiB usable |
| Python | 3.11.9 |
| Current hosted generator/planner/reviewer | `openai/gpt-oss-120b`, served by Groq |
| Optional OpenAI evaluator | `gpt-4o-mini`; not used in the valid Groq-only comparison |
| Local embedding snapshot | `7831200e2f7819b994490c091cf3258a2b821f0c` |
| Local reranker snapshot | `55611d7bca2a7133960a6d3b71e083071bbfc312` |

`openai/gpt-oss-120b` is a model identifier on Groq, not evidence that the
application uses an OpenAI API key. The code default remains
`llama-3.3-70b-versatile`, but the `.env` setting and relevant saved artifacts
identify `openai/gpt-oss-120b`. Report the actual experiment model, not merely
the source-code default. Embedding and reranking are local; hosted generation
runs on provider infrastructure whose accelerator details were not recorded.
Exact device and hardware-load records were not stored for each historical run.

Structured helper calls use temperature 0 and JSON mode; other helper agents
use temperature 0.2. Default helper output limits are 1,024 tokens for JSON
and 512 otherwise. Legal extraction/review helpers request up to 4,096 tokens,
answer revision up to 1,024, and Groq baseline scoring up to 1,024. Main answer
synthesis does not explicitly override Groq's temperature or maximum output
tokens: the installed wrapper defaults to temperature 0.1 and an unset token
limit. No experiment-wide seed or immutable hosted-model revision is enforced.

Observed major package versions are LlamaIndex core 0.14.24, Gradio 5.49.1,
Sentence Transformers 5.1.2, Transformers 4.57.6, FAISS CPU 1.15.0, pypdf
6.10.0, NumPy 2.3.5 and PyTorch 2.15.0. These are installed observations;
consult `requirements.txt` for direct pins. The PyTorch observation is not a new requirements pin.

## 10. Datasets and labels

All completed results below use synthetic development fixtures. No real legal
corpus, independent train/development/test split or held-out answer-quality
annotations have been established by these experiments.

| Corpus or benchmark | Size and purpose |
|---|---|
| Original sample corpus | Five PDFs; two pages each; 10 pages and approximately 959 extracted words |
| Original topics | Privacy 2017; digital privacy 2022; property 2020; contract 2022; employment 2023 |
| Retrieval benchmark | Seven questions: six positive and one no-relevant-page question |
| Original decomposition benchmark | 11 questions: nine positive and two negative |
| Challenge corpus | Four fictional records; eight pages each; 32 pages and approximately 7,596 extracted words |
| Challenge questions | Seven positive questions, including cross-record/multi-issue questions |

The challenge records are Aster benefits, Beacon hospital, Cobalt procurement
and Delta archive migration. Their explicit findings and remedies are separated
from background pages with overlapping vocabulary. Repeated background text
and the synthetic design limit external validity. The challenge generator
reproduces PDF bytes and matching hashes.

Retrieval references enumerate relevant filename/page pairs, and benchmark
hashes check corpus identity. An empty relevance list denotes a negative
retrieval case. Answer benchmarks additionally store expected disposition and
reference notes. Reference notes and page relevance labels are not supplied
to the planning, generation or evaluation agents.

## 11. Experimental protocols

### Experiment A: metadata-filtering ablation

Compare unfiltered and filtered retrieval on the original sample corpus using
the same embedding, hybrid branches, reranker and final `k=3`. The main paired
run uses three repeats per question, or 42 observations (7 × 3 × 2). Order
alternates across question/repeat combinations. Filtered indexes are prepared
before measurement. Timing includes retrieval, query-side filtering overhead
inside the callback and reranking; it excludes index building, generation and
evaluation. Positive metrics are averaged across repeats within a question,
then macro-averaged over positive questions. Negatives are scored separately.

### Experiment B: query-decomposition ablation

Compare original-query retrieval with the decomposed pipeline on the same
metadata-filtered index for each question. Index preparation occurs outside
both timers; execution order alternates by question. Both modes use the same
final `k` and labels. Planner failure falls back to original-query retrieval.
The original fixture used `k=4` in the displayed ceiling-saturated test. The
revised challenge run used `k=6`, seven questions and one paired observation
per question (14 observations). Timing includes planning, retrieval and
reranking, and excludes preparation, answer generation and answer evaluation.

Decomposition receives more searches and reranking work. These comparisons
measure the combined decomposition/selection policy, not the isolated planner
under an equal inference budget. Candidate recall is available for decomposed
runs; the ordinary path does not currently export the same candidate diagnostic.

### Failure diagnosis recovery-latency check

Start `python app.py`, index the same PDFs, enter an answerable question in
**Failure diagnosis latency check**, and select one to three paired repeats.
No paper benchmark or OpenAI key is needed; Groq handles generation and claim
review. Both methods share the metadata-filtered corpus, embedding/reranker
settings, original-query retrieval, context assessment, draft and initial claim
review. Decomposition is disabled. If the draft already passes, both return
without recovery and the diagnostic reports that savings were not exercised.

Otherwise query refinement makes one retrieval query. If changed, it retrieves,
checks context for the original question, regenerates against that question and
reviews once. Targeted diagnosis runs the production correction policy: repair
supported text directly when evidence suffices, or search once when evidence is
weak. Every repaired answer is reviewed and there is at most one correction.

Method order alternates across repeats. Shared initialization costs are assigned
to both modes and added to separately measured recovery costs. These are
component-accounted times, not independent end-to-end runs. Index preparation
is excluded; provider/network and local load remain uncontrolled. Helper counts
exclude synthesis internals and SDK retries, so they are not total API costs.

Results in `.runtime/latency/` record draft/evidence/claim assessments, errors,
acceptance, retrieval/generation/helper counts, shared and recovery times, model
identifier and diagnosis policy version. Withheld drafts are diagnostic artifacts.
Provider limits stop the run. Complete error-free pairs enter the summary;
failed/incomplete pairs are retained and never count as successful abstentions.

The table reports mean recovery and accounted seconds, and median paired change
(diagnosis minus refinement). Negative means faster measured recovery on these
pairs. Check final answers and acceptance alongside timing: an earlier abstention
is not evidence of faster successful answering. Model acceptance is not independent
correctness verification. Several questions requiring different recovery actions
and independently reviewed answers are needed to assess whether speed gains
preserve quality. Offline tests establish functionality, not a latency improvement.
