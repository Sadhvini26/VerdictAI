# Research evaluation: claim verification and failure recovery

These tools evaluate the existing production implementation. They do not replace its
diagnosis policy, change the configured models, or require an OpenAI API key.
**No live benchmark is executed automatically.** A run without `--live` is a dry run.

## Files and production reuse

- `claim_verification_benchmark.py`: direct classification, separate end-to-end mode,
  annotation import, checkpoint/resume and rescoring without further inference.
- `failure_recovery_benchmark.py`: no correction, conventional query refinement and
  production VerdictAI diagnosis; natural and controlled experiments remain separate.
- `research_execution.py`: sequential HTTP budget, configurable pacing, bounded
  backoff/jitter, provider reset handling, successful-response caching and atomic checkpoints.
- `research_adapters.py`: actual production reviewer, retrieval, synthesis, diagnosis
  and repair adapters. Mode C calls `app._query_with_legal_review` itself.
- `research_annotations.py`: source validation, human approvals and blinded answer reviews.
- `research_statistics.py`: explicit-denominator metrics, descriptive statistics,
  document-cluster bootstrap confidence intervals, exact McNemar and Cohen's kappa.
- `research_reporting.py`: JSON/CSV/Markdown and PNG/SVG figures.
- `research_evaluation_ui.py`: separate Research Evaluation tab.
- `tools/create_research_benchmarks.py`: reproducible provisional candidate construction.

`legal_review_agent.py` exposes `review_claim_units`, the same verdict stage used
after extraction in `evaluate_legal`. Evaluation-only strict validation treats
malformed verdicts as errors; ordinary Ask behavior retains its prior validation
policy. `query_agents._complete` has a context-local opt-in research transport hook.
Outside research runs it follows the original path. `app.py` retains all existing
controls in Application and adds Research Evaluation. Matplotlib is the added
plotting dependency; model identifiers and thresholds are not changed.

## Installation and offline validation

From Windows PowerShell, with `.venv` activated:

```powershell
python -m pip install -r requirements.txt
python tools/create_research_benchmarks.py
python -m unittest discover -s tests -v
```

Do not rerun the generator over manually annotated files; keep approved versions
under a new filename. Generated labels are provisional author assessments, not
independent truth. Test fixtures/mocked responses are never research predictions.

## Candidate data and human validation

`research_benchmarks/claim_verification_benchmark.json` contains 90 candidates:
30 provisionally supported, 30 unsupported and 30 contradicted. They use exact
passages extracted from nine explicitly fictional repository PDFs (five two-page
samples and four eight-page challenge records). There are 10 question groups,
not 90 independent questions/documents. No unprovenanced legacy PDF is labeled
as a verified real legal judgment. File hashes and cited PDF page text are checked
before inference. The primary page field is a convenient anchor; every provided
evidence passage matters, especially for unsupported claims that have no supporting page.

Definitions:

- Supported: evidence explicitly supports or logically entails the complete assertion.
- Contradicted: evidence explicitly conflicts with it.
- Unsupported: evidence neither establishes nor contradicts it. Silence alone is not contradiction.

Use `claim_verification_blind_annotations.csv` for independent initial labeling:
it hides the proposed label, category and author reason. Fill `assigned_label`,
`reviewer`, `reviewer_reason` and `attest_reviewed=true` after reading the sources.
The nonblind `claim_verification_annotations.csv` additionally supports
`decision=approve|correct|reject` and `corrected_label`; it can introduce anchoring
bias and is better suited to a proposal-review workflow. Reviewer identity and
independence are self-reported, not verified by software.

```powershell
python claim_verification_benchmark.py annotate --benchmark research_benchmarks/claim_verification_benchmark.json --sheet research_benchmarks/claim_verification_blind_annotations.csv --attest-human-reviewed --output research_benchmarks/claims_human_reviewed.json
```

Rejected/ambiguous candidates should be reported as exclusions, not relabeled to
match predictions. Provisional or rejected labels never enter official quality
metrics. Do not automatically fill human fields from model verdicts.

The separate `claim_verification_end_to_end_benchmark.json` contains 30 complete
answer candidates and has its own annotation sheets. Direct mode supplies one
claim to the production verdict stage without extraction. End-to-end mode uses
production extraction plus review. Its answer-level label is contradicted if any
unit is contradicted, else unsupported if any unit is unsupported, else supported.
Do not pool the two modes' metrics or treat extracted units as independent cases.

## Claim runs: dry run, pilot, full selection and resume

```powershell
# No inference; verifies sources and creates pending-results reports/figures.
python claim_verification_benchmark.py run --dry-run --limit 90 --output .runtime/research/claims-preflight

# ONE actual candidate; provisional predictions are allowed, official accuracy stays pending.
python claim_verification_benchmark.py run --live --start 1 --limit 1 --max-requests 3 --delay 3 --output .runtime/research/claims-pilot

# Two manually validated candidates only.
python claim_verification_benchmark.py run --live --benchmark research_benchmarks/claims_human_reviewed.json --approved-only --start 1 --limit 2 --max-requests 8 --delay 3 --output .runtime/research/claims-reviewed-pilot

# Select the full dataset, but cap each invocation's request spending.
python claim_verification_benchmark.py run --live --benchmark research_benchmarks/claims_human_reviewed.json --limit 90 --max-requests 20 --delay 5 --output .runtime/research/claims-full

# Continue that same selection/configuration after budget or quota permits.
python claim_verification_benchmark.py run --live --resume --benchmark research_benchmarks/claims_human_reviewed.json --max-requests 20 --delay 5 --output .runtime/research/claims-full

# Complete-answer extraction/review: separate folder and benchmark.
python claim_verification_benchmark.py run --live --mode end_to_end --benchmark research_benchmarks/claim_verification_end_to_end_benchmark.json --limit 1 --max-requests 5 --output .runtime/research/answers-pilot
```

A request budget is a maximum, not additional provider quota. Pacing may still be
insufficient for your model's token allowance. Default retries are two; configure
`--retries` and `--max-wait` as needed. Headers take precedence where present;
known daily limits or waits beyond the bound pause instead of sleeping indefinitely.
No credential rotation is implemented. SDK retries remain zero.

Resume preserves the selected IDs; start/limit do not replace them. Keep the same
mode, source code, model settings and software environment. Source/configuration
changes are rejected. Successful cases are skipped; permanent schema/provider
errors remain recorded rather than being rerun until a favorable verdict appears.
Successful HTTP responses from interrupted stages are cached privately. An
unfinished stage may repeat local computation, but does not need to spend another
request on identical cached inputs. Do not edit the checkpoint.

After human annotation, rescore saved predictions with **no new inference**:

```powershell
python claim_verification_benchmark.py score --benchmark research_benchmarks/claims_human_reviewed.json --output .runtime/research/claims-pilot
```

Only annotation changes are allowed for rescoring: source/claim/evidence content
must match the original inference dataset.

## Recovery data and comparison protocol

`failure_recovery_benchmark.json` has 30 candidate scenarios, including contradicted
findings, fabricated facts/amounts, causal claims, partial support, missing evidence,
low relevance, false premises, abstention and no-correction controls. Category tags
are hypotheses; the real initial reviewer determines the actual observed failure.
Candidate answerability/disposition labels remain provisional. A separate
`failure_recovery_annotations.csv` and the recovery CLI's `annotate` command support
manual approval/correction of those labels.

**Natural:** retrieve, assess context, generate once and review using production
functions. Keep initial successes; do not regenerate until a desired failure occurs.
Valid insufficiency can stop before answer generation, as in the real application.

**Controlled:** supply the deliberately injected draft and review it with the real
model. The pre-generation gate is explicitly bypassed for this post-generation
component experiment, consistently for all modes. Selected scenarios deliberately
restrict initial evidence to the first retrieved page. No initial synthesis call
is counted for an injected draft. Do not call these natural model failures or
combine their aggregate results with natural runs.

All modes share the original question, reviewed metadata restrictions, initial
passages, draft, review, model settings and thresholds. A is no correction. B uses
the existing `refine_query`, then the production corrective retrieval, context
assessment, synthesis against the ORIGINAL question and final claim review. C
uses the actual production diagnosis/repair implementation. Both corrective modes
have one logical opportunity and use the same final review mechanism.

The initial page cutoff is 3. Both correction methods use the production corrective
retrieval cutoff of 6 new unique pages, merged with initial evidence (maximum 9).
Mode C does not receive a different corpus or gold passages. A direct repair can
avoid retrieval entirely. B/C order alternates. Decomposition is off. One repeat
is the primary experiment; repetitions are nested within their question/document.

## Recovery execution

```powershell
python failure_recovery_benchmark.py run --dry-run --category controlled --limit 30 --output .runtime/research/recovery-controlled-preflight
python failure_recovery_benchmark.py run --dry-run --category natural --limit 30 --output .runtime/research/recovery-natural-preflight
```

For CLI live runs, stop other memory-heavy app servers, open
`research_benchmarks/metadata_review_candidate.json`, verify it against the PDFs,
and only then supply the confirmation flag. CLI indexing uses a run-local upload
folder rather than replacing the normal application's runtime uploads.

```powershell
python failure_recovery_benchmark.py run --live --category controlled --start 1 --limit 1 --repeats 1 --max-requests 10 --delay 5 --confirm-metadata-reviewed --metadata-file research_benchmarks/metadata_review_candidate.json --output .runtime/research/recovery-controlled-pilot

python failure_recovery_benchmark.py run --live --category natural --start 1 --limit 2 --max-requests 15 --delay 5 --confirm-metadata-reviewed --metadata-file research_benchmarks/metadata_review_candidate.json --output .runtime/research/recovery-natural-pilot

python failure_recovery_benchmark.py run --live --category controlled --limit 30 --max-requests 20 --delay 5 --confirm-metadata-reviewed --metadata-file research_benchmarks/metadata_review_candidate.json --output .runtime/research/recovery-controlled-full

python failure_recovery_benchmark.py run --live --resume --category controlled --repeats 1 --max-requests 20 --delay 5 --confirm-metadata-reviewed --metadata-file research_benchmarks/metadata_review_candidate.json --output .runtime/research/recovery-controlled-full
```

Use a different output directory for natural full runs. The checkpoint freezes
selected cases, category and repeat count; it caches shared initialization across
modes and resumes completed stages. It never treats an interrupted policy as a
successful recovery. Do not mix earlier historical outputs from different models
with these runs.

## Output files and figures

Claim runs write `claim_verification_results.json/.csv`,
`claim_verification_summary.json`, `claim_verification_report.md`,
`claim_verification_confusion_matrix.png` and `claim_verification_metrics.png`.
Recovery runs write `failure_recovery_results.json/.csv`,
`failure_recovery_summary.json`, `failure_recovery_report.md`,
`human_evaluation_sheet.csv`, a second reviewer sheet and a PRIVATE mapping, plus:

- `recovery_rate_comparison.png`
- `recovery_latency_comparison.png`
- `retrieval_calls_comparison.png`
- `generation_calls_comparison.png`
- `groundedness_comparison.png`

Figures are 300-DPI PNGs with SVG companions. Use their intended double-column
width rather than shrinking labels excessively for an IEEE layout. With no valid
measurements/annotations, figures explicitly show pending/no-data text instead of
fabricated values. Dry-run files are not experimental observations.

## Metric definitions and denominators

All rate objects retain numerator, denominator, fractional value and percentage.
Zero denominators give null/N/A. Confusion-matrix rows are human-approved classes;
columns are predicted classes. Official quality scores use completed predictions
with human-approved labels. API/schema failures are not class predictions.

- Accuracy: correct predictions / scored claims.
- Class precision: class true positives / predicted class count.
- Class recall: class true positives / gold class count.
- Class F1: `2TP/(gold_count+predicted_count)`.
- Macro scores: unweighted average across three defined class metrics; an undefined
  class leaves the macro metric undefined, not silently zero.
- Weighted F1: class F1 weighted by human-labeled class support.
- False acceptance: unsafe gold claims predicted supported / unsafe gold claims.
- False rejection: supported gold claims predicted unsafe / supported gold claims.
- Unsupported/contradicted detection: corresponding class recall.
- Binary unsafe detection merges unsupported and contradicted; its precision,
  recall, F1 and confusion counts are separate from three-class scores.
- Completion: completed cases / selected cases. Error rate: errored attempts /
  completed-plus-errored cases. Pending cases do not become correct predictions.
- Model recovery: accepted corrected answers / eligible initial model failures.
  Both completed-case and all-known-eligible-attempts denominators are reported;
  unknown initial outcomes and a conservative bound are included separately.
- Abstention is not successful recovery. Answer coverage includes all selected
  attempts. Empty/withheld answers are not assigned perfect groundedness.
- Retrieval/generation reduction: `(B-C)/B` on completed paired cases. Generation
  counts mean answer-synthesis invocations; HTTP generation requests are distinct.
- Latency reduction: `(B-C)/B`, with wall and active processing reported separately.
  Negative reductions are legitimate regressions.
- Groundedness is a model-supported-claim fraction, not independent accuracy.
  Remaining rejected units refer to diagnostic final drafts, including withheld drafts.

Shared initial time and recovery time are recorded separately. Their sum is a
component-accounted end-to-end proxy, not independently deployed response time.
Wall time includes enforced waits; active processing excludes those waits but
includes network/local processing and failed-call processing. Retry-free,
both-model-accepted pairs are identified separately. Actual HTTP attempts, failed
requests and returned token usage are recorded; missing token usage remains null,
with usage coverage reported. Response-cache replays do not spend new requests or
duplicate token charges. Time between separate invocations is calendar elapsed
time, not active inference time.

Reports include n, mean, median, sample standard deviation and empirical P95.
Document-cluster bootstrap intervals retain related claims/questions/repeats
together. Fewer than two source clusters yield no interval; fewer than ten are
explicitly exploratory. Paired recovery/latency differences use paired records.
McNemar's exact test aggregates correlated questions/repeats within each document;
its p-value is not an automatic significance claim or multiple-comparison correction.

## Independent answer quality

Give ONLY the two shuffled human evaluation CSVs to reviewers; keep the PRIVATE
mapping, verdicts and experimental reports hidden. Blank presented answers denote
withholding/abstention. Initial drafts are included for judging actual correction
quality; stages/modes are hidden. Fill true/false for factual correctness against
the evidence, support, completeness and relevance; use true/false/NA for appropriate
abstention, identify one reviewer per sheet and add comments. Do not copy agent
verdicts. Two reviewers must have distinct identifiers.

```powershell
python failure_recovery_benchmark.py human-score --output .runtime/research/recovery-controlled-pilot --sheets path/to/reviewer1.csv path/to/reviewer2.csv
```

This writes `human_verified_recovery_summary.json` separately from model metrics
and appends it to the report. Cohen's kappa is calculated per applicable binary
field when two reviewers supply labels. Disagreements/unreviewed items are excluded
with explicit denominators and listed for adjudication; resolve them before
confirmatory claims. Existing manually completed sheet fields are preserved when
more completed cases are added. Software cannot verify reviewer independence or
legal expertise.

## Gradio

```powershell
python app.py
```

Application retains the existing Ask and retrieval/decomposition/latency controls.
Research Evaluation has claim preview/annotation status, case-range and request
budget controls, dry/live selection, run/resume, metrics/graphs/downloads and human
annotation import. For recovery, index exactly the benchmark's nine PDFs using the
normal metadata review flow. The tab reuses those loaded local models. Only one
research job runs at a time; the context-local request hook does not replace normal
Ask behavior in other requests. Do not manually change global model settings while
an experiment runs.

## What can be reported in a paper

Publish actual predictions with source hashes, model/configuration/software,
dataset version, timestamps, selected ranges, all failures and annotation protocol.
Provisional labels and mocked software tests cannot establish verifier accuracy.
Controlled failures establish behavior on injected inputs, not natural failure
frequency. Model acceptance is not independently verified answer correctness.
Faster abstention or a no-recovery case is not evidence of faster correct recovery.

These synthetic documents and candidate questions are development material, not
an independently validated real-judgment held-out corpus. Small numbers of source
documents, repeated claims, correlated generator/reviewer errors, strict audit
false rejections, metadata/parser limitations and hosted-model drift constrain
external validity. Tune on development data, then evaluate fresh independently
labeled held-out sources. Report negative results and uncertainty. No performance
advantage is hardcoded or guaranteed.
