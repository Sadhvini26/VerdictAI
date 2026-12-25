## VI. RESULTS AND DISCUSSION

**Historical document notice ? 25 December 2026:** The standalone claim/recovery research evaluation tools, provisional benchmark files and diagnosis latency-comparison interface have been removed. Production claim verification and failure diagnosis remain active. Benchmark-tool and 90-claim/30-scenario descriptions below record the earlier implementation, not currently available functionality. Saved historical measurements remain unchanged.

The results below are derived from saved paired retrieval experiments. They compare configurations within the implemented application rather than reproduce the published Legal Query RAG baseline. Claim-verification and failure-recovery outcomes are distinguished from retrieval measurements.

### A. Effect of Metadata Filtering

Table I compares unfiltered and metadata-filtered retrieval at k = 3. The experiment used six positive questions and one negative question, each repeated three times. Quality metrics are macro-averaged over positive questions after averaging repetitions within each question.

**TABLE I. METADATA-FILTERING RESULTS**

| Metric | Unfiltered | Filtered |
|---|---:|---:|
| Precision@3 | 0.778 | 0.778 |
| Recall@3 | 0.917 | 0.917 |
| Macro F1@3 | 0.819 | 0.819 |
| Returned precision | 0.778 | 1.000 |
| Median retrieval time (s) | 10.705 | 2.608 |

Metadata filtering increased returned precision by 22.22 percentage points, removing irrelevant returned pages without increasing relevant-page coverage. Fixed-cutoff precision remained unchanged because missing positions still count as misses. The negative question returned no pages after filtering, whereas unfiltered retrieval returned irrelevant pages. This observation covers only one distinct negative question.

Median retrieval time decreased by 75.64%. This diagnostic excludes index preparation, answer generation and evaluation; it does not establish the same reduction in full application latency. Fig. 1 illustrates the quality comparison.

### B. Effect of Query Decomposition

On the small corpus at k = 4, both modes achieved recall of 1.000, precision of 0.722 and macro F1 of 0.815. Decomposition therefore provided no quality gain, while mean time increased from 4.018 to 5.712 seconds.

Table II presents the revised decomposition policy on seven questions over four longer synthetic records at k = 6. The historical planner was Groq-served openai/gpt-oss-120b.

**TABLE II. REVISED DECOMPOSITION RESULTS**

| Metric | Original query | Revised decomposition |
|---|---:|---:|
| Precision@6 | 0.476 | 0.524 |
| Recall@6 | 0.821 | 0.881 |
| Macro F1@6 | 0.569 | 0.622 |
| MRR@6 | 0.905 | 0.929 |
| Mean pipeline time (s) | 50.484 | 101.256 |

Precision and recall improved by 4.76 and 5.95 percentage points, respectively. However, mean latency increased by 100.57%, reflecting additional planning, retrieval and reranking. Figs. 2 and 3 show the coverage gains and processing-cost tradeoff. Earlier selection variants did not improve precision or recall; the revised policy was developed on these fixtures. The result is therefore a development observation under unequal compute budgets, not a held-out improvement over the published paper.

### C. Claim Verification and Failure Diagnosis

The completed focused diagnosis comparison accepted the initial answer in both policies. Neither performed additional retrieval or generation. Component-accounted times were 12.513855 seconds for query refinement and 12.513963 seconds for diagnosis. Since correction was unnecessary, these measurements do not demonstrate faster recovery.

The 90 provisional claims and 30 recovery scenarios support subsequent evaluation but are not completed independently labeled experiments. Verifier accuracy, false-acceptance rate and human-verified recovery improvements remain unestablished. The 164 passing offline tests validate tested software behavior rather than semantic or legal accuracy.

### D. Interpretation and Limitations

The observations support improved returned-page purity from metadata filtering and improved challenge-set coverage from revised decomposition at greater computational cost. The experiments use small synthetic development collections, correlated repetitions and diagnostic timing. Generator–reviewer dependence and provider variability further constrain interpretation. No statistical significance, independently verified answer-quality improvement or diagnosis latency advantage is established by these results.

---

### Figure files and captions

These links are supporting material, not part of the manuscript body. PNGs are 600 DPI; matching PDF and SVG files are available in `paper_figures/`.

- [Fig. 1: Metadata quality comparison](paper_figures/fig1_metadata_retrieval_quality.png). Returned precision improves while fixed-cutoff precision, recall and macro F1 remain unchanged.
- [Fig. 2: Challenge decomposition quality](paper_figures/fig2_decomposition_retrieval_quality.png). Macro retrieval scores on seven development questions at k = 6; compute budgets differ.
- [Fig. 3: Latency tradeoffs](paper_figures/fig3_retrieval_latency_tradeoffs.png). Left: metadata median retrieval time. Right: challenge mean planning/retrieval/reranking time. Compare only within panels because the corpora and summary statistics differ.
- [Supplement: All seven question-level recall pairs](paper_figures/fig4_decomposition_per_question_recall.png).
- [Supplement: Small-corpus no-gain result](paper_figures/fig5_small_corpus_no_quality_gain.png).

### Numerical provenance

- Table I: `metadata-ablation-20261215T135327556826Z.json`.
- Small-corpus comparison: `.runtime/evaluations/decomposition-ablation-20261215T150656452835Z.json`.
- Table II: `.runtime/evaluations/decomposition-ablation-20261216T154311373128Z.json`.
- Completed diagnosis comparison: `.runtime/latency/diagnosis-latency-20261223T121428274629Z.json`.
- Offline validation: `.runtime/audits/research-validation-20261224.json`.

Graphs can be regenerated without model calls:

```powershell
.\.venv\Scripts\python.exe tools/plot_saved_paper_results.py
```

The graph generator recomputes retrieval metrics from saved page identities and labels, checks them against stored observations, and records source hashes in `paper_figures/figure_data_and_provenance.json`. No new performance run was conducted to generate the figures.
