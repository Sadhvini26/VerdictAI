# Figure captions and reporting limits

Fig. 1. Metadata-filtering comparison at k = 3 on six positive synthetic questions, each repeated three times. Returned precision rises while fixed-cutoff precision, recall and F1 remain unchanged. Quality values are macro averages after averaging repeats within each question.

Fig. 2. Original-query and revised decomposition retrieval at k = 6 on seven questions over four longer synthetic records. The planner was Groq-served openai/gpt-oss-120b. The revised policy was developed on these fixtures and uses additional computation; this is not a held-out or equal-compute evaluation.

Fig. 3. Retrieval latency tradeoffs. Left: median retrieval and reranking over 21 observations per metadata mode, including the negative question. Right: mean planning/retrieval/reranking time over seven challenge questions. Index construction and answer generation are excluded. Different corpora and summary statistics are used; compare bars only within each panel. These diagnostic measurements do not establish controlled end-to-end speedups.

Fig. 4. Recall@6 for all seven challenge questions, including questions with unchanged recall. Question text is provided in decomposition_question_mapping.csv. No difficult or unfavorable questions were removed from the source run.

Fig. 5. Decomposition on the small corpus at k = 4, macro-averaged over nine positive questions. Both modes already attain full labeled recall. Decomposition does not improve these quality metrics; mean time over all eleven questions rises from 4.018 to 5.712 seconds.

All figures are derived from saved JSON page identities and labels, with stored metrics checked against recomputation. No new API calls or experiments are made. PNGs are 600 DPI; PDF and SVG are vector alternatives. Axis origins are zero. Error bars are omitted because these plots do not establish statistical uncertainty or significance. Source hashes and numerical data are in figure_data_and_provenance.json.

There is no graph claiming improved verifier accuracy or faster successful diagnosis: completed independently annotated accuracy data and a completed repair-required comparison are unavailable. Candidate labels, offline tests and model acceptance must not be substituted for those measurements.
