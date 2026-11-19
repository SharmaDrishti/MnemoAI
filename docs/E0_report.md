# E0 diagnostic report

## Scope and reproducibility

The protocol and hypotheses were recorded in [E0_plan.md](E0_plan.md) before the metric run. Schema inspection and length analysis cover the existing 392-question development partition; policy comparisons use its first 50 seeded questions, 46 of which are non-abstention with evidence. These cases were previously explored, so results are exploratory. The original 98 held-out question contents, histories and evidence labels were not analyzed. The full JSON must be decoded to select development question IDs; held-out contents were not used. Dataset SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.

Reproduce using `.venv/bin/python scripts/e0_schema.py`, `HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/e0_diagnostics.py`, `.venv/bin/python scripts/e0_summarize.py`, `.venv/bin/python scripts/e0_components.py`, and `.venv/bin/python scripts/e0_chunk_audit.py`. The pinned MiniLM model and prior chunk cache must be available. Configuration, seed, package versions and script hash are saved in `reports/e0_results.json`; actual source-backed cached chunk counts are in `reports/e0_actual_chunks.json`. Detailed development-only per-question scores, retained IDs and loss partitions are saved in ignored `data/results/e0_full.json`; matched-cohort per-question results are also in that file. No gold label is passed to normal retention policies.

A verification caught an occurrence-reconstruction bug: a repeated session ID could be counted as retained after an occurrence was evicted. The first attempted fix was not applied, which the next check exposed. The final replay tracks unique database memory IDs and has a hard capacity assertion. A standardized chronological tie-break also prevents the oracle's label-first candidate order from influencing tied retrieval scores. No policy parameters were changed. Final verification found at most 20 stored occurrences per condition and zero loss-partition sum errors. Provisional runs are superseded.

## Schema and evidence labels

See [E0_schema.md](E0_schema.md) for all nine top-level fields and types, turn fields, source and timestamp details. In the 392 development questions, 193,474 turns have role/content; `has_answer` occurs on 8,757 turns (709 true, 8,048 false) and is absent otherwise. Evidence is labeled at the session level by `answer_session_ids` and at the turn level by optional true flags; they are not interchangeable. In 26 non-abstention questions, at least one labeled evidence session contains no true-flagged turn, although each non-abstention question has at least one true turn somewhere. Another 26 abstention questions have such a mismatch. Session evidence labels and true flags are annotated locations, not completeness, objective importance or guaranteed truth.

Thirty-five development questions have evidence sessions later than their question timestamp, including 33 non-abstention cases; 34 of the 35 are temporal-reasoning and one knowledge-update. Dates are minute-precision strings with no timezone. UTC is used only as a computational convention. The strict cutoff in E0 excludes future-dated sessions but leaves their evidence in the denominator. The [official dataset documentation](https://github.com/xiaowu0162/LongMemEval#-dataset-format) describes the labels, and the [paper](https://arxiv.org/html/2410.10813) describes answering after the supplied histories, so our conservative cutoff is a distinct protocol rather than official benchmark accuracy.

Every labeled development evidence-session occurrence has an `answer_` ID prefix (759 occurrences); background occurrences have `sharegpt_` (4,800), `ultrachat_` (4,682) or other (8,427) prefixes. The paper describes evidence sessions as generated and human-screened, and background from a mixture of simulated and public conversations. This is a genuine source/provenance confound. Using `answer_` as a retention/retrieval feature would directly leak the label; E0 uses IDs only for mapping and evaluation, except for the declared diagnostic oracle and label-defined length-matched cohort. Text-length/source correlations are dataset characteristics and do not by themselves prove runtime label leakage.

## H1: session length

Among 366 non-abstention development questions, evidence session occurrences (n=709) had median 2,317 words and 3,306 tokenizer content tokens; background occurrences (n=16,707) had median 1,663 words and 2,214 tokens. Estimated 254-token windows had medians 14 vs 9. This count is a lower-bound-style window estimate: decode/re-encoding can split windows further. For the 50-question E0 sample, actual existing-cache counts were median 15 chunks for 90 evidence occurrences and 10 for 1,969 background occurrences; five evidence and 90 background occurrences were missing from that cache-based check.

Pooled word-length ROC-AUC was **0.718**: for a randomly drawn evidence/background occurrence pair, length ranks evidence higher about 71.8% of the time, with ties split. The equivalent rank-biserial/Cliff-style effect is approximately **0.436** (`2*AUC-1`). Pooling ignores question and source dependence. Within each question, the average difference between median evidence length and median background length was **+524 words**, with an exploratory evidence-component bootstrap 95% interval **+455 to +593** (366 questions, 363 components). Background overlap violates independent-component assumptions.

For a retrospective label-defined matched cohort, each evidence session was paired to the closest-length background session from the same question without replacement. Mean absolute pair gap was 47.6 words. Keeping half of each matched pool retained **52.0%** of evidence by length, **54.2%** by FIFO and **49.5%** by mean over five fixed random seeds. The paired length-minus-random difference was **+2.5 percentage points**, bootstrap interval **−1.0 to +6.2 points**. The large unmatched advantage was not evident in this matched diagnostic. The cohort itself uses labels and changes candidate composition and budget, so it is not a deployable method or a causal proof.

## H2: chunk aggregation

For the same fixed FIFO-retained memories, mean gold-session Recall@5 across 46 eligible cases was **42.0%** with maximum chunk similarity, **40.9%** with mean chunk similarity and **42.0%** with mean of the top three chunks. Max minus mean was **+1.1 points**, paired component-bootstrap interval **0.0 to +3.3 points**. The interval is exploratory; background sharing and prior development analysis limit its interpretation.

Among retained non-evidence sessions within each question, the median Spearman association between chunk count and score was **0.360** for max, **0.091** for mean and **0.393** for top-three mean (46 questions with nonconstant scores/counts). This supports a chunk-count association, but topic, textual content, source and relevance can confound it. It does not prove that multiple-chunk opportunity caused the score or that any aggregation is generally superior.

## H3: retention versus retrieval loss

Macro averages are fractions of each question's labeled evidence sessions, including future-dated evidence; the components sum to 100% for each question. Policies share a 20-session count budget and max-chunk retrieval, but actual byte consumption differs.

| Condition | Future excluded | Pre-cutoff evidence evicted | Retained but outside top 5 | Retrieved |
|---|---:|---:|---:|---:|
| FIFO | 5.8% | 50.0% | 2.2% | 42.0% |
| Length | 5.8% | 21.8% | 4.0% | 68.4% |
| V1 | 5.8% | 43.6% | 4.0% | 46.6% |
| V2 | 5.8% | 26.1% | 3.3% | 64.9% |
| Oracle retention | 5.8% | 0.0% | 6.2% | 88.0% |

The oracle uses gold labels to retain all pre-cutoff evidence, then fills unused capacity with recent non-evidence; it is a non-deployable upper reference for retention. Its retrieved fraction is **not** an oracle retrieval upper bound: the same query-based ranker can still miss retained evidence. Mean evidence retention for five seeded random conditions was **40.8%**, and mean Recall@5 **39.4%**. Length minus mean-random evidence retention was **+31.6 points**, exploratory paired interval **+19.7 to +43.7 points**. On the FIFO retained set, max-minus-mean aggregation differs by only +1.1 points in this sample. Average retained embedding JSON bytes were about **2.46 MB for length**, **1.70 MB FIFO**, **1.85 MB V1** and **2.33 MB V2**. Equal session-count budgets are not equal byte budgets; this E0 is not a byte-matched comparison.

## Evidence-connected grouping

Development questions form **389 components** when connected only by shared evidence-session IDs: 386 singleton components and three pairs. However, **2,588 session IDs** and **2,923 exact session-text hashes** occur across those components. No session ID was evidence in one development component and background in another in the measured data. This makes evidence grouping feasible for avoiding exact shared evidence IDs but does not remove background, semantic, fact or user overlap. It says nothing about independence from the frozen held-out partition. All reported component bootstrap intervals assume independence that these overlaps may violate.

## Interpretation and stopping point

- H1 is **supported as a dataset association**: evidence sessions tend to be longer. The matched diagnostic weakens the length advantage, but does not establish causation or prove runtime leakage.
- H2 has **suggestive but not causal support** for a length/maximum-score association. The fixed-set ranking comparison does not establish that changing pooling improves retrieval.
- H3 is **supported for this sample and session-recall metric**: eviction and the cutoff account for more labeled-evidence loss than ranking among retained items. This is not an answer-accuracy result.
- E0 supports correcting source-ID occurrence handling, preserving provenance, separating gold labels from policy inputs, and comparing cost-matched representations before architectural decisions. It does not justify implementing new tiers, activation equations, reconsolidation or sleep consolidation now.

Limitations: only one dataset and a previously explored development sample; approximate chunk windows for the full development distribution; labels are incomplete at turn level; random conditions have five seeds; oracle is not deployable; source metadata encodes labels; shared background undermines confidence-interval independence; the chronological cutoff differs from official full-history evaluation; and storage is matched by session count, not by bytes. No held-out performance claim is made.

## Chronology-conditioned decomposition (post-processing only)

This view uses the existing E0 per-question output; no policy was rerun and no dataset file was opened. The original view macro-averages over 46 eligible questions and retains future-dated evidence in each denominator. The available-only view macro-averages over 44 questions with at least one pre-cutoff evidence session; two questions with no available evidence have an undefined denominator and are excluded. The conditioned values cannot be obtained by merely rescaling the aggregate unconditioned percentages.

| Policy | All: cutoff | All: evicted | All: retained not top 5 | All: retrieved | Available: evicted | Available: retained not top 5 | Available: retrieved |
|---|---:|---:|---:|---:|---:|---:|
| fifo | 5.80% | 50.00% | 2.17% | 42.03% | 52.27% | 2.27% | 45.45% |
| length | 5.80% | 21.81% | 3.99% | 68.41% | 22.80% | 4.17% | 73.03% |
| v1 | 5.80% | 43.62% | 3.99% | 46.59% | 45.61% | 4.17% | 50.23% |
| v2 | 5.80% | 26.09% | 3.26% | 64.86% | 27.27% | 3.41% | 69.32% |
| random_17 | 5.80% | 55.87% | 2.17% | 36.16% | 58.41% | 2.27% | 39.32% |
| random_42 | 5.80% | 49.64% | 0.00% | 44.57% | 51.89% | 0.00% | 48.11% |
| random_77 | 5.80% | 50.94% | 1.81% | 41.45% | 53.26% | 1.89% | 44.85% |
| random_101 | 5.80% | 53.33% | 2.17% | 38.70% | 55.76% | 2.27% | 41.97% |
| random_2027 | 5.80% | 57.17% | 1.09% | 35.94% | 59.77% | 1.14% | 39.09% |
| oracle | 5.80% | 0.00% | 6.16% | 88.04% | 0.00% | 6.44% | 93.56% |

These are macro averages of per-question evidence fractions. Each side sums to approximately 100%, subject to rounding. Oracle is an infeasible label-informed retention reference; it remains subject to the same ordinary retrieval. Random conditions are five fixed independent seeds; none is selected as best. The views use the same 20-session count budget, not byte-matched storage.

The matched length diagnostic contains 366 questions and 709 matched evidence/background pairs (1,418 session occurrences). Matching is greedy within each question, longest evidence sessions first, pairing to the closest remaining background session by word count; it keeps half the resulting balanced pool. The average of per-question mean absolute pair gaps is 47.60 words. This gold-defined candidate set is retrospective, not a permitted inference policy.

### Interpretation boundaries

- Length association supports investigating turn-level or byte-matched representation, but E0 does not show that decomposing sessions will improve information fidelity or answer accuracy.
- The chunk-count/score correlation and similar fixed-set recall support investigating aggregation alternatives while holding stored memories fixed; they do not establish a causal maximum-pooling bias or identify a winner.
- E0 does not compare reversible tiering, its access costs, or archive accounting. It does not by itself justify implementing tiering; a future separately approved test would need identical total storage and accessible-content accounting.
- All bootstrap intervals use evidence-component resampling, yet shared backgrounds, shared facts, the sample size and prior development exploration weaken independence assumptions. No held-out performance or statistical significance claim is made.

The per-question conditional calculations are saved in ignored `data/results/e0_conditioned.json`; aggregate and method metadata are saved in `reports/e0_conditioned_summary.json`.
