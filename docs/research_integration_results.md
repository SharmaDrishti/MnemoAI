# Research-informed development comparisons

The experiment plan was recorded first in `research_integration_plan.md`. All results here use the existing development split, not the original held-out set. Calibration used the first 25 development question IDs and their labeled evidence only as **offline supervised targets**. We drew 2,000 nonnegative weight vectors using seed 2027 and maximized top-20 session evidence retention on those calibration histories. The next 10 histories provide a separate selection/check score; no parameter choice was made from them. The last 15 histories are the development comparison. Because this dataset has overlapping sessions and all 50 cases were previously explored, the groups are not independent, and this is not an unbiased final test. No future question, answer or evidence flag was an input to a retention decision.

The learned feature weights were: preference 0.144, personal fact 0.057, commitment 0.029, goal 0.140, event 0.217, temporal cue 0.226, and session length 0.187 (rounded). The best candidate's calibration retention was 65.7%; the untouched-in-fitting 10-case check was 61.1%. These values are evidence-retention proxies, not calibrated probabilities of human importance or answer quality. The tiny sample and highly correlated features can make coefficients unstable.

## Session-retention comparison

All conditions use the same pinned model, chunk embeddings, chronological cutoff, query and top-five retrieval. V1 and V2 use their existing length-based importance and dynamics. Scores below average 14 eligible questions from the 15-case development comparison. Literal coverage means that the case-folded string version of the reference answer occurs verbatim in the retrieved text. It is not a semantic correctness judge: paraphrases, numeric formatting, multi-hop answers and coincidental matches can all mislead. Whole-session text was checked, not just the embedding's matched chunk.

| Method | Evidence retention, 20 sessions | Evidence recall@5, 20 sessions | Literal answer coverage, 20 sessions | Retention, 1.5 MB embedding cap | Recall@5, 1.5 MB embedding cap |
|---|---:|---:|---:|---:|---:|
| FIFO / uniform | 41.4% | 37.9% | 28.6% | 35.0% | 31.4% |
| Length | 71.4% | 64.3% | 28.6% | 41.4% | 37.9% |
| Learned | 60.0% | 60.0% | 28.6% | 33.6% | 33.6% |
| V1 | 46.4% | 39.3% | 14.3% | 40.0% | 36.4% |
| V2 | 71.4% | 64.3% | 28.6% | 41.4% | 37.9% |

The byte experiment uses both a 20-session maximum and a 1,500,000-byte limit on JSON-encoded chunk embeddings, evicting under each policy until both hold. It does not equalize full text, SQLite structures, instrumentation or model/cache sizes; all approaches use the same quota definition. These are one small dependent development sample, not proof of generalization. Under the 20-session condition, average ingestion was 0.266 seconds per history for learned vs 0.230 for length; cached-query retrieval was 25.6 vs 28.0 ms. Under the byte cap, ingestion was 0.586 vs 0.523 seconds and cached-query retrieval 21.9 vs 22.0 ms. Processes overlapped with other CPU work; training time and peak RAM were not measured.

## Dense, BM25 and hybrid turn retrieval

The separate retrieval-only experiment decomposed each eligible history into original turns, preserving source session ID and turn index. It kept all eligible history for indexing and, only after ingestion, ranked by dense maximum chunk similarity, BM25 term matching, or reciprocal-rank fusion (constant 60). Each returned up to five **whole turns** fitting an 8,000-byte UTF-8 context limit. This matches output context bytes, not total stored index bytes; storage-constrained retention and answer generation were not evaluated. Labels and reference answers were used only by the evaluator after ranking. Evidence turns dated after the question cutoff remain in the denominator.

| Retrieval | Gold-turn recall@5 | Literal answer coverage | Mean ranking time |
|---|---:|---:|---:|
| Dense | 44.0% | 35.7% | 51 ms |
| BM25 | 61.9% | 35.7% | 13 ms |
| Hybrid RRF | 61.9% | 28.6% | 63 ms |

Fourteen questions were eligible. Each history had about 492 turns and 0.49 MB raw turn text on average. The in-memory dense vector matrix averaged 2.34 MB as float64; BM25 need not store it. The timed rerun used cached embeddings; initial encoding and peak memory were not separately measured. BM25 tokenization is deliberately simple English alphanumeric matching. Hybrid is not automatically better; here its literal-coverage result is lower. Small sample, source overlap, varying information length and literal matching prevent general claims. Full per-case records remain in ignored `data/results/` and aggregates in `reports/research_integration_results.json`.

## Next boundary

The learned model is an experimental query-blind salience policy, not a replacement of the preserved v1/v2 implementations, and it did not beat length in this comparison. Turn retrieval is a separate in-memory experiment, not an integrated persistent turn-memory engine. The accessibility/retention separation and safe sleep-cycle are documented designs, not implemented or tested. No generated summary or information-loss claim was fabricated. Continue with frozen methods and an independently sourced dataset before using the held-out set for a final claim.
