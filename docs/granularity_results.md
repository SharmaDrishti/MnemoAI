# Granularity and sleep-cycle development results

The experiment followed `granularity_plan.md`. It used ten seeded development questions not previously used in direct comparisons; all ten had evidence-turn labels. Earlier development-wide EDA and overlapping sessions prevent an independence claim. No held-out questions were evaluated. Every condition stayed within 400,000 active UTF-8 text bytes and 1,500,000 JSON embedding bytes. These quotas exclude provenance metadata, SQLite overhead, raw data, model and embedding cache.

## Main observations

| Retention / unit | Evidence-turn retention overlap | Evidence-turn retrieval overlap (BM25) | Literal answer in retained text | Literal answer in retrieved text |
|---|---:|---:|---:|---:|
| V1 / session | 15.0% | 0% | 20% | 0% |
| V2 / session | 33.3% | 0% | 20% | 0% |
| Length-only / session | 28.3% | 0% | 20% | 0% |
| FIFO / turn | 10.0% | 10.0% | 20% | 10% |
| FIFO / extractive spans | 10.0% | 5.0% | 10% | 0% |

Evidence-turn overlap means a retained or retrieved unit comes from a gold-marked turn. An extractive span may omit the important portion of that turn, so this overlap is not an information-preservation guarantee. Literal answer presence is a strict substring proxy, not answer accuracy. FIFO selection also confounds granularity with retention policy; the present experiment does not isolate a pure causal granularity effect.

A major retrieval confound is the fixed 8,000-byte output limit and the rule that a whole unit must fit. Session units were often too long: BM25 skipped an average of 13.8, 12.0 and 11.4 candidates per question for v1, v2 and length-session conditions, respectively. Some short session units were returned, but none covered a gold turn in this sample. Thus zero session retrieval overlap does not show that stored session evidence could not be recovered by a chunk- or turn-level reader. A fair next experiment would retrieve source-linked subunits from retained sessions and charge every index and accessible representation to the same total budget.

For BM25, average active counts/text/embedding bytes were: v1 session 15.1/174 KB/1.42 MB; v2 session 12.1/175 KB/1.44 MB; length session 11.4/174 KB/1.44 MB; FIFO turn 115.3/115 KB/1.49 MB; FIFO extract 177/15 KB/1.49 MB. Smaller units use many embedding vectors; storing less text does not necessarily use less embedding space. Mean ingestion times were 0.74/0.57/0.39/0.35/0.51 seconds per question respectively, excluding model loading and shared initial encoding. Mean BM25 ranking times were 3.70/3.57/3.56/3.26/1.08 ms, excluding reading cached embeddings and context packing. Mean SQLite files were approximately 2.18/2.10/2.08/1.74/1.58 MB; v1/v2 files include event logs. One-time encoding of 13,165 uncached texts into 19,900 chunks took 142.6 seconds on this Mac. Timings are single-run descriptive measurements, not controlled system benchmarks.

## Retrieval and category findings

For FIFO turns, dense, BM25 and RRF each scored 10.0% aggregate evidence-turn retrieval overlap and 10% literal coverage in this sample. Category counts: knowledge-update 2, multi-session 2, single-session-assistant 3, single-session-user 2, and temporal-reasoning 1. For all three retrieval methods, knowledge-update overlap was 25% with 50% literal coverage, temporal-reasoning overlap 50% with 0% literal coverage, and the other categories 0%. There were no single-session-preference cases. These tiny category sizes cannot identify a reliable winner.

Post-retrieval query-term coverage in selected FIFO-turn results averaged 55.7% dense, 72.2% BM25 and 62.8% hybrid. This includes common words and is not a causal explanation. It is consistent with BM25 prioritizing lexical overlap, but does not establish why an earlier small study favored it or why literal coverage was unchanged. The full condition/category aggregates are in `reports/granularity_summary.json`.

## Reversible sleep dry run

A fixed 0.95 centroid-cosine grouping was applied to the first selected question's retained FIFO turns. It proposed 119 representatives for 122 sources. 121 of 122 source texts were exactly identical to their group representative. Original source text occupied 117,158 bytes; representatives occupied 116,020 bytes, an **estimated 1,138-byte text saving** before accounting for provenance, archive, vectors, indexes or database overhead. Neither originals nor proposals contained that question's literal reference answer, so this case gives no evidence of answer preservation.

Controlled tests group highly similar examples that differ in negation, numbers and dates; exact-source identity detects that not all content is preserved. The gate therefore failed: no original was deleted and no actual compressed store was created. `propose()` retains source identifiers and offsets; `retrieve_proposals()` takes only proposal text and representative embeddings, with no archive parameter. Source-linked local proposals are saved in ignored `data/results/sleep_proposals.json`, and per-question provenance/results are in ignored `data/results/granularity_experiment.json`. A high cosine score alone must never be treated as factual equivalence.

## Layered architecture status

Working, episodic and semantic layers are a research-informed design only; see the plan. Existing v2 implements strengths and links but is not a complete layered store. No transformation or hidden archive retrieval was implemented. Further implementation needs explicit shared storage accounting and a representation-fidelity test, especially for dates, numbers, negation and historical facts.
