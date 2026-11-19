# Stage A correction

The fixed protocol and the float32 storage amendment are in `stage_a_correction_plan.md`. This is a separate experiment: v1, v2, the original Stage A implementation and its results remain unchanged. No Stage B/C or cognitive mechanisms were implemented. No held-out question was evaluated.

## What changed

Retention still chooses whole session, turn, turn-pair or sentence-like passage units. The corrected reader reconstructs each retained unit from the budgeted SQLite store and divides it into consecutive UTF-8-safe windows of up to 1,500 bytes. It ranks windows by reciprocal-rank fusion of the parent unit's maximum chunk cosine score and a BM25 score computed on the window, then packs up to five windows within 8,000 bytes. The same procedure is used for all representations. This removes the old requirement that a whole long session fit, but it changes ranking as well as packing; outcome differences from the original Stage A cannot be attributed to packing alone. Parent scores are shared among windows, windows can split sentences, and retrieving multiple windows of the same unit can crowd out others. No separate window embeddings are introduced. Ranking receives only retained database rows and the query, never source data, scratch vectors, gold labels or answers.

The store keeps source spans as verbatim blobs with shared exact-identical context, shared session metadata and exact-identical embedding reuse. Every text blob used to reconstruct a retained payload is inside the SQLite image, whose bytes include indexes, metadata and free pages. Embeddings use the same model's original float32 values in binary rather than JSON; no new encoder is used. Exact deduplication does not merge semantically similar material. Unreferenced blobs and vectors are removed on eviction. The new test suite covers reconstruction, no-access-after-eviction, UTF-8, a parent exceeding 8,000 bytes, and float32 round trips.

The original strict metric asks whether every source character of a marked turn is covered. The new normalized version permits missing whitespace only, and partial coverage gives the fraction of non-whitespace source characters covered. These measures do not ignore changed names, numbers, punctuation, negation or dates; in this verbatim representation, absent characters are counted as missing. They are source-character proxies, not answer accuracy or factual completeness. Turn-level `has_answer` flags are incomplete and sometimes disagree with session labels; a retained session fragment is not treated as proof that its answer-bearing turn survived. Literal reference-answer substring coverage is another imperfect proxy, not generated-answer accuracy.

## Storage decomposition

For the first original development history, original Stage A's unconstrained passage database was 74,121,216 bytes: embedding JSON 55,394,959 bytes, target and payload text 4,274,229 bytes, metadata JSON 6,732,232 bytes, indexes 630,784 physical bytes; the remainder includes SQLite records, pages and allocation. These quantities mix logical payload sizes with physical page counts and are not a precise additive allocation.

The same history's corrected passage database was 29,253,632 bytes: compact embeddings 10,105,476 bytes, unique target-only text 1,777 bytes, context-only text 118,647 bytes, and text referenced by both 468,958 bytes. SQLite's analyzer reports 8,032,256 physical index bytes and 21,221,376 physical table bytes. A separate structural reconstruction estimates 7,626,141 logical metadata bytes (including source links and per-span references); it uses actual source spans and fixed-size placeholder embeddings, and assumes eight bytes per integer, so this is not a physical-page measurement. Table pages also contain the embedding/text/metadata data and SQLite record/overflow/page overhead; index pages cannot be added again to table payloads as though every logical byte had its own page. Shared text is counted once. Passage references remain expensive because there are 6,566 units and many span/index entries. The 60.5% reduction is for this single history, not the original five-history mean.

The original passage unit occurrences contained 2,529,960 bytes of context spans, but only 587,605 bytes of distinct exact context spans. Some distinct context is also target text, so the corrected store's context-only and shared-text categories must be counted only once. Original target and payload columns took 554,832 and 3,719,397 bytes, respectively. Context may overlap without being byte-for-byte identical, so exact deduplication cannot remove all repetition.

## Original five-history repeat

The original five development questions yield four eligible questions for evidence and literal-answer metrics; one is abstention. Each number below is the macro-average across eligible questions. Session evidence recall measures surviving or returned labeled session IDs; source coverage measures independently evaluate only the marked turns. Unavailable future-dated evidence stays in the denominator. Full-store is an unconstrained reference, not an equal-budget condition. SQLite sizes and times average over all five questions. This is a very small exploratory sample; single-question changes can move percentages substantially.

| Unit | Policy | Budget | Session retained | Session retrieved | Marked-turn normalized retained | Marked-turn partial retrieved | Literal answer retrieved | SQLite MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pair | fifo | 1 MB | 50.0% | 43.8% | 50.0% | 43.8% | 50.0% | 0.99 |
| passage | fifo | 1 MB | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.99 |
| session | fifo | 1 MB | 56.2% | 50.0% | 56.2% | 43.8% | 50.0% | 0.98 |
| turn | fifo | 1 MB | 37.5% | 31.2% | 37.5% | 25.0% | 50.0% | 1.00 |
| pair | length | 1 MB | 68.8% | 50.0% | 25.0% | 18.8% | 25.0% | 0.99 |
| passage | length | 1 MB | 18.8% | 0.0% | 0.0% | 0.0% | 25.0% | 1.00 |
| session | length | 1 MB | 56.2% | 50.0% | 56.2% | 43.8% | 50.0% | 0.98 |
| turn | length | 1 MB | 68.8% | 68.8% | 0.0% | 11.3% | 25.0% | 1.00 |
| pair | fifo | 2 MB | 75.0% | 50.0% | 62.5% | 43.8% | 50.0% | 1.99 |
| passage | fifo | 2 MB | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.99 |
| session | fifo | 2 MB | 100.0% | 87.5% | 100.0% | 81.2% | 75.0% | 1.76 |
| turn | fifo | 2 MB | 56.2% | 43.8% | 56.2% | 37.5% | 50.0% | 1.99 |
| pair | length | 2 MB | 100.0% | 87.5% | 75.0% | 56.2% | 50.0% | 1.99 |
| passage | length | 2 MB | 62.5% | 12.5% | 0.0% | 0.0% | 0.0% | 1.98 |
| session | length | 2 MB | 100.0% | 87.5% | 100.0% | 81.2% | 75.0% | 1.76 |
| turn | length | 2 MB | 100.0% | 87.5% | 37.5% | 57.2% | 75.0% | 2.00 |
| pair | fifo | full | 100.0% | 87.5% | 100.0% | 81.2% | 75.0% | 2.50 |
| passage | fifo | full | 100.0% | 68.8% | 100.0% | 39.8% | 50.0% | 29.75 |
| session | fifo | full | 100.0% | 87.5% | 100.0% | 81.2% | 75.0% | 1.76 |
| turn | fifo | full | 100.0% | 81.2% | 100.0% | 75.0% | 75.0% | 3.45 |

Detailed strict and normalized retrieved coverage, partial retained coverage, MRR, nDCG, embedding bytes, output sizes and timings are preserved for every condition in `reports/stage_a_correction_summary.json`; per-question source windows, IDs and costs are in the local ignored result JSON and JSONL files.

The original Stage A 2 MB FIFO session condition retrieved 0% of labeled evidence sessions; the corrected five-history condition retrieved 87.5%. This is a combined-system comparison: compact binary embeddings change what fits, retrieval combines dense and keyword scores, and oversized units now return windows. It is not an estimate of the packing change alone. At full store, passage strict marked-turn retention was 37.5% while whitespace-insensitive retention was 100% and partial coverage was 100% in this small sample; the old strict measure was affected by excluded boundary whitespace. These figures concern marked source text, not answer correctness.

The five-history uncached embedding preparation averaged 123.1 seconds per history and peak process RSS was 1,933,557,760 bytes. Scratch payload/vector JSON equivalent reached 79,123,903 bytes for one history; model weights, dataset, temporary structures and process RAM are outside the retained SQLite budget. This is not a fully bounded end-to-end system. Two exploratory runs and brief tests overlapped on the same CPU during this repeat, so its wall-clock measurements are contended and are not representative production benchmarks. Ingestion uses in-memory SQLite and repeated `VACUUM`, not disk-write latency. Query-time BM25 scans window text in memory; tokenization is simple ASCII-oriented matching and can miss non-ASCII word distinctions.

The normalized schema uses shared digest references, but its 64-character hashes are repeated in several indexes and span rows. Integer foreign keys or compact binary digests could reduce metadata and index overhead further; their savings have not been measured here, so no numerical estimate is claimed. Exact repeated embeddings already share one vector; different contexts generally yield different payload embeddings, limiting reuse.
Whitespace-insensitive coverage is still a proxy: deleting whitespace between otherwise preserved words or digits can change how a human reads them. It verifies source-character coverage, not semantic equivalence, and it does not validate whether an answer is supported by the assembled output.

## Additional development histories: stopped at review request

Thirteen of the 20 predeclared additional histories completed every condition (260 conditions); twelve have evidence labels used for the reported macro-averages and one is an abstention example. The next history began encoding before the interrupt and has no completed conditions in this summary. The original five and these thirteen are reported separately. Their histories may share background sessions and were included in earlier development-wide analysis; they do not constitute a held-out or independent test. No held-out question was evaluated.

| Unit | Policy | Budget | Session retained | Session retrieved | Marked-turn normalized retained | Marked-turn partial retrieved | Literal answer retrieved | SQLite MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pair | fifo | 1 MB | 66.7% | 66.7% | 68.1% | 54.5% | 41.7% | 0.99 |
| passage | fifo | 1 MB | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.99 |
| session | fifo | 1 MB | 70.8% | 70.8% | 72.2% | 67.0% | 33.3% | 0.98 |
| turn | fifo | 1 MB | 58.3% | 58.3% | 51.4% | 39.0% | 33.3% | 0.99 |
| pair | length | 1 MB | 91.7% | 87.5% | 51.4% | 43.7% | 25.0% | 1.00 |
| passage | length | 1 MB | 62.5% | 62.5% | 12.5% | 26.4% | 33.3% | 1.00 |
| session | length | 1 MB | 54.2% | 54.2% | 54.2% | 52.7% | 33.3% | 0.99 |
| turn | length | 1 MB | 91.7% | 79.2% | 15.3% | 29.0% | 25.0% | 1.00 |
| pair | fifo | 2 MB | 83.3% | 83.3% | 84.7% | 65.7% | 41.7% | 1.99 |
| passage | fifo | 2 MB | 0.0% | 0.0% | 0.0% | 0.0% | 16.7% | 1.99 |
| session | fifo | 2 MB | 100.0% | 100.0% | 100.0% | 93.3% | 50.0% | 1.75 |
| turn | fifo | 2 MB | 70.8% | 70.8% | 72.2% | 55.6% | 33.3% | 1.98 |
| pair | length | 2 MB | 100.0% | 87.5% | 83.3% | 68.4% | 41.7% | 2.00 |
| passage | length | 2 MB | 100.0% | 83.3% | 29.2% | 55.8% | 41.7% | 1.99 |
| session | length | 2 MB | 100.0% | 100.0% | 100.0% | 93.3% | 50.0% | 1.75 |
| turn | length | 2 MB | 100.0% | 91.7% | 23.6% | 41.6% | 50.0% | 2.00 |
| pair | fifo | full | 100.0% | 100.0% | 100.0% | 76.9% | 50.0% | 2.47 |
| passage | fifo | full | 100.0% | 91.7% | 100.0% | 54.3% | 33.3% | 30.63 |
| session | fifo | full | 100.0% | 100.0% | 100.0% | 93.3% | 50.0% | 1.75 |
| turn | fifo | full | 100.0% | 95.8% | 100.0% | 73.6% | 41.7% | 3.39 |


At 2 MB FIFO, session/turn/pair/passage session MRR@5 was 0.958/0.833/0.917/0.000 and session nDCG@5 was 0.969/0.737/0.852/0.000. These are labeled-session ranking proxies, not answer correctness. At the same budget, mean ingestion times were 0.008/0.468/0.119/17.465 seconds and mean ranking-and-packing times were 14.4/12.6/13.9/10.6 ms. Those are actual single-run in-memory measurements, not production disk timings. Crucially, every session-level full store fit within 2 MB for all 13 extension histories: no session was evicted, while all turn, pair and passage FIFO conditions evicted units. This makes the 2 MB session comparison less informative about selective forgetting. At 1 MB, the FIFO evidence-session retention/retrieval for session/turn/pair/passage was 70.8/58.3/66.7/0% and 70.8/58.3/66.7/0%, respectively. Length-priority passage retrieval at 2 MB was 83.3% at the session level but normalized whole-marked-turn retention was 29.2%, illustrating why session hits do not establish evidence preservation.

For the 13 extension histories, mean unconstrained physical SQLite size was 1.75 MB for sessions, 3.39 MB for turns, 2.47 MB for pairs and 30.63 MB for passages. These stores use exactly the same model but differ in number of vectors, source links, text and index pages. The full-store references are unconstrained and should not be interpreted as matched to 1 MB or 2 MB. Full details including all ranking metrics, strict and partial coverage, storage components and latencies are in `reports/stage_a_correction_summary.json`; local per-condition records and source-linked output windows are in `data/results/stage_a_correction_binary_extension.jsonl`.

The reported ranking-and-packing timing starts after `CompactStore.rows()` reconstructs stored content, and excludes query embedding, so it is **not end-to-end retrieval latency**. The proposed timing replay was skipped at the user's request. The interrupted extension did not persist per-history encoding preparation times or its peak RSS; they cannot be reconstructed from the per-condition checkpoints. The preprocessing cache occupied 235,352,064 bytes at interruption, separate from all retained-store budgets; it contains hashes and vectors and is not consulted by retrieval. The next history began encoding before the interrupt, but no comparison condition from it is included. The original five's preprocessing/RSS figures are reported above and should not be substituted for the extension's missing measurements.

## Recommendation and review stop

Use session-level retention with the new source-linked window reader as the **practical provisional representation**, keeping turn pairs as a comparison condition. In this small sample it preserves context with lower storage and ingestion cost than passages and performs well under the tighter 1 MB budget. The 2 MB session results are effectively full-store results, so they do not demonstrate a better forgetting policy. Mechanical passages remain promising for targeted selection but their substantial provenance, indexing and embedding costs, partial-turn coverage and sensitivity to retention policy argue against making them the default now. None of these results proves what will generalize to longer histories or other datasets.

Stop for review before Stage B; neither reversible forgetting nor reactivation is implemented. The held-out partition remains frozen. Verification: all 59 automated tests passed with the real cached model. The 100 original-repeat and 260 extension conditions passed the stored-file and output-context limit assertions; summary generation excludes any question lacking all 20 expected conditions. Extension configuration and completed question IDs are preserved in `data/results/stage_a_correction_binary_extension_manifest.json`; the original full results, preliminary JSON-vector feasibility results and earlier research artifacts remain available. Re-running a benchmark script overwrites its own correction checkpoint, so copy results first if rerunning later.
