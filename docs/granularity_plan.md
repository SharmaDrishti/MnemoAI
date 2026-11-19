# Granularity and cognitive layers: limited experiment plan

Written before implementation. Preserve existing engines and experiments; no held-out evaluation, parameter fitting, or frontend.

## Fixed comparison

Use development IDs 50–59 in the existing seeded manifest (10 questions), which were not used in previous direct benchmark comparisons. Earlier dataset-wide exploratory summaries included development labels, and histories overlap, so these are not an independent test. Ingest only sessions dated at or before the question, chronological order. The benchmark's authors use all supplied history; this conservative cutoff is our distinct protocol. Only after ingestion freeze may the evaluator use the question, evidence flags, and answer.

Compare (1) existing v1 at session granularity, (2) existing v2 at session granularity, (3) length-only session retention, (4) FIFO verbatim turns, and (5) extractive-only FIFO units: first and, if different, last complete sentence of each turn, with original characters, without using a question or label. This is a predeclared, simple lossy heuristic, not a validated atomic-fact extractor or a claim to optimality. Empty/unsplittable turns remain a single unit. Unit creation preserves original session ID, turn index, role, session timestamp and source offsets. V1 and V2 keep their Phase 5 default length salience; length baseline uses the same. Keep a high guardrail on unit counts, but evict according to each policy whenever either active UTF-8 text bytes exceed 400,000 or active chunk-embedding JSON bytes exceed 1,500,000. Both limits apply to all conditions during chronological ingestion; database overhead, raw source file, and offline cache are excluded and reported separately. Chunk model/revision are unchanged. Run dense, BM25 and RRF over the same retained units under a fixed 8,000-byte output budget, with top five units; no policy gets a different retrieval method. Units longer than the context budget are skipped, potentially disadvantaging sessions; report skips and never call this answer accuracy.

For each question record total gold evidence turns, whether any retained unit overlaps each gold turn (a turn-overlap proxy, not proof of retaining the answer), evidence-turn retrieval coverage, literal answer substring coverage in retained and retrieved text, active text bytes, active embedding bytes, ingestion time and retrieval ranking time. Gold labels must enter only the evaluator after all retention decisions. An overlap proxy can overstate preservation, especially for short extracts. Literal answer presence can miss paraphrases or appear coincidentally; it is not an answer judge. For both budgets, persist per-question results and input/model/config hashes. A 10-question study cannot establish significance. First compare representations independently; do not tune based on these results.

## Layered architecture proposal

- Working: a small bounded view over recent/active information, with fast changing accessibility; not necessarily a second physical copy.
- Episodic: durable source-linked experiences with timestamps, roles, and provenance, managed by existing SQLite and v2 short/long state; retention remains separate from query-time accessibility.
- Semantic: proposed, validated generalizations or verbatim representatives linked to source episodes; unverified summaries stay proposals. A repeated statement is not automatically true.

These are cognitive-inspired engineering choices, not anatomical models. Existing v2 can represent episodic strengths and associative links, but it does not implement all three layers; this phase designs the layers rather than claiming a complete implementation. Working views and semantic proposals must share a total measured storage budget, account for all indexes and archives, and preserve history and uncertainty. Evidence labels and future questions must not choose layers.

## Sleep dry run and promotion gate

Run an optional non-mutating proposal over a user-provided memory set. Group exact duplicates and sufficiently close embeddings using a fixed similarity threshold; select an original representative verbatim and retain every source ID, offset and timestamp. Report raw-text/embedding byte estimates and literal span coverage, while clearly separating a similarity-based proposal from a verified duplicate. Do not destroy originals, update v1/v2 stores or let archived sources participate in proposal retrieval. A separate retrieval function sees proposed records only. Validate on controlled examples with near-duplicates containing different numbers, negation and dates; if fidelity is inadequate or unvalidated, do not implement actual deletion/compression. Report actual controlled and development fidelity; no information-loss claim may rely only on matching session IDs.

## Retrieval category analysis

On these same development cases, aggregate paired dense/BM25/RRF outcomes by question type, including temporal-reasoning, knowledge-update and single-session-user; report counts and uncertainty in interpretation, not a winner from a few cases. Do not access held-out labels. Exact lexical matches, query vocabulary and long-unit skipping are plausible explanations to investigate, not assumed causes.
