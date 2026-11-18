# Phase 2: design and future adaptive options

## What the baselines do

Each SQLite database represents one experiment and holds active records. Records contain an ID, text, embedding, UTC creation and last retrieval timestamps, retrieval count, salience, retention and status. Salience defaults to 1 and is recorded only; the baselines do not use it. Status is `active`; eviction deletes the record rather than keeping a hidden copy. This makes deleted content unavailable for retrieval, although SQLite file size does not necessarily shrink immediately: measure live data and actual disk usage separately, and account for SQLite free pages in future experiments.

The database stores a caller-supplied embedding-space identifier and dimensionality, so reopening with a different identifier or dimension fails. Callers must give a truthful identifier, including model version; changing a model under the same identifier cannot be detected automatically. Use a separate database for each policy and experiment, and reopen with the same policy settings and clock. Policy settings are not persisted. The simulation clock advances by explicit time intervals and forbids moving backwards; use UTC-aware timestamps. The latest operation time is persisted to catch a clock that is reset on reopening.

- **Unlimited:** retain every item. Retention is 1; capacity does not apply.
- **FIFO:** at capacity, remove the oldest creation timestamp; IDs break ties. Retention is 1.
- **Uniform decay:** each item starts at 1 and its retention at time `t` is `exp(-λ × age_days)`, where λ is a positive rate per day. After `ln(2)/λ` days the score is half its initial value. On overflow, delete the lowest score, breaking ties by creation time and ID. Scores refresh on store operations; elapsed time alone does not trigger eviction. With equal initial values and one rate, score ordering is identical to age ordering, so FIFO and this decay policy evict the same records at equal capacity. This is an intentional baseline property, not evidence of superiority.

Retrieval is the same cosine ranking for every policy, over surviving records only. Returned top-k records have their retrieval count and last retrieval time updated; a returned item is not necessarily useful or correct. Scores are not used to rank search results. Capacity is the number of records, not bytes or tokens. New records are admitted then capacity is enforced. No gold labels, future questions, or benchmark answers influence storage or scoring.

## Possible future adaptive scoring (not implemented)

These are hypotheses for discussion and testing, not established biological models or claims of novelty:

- **Weighted sum:** combine normalized features such as initial salience, recency, and `log(1 + retrieval_count)` using chosen weights. Easy to inspect, but weights and feature scales can bias results; frequent retrieval can reinforce mistakes.
- **Adaptive exponential decay:** `retention = initial_strength × exp(-λ_i × elapsed_days)`, with a per-memory rate λ_i based only on information available at that time. Intuitive half-lives and bounded scores make this interpretable; parameter choices and how rates change over time need careful specification. Recompute piecewise when a rate changes, rather than applying the new rate retroactively to the entire age.
- **Associative reinforcement:** increase a memory's strength when a genuinely related memory is used or added, perhaps scaled by similarity and capped. This may preserve useful context, but embedding similarity is not proof of a meaningful relationship and propagation can amplify errors. A graph and a clear event rule would be needed.
- **Contradiction-aware updating:** identify candidate related memories, assess whether a newer statement supersedes an old one, and preserve time/provenance where relevant. Similarity alone cannot establish contradiction, and newer statements are not always true. A lightweight classifier or explicit user confirmation are possible approaches; errors must be measured separately.

A possible combination is to score current strength from time decay, apply bounded reinforcement at observable events, and mark superseded information only when a justified update occurs. This requires a precise protocol, baseline comparisons and ablation tests to identify each component's contribution. Decide scores from past and present observable inputs only, never future evaluation questions, answers, or evidence labels.
