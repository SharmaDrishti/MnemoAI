# Cognitive memory architecture: proposal for review

No implementation or parameter tuning is authorized by this document. E0 findings are in `E0_report.md`. This is an independently engineered system inspired by cognitive concepts, not a model of neurons or a novelty claim. The [Bjork and Bjork theory discussion](https://bjorklab.psych.ucla.edu/wp-content/uploads/sites/13/2016/07/RBjork_EBjork_2006.pdf) distinguishes learned storage strength from momentary accessibility; its assumptions of unlost storage and cue competition do not automatically imply a finite-budget archive. [LongMemEval](https://arxiv.org/abs/2410.10813) studies turn/session decomposition and retrieval. Microsoft's [human-inspired architecture preprint](https://arxiv.org/abs/2605.08538) studies several related mechanisms but states that maturation and reconsolidation were not isolated in its benchmark.

## Notation and common rules

A passage `i` has storage strength `S_i ∈ [0,1]`, accessibility `A_i ∈ [0,1]`, timestamp `t_i`, source spans and optional links. Numeric parameters below are hypothetical, bounded design parameters to specify before experiments; no fixed values or performance claims are made. Ordinary caching may already use multiple stores, LRU and frequency; none of the proposed ingredients is automatically biologically unique. A useful recall event must be an explicit user action or other predeclared observable signal; the final benchmark question and its labels cannot influence preceding memory decisions. Total budget includes active and dormant content, vector indexes, metadata and compression structures. When capacity requires true deletion, disclose that it is permanent and distinct from loss of accessibility.

### 1. Source-linked passages

- **Mechanism/problem:** Segment incoming conversations into short verbatim passages with source conversation/session, speaker, timestamp and character offsets. This reduces the risk of evicting an entire conversation for one fact; passages are not asserted atomic facts. Linkage records provide context, not proof of relation.
- **Inspiration/math:** Episodic context and LongMemEval decomposition inspire it. For offsets `[a,b)`, `p_i = text[a:b]`; associate an immutable source reference and relation edges. Segmentation is an engineering choice.
- **Cost/cache distinction:** CPU embedding cost scales with passage count; vectors and indexes may exceed savings from shorter text. Caches can also store fragments; the cognitive hypothesis concerns preserving context and later recall, not merely smaller cache objects.
- **Test:** Same retention rule and total text+embedding+metadata budget for sessions vs passages; measure retrieved evidence, literal content, retrieval latency and losses from segmentation, including temporal/negation cases.

### 2. Probationary admission

- **Mechanism/problem:** New passages enter a bounded probation area; an arriving passage competes with established candidates rather than always starting at the maximum eviction score. Admission must be decided from current/past observable signals and can also reject a genuinely new important event.
- **Inspiration/math:** This is an engineering analogue of gradual stabilization, not a claim about a specific neuronal process. For proposed score `U_i`, admit candidate `n` over weakest active `j` only if `U_n > U_j + δ`, with a separately bounded provisional budget and fixed tie rules; an admission outcome must not see future questions or gold evidence.
- **Cost/cache distinction:** Candidate comparison costs up to a scan/index query, and probation uses real bytes. Cache admission already implements analogous probation, so compare directly to FIFO/LRU-style admission rather than claiming novelty.
- **Test:** Hold segmentation, retrieval and total storage fixed. Compare always-admit/FIFO, conventional frequency-based admission, and the proposed rule; use fixed event streams including one-off urgent facts and repeated unhelpful facts.

### 3. Storage strength and accessibility

- **Mechanism/problem:** Store strength represents resistance to physical loss; accessibility represents momentary ease of being surfaced. A memory may remain stored while hard to retrieve.
- **Inspiration/math:** Bjork's theoretical distinction motivates two quantities. Example candidate formula: `A_i(t+Δ)=A_i(t)e^(−λ_iΔ)`; `S_i` changes only on permitted observations in the first ablation. Query ranking might be `R_i(q)=similarity(q,i)+w_A A_i` while quota choice is governed separately by `S_i`. Bounds and normalization need calibration, and this is not a literal realization of the full theory.
- **Cost/cache distinction:** Two scalars plus timestamps per item, with recomputation per candidate or lazy updates. A cache also uses access scores; independent roles for accessibility and retained content are the testable distinction, not proof of biological realism.
- **Test:** Ablate `w_A` in ranking while retaining identical items; separately compare retention rules while ranking stays fixed. Measure evidence present, retrieved and actual answer-content coverage.

### 4. Reduced accessibility before deletion

- **Mechanism/problem:** An unused memory's accessibility can fall while its text persists; a separate physical-budget event may later require eviction. This directly separates forgetting as retrieval difficulty from information destruction.
- **Inspiration/math:** Cue-dependent accessibility and disuse motivate `A_i←A_i e^(−λ_iΔ)`, whereas `S_i` and content are unchanged by that step. `λ_i ≥ 0`; avoid presuming this exponential law is neurologically correct.
- **Cost/cache distinction:** Lower accessibility itself saves little disk; maintaining searchable dormant data costs index bytes, storage and possible delay. Conventional cold storage behaves similarly, so any benefit must be demonstrated against it.
- **Test:** With identical total bytes and a fixed query-access budget, compare permanent deletion, reversible accessibility reduction and full-store retrieval. Include the cost of every dormant record/index and potential missed recoveries.

### 5. Context-dependent dormant recovery

- **Mechanism/problem:** If active candidates are weak, search dormant records using the actual present query and context; recovery can surface an old relevant passage. This occurs after a question is asked, never as an input to prior retention.
- **Inspiration/math:** Cue-dependent recall motivates `recover(q,i)` when the active match score is below predeclared threshold `τ` and dormant relevance exceeds `ρ`; threshold selection uses separate development/calibration data. Context cannot be the benchmark answer or gold labels.
- **Cost/cache distinction:** Extra index scan and potential model calls cost latency and power; dormant embedding storage counts. Cache misses also trigger cold reads, so compare against that exact pattern.
- **Test:** Matched total storage, retrieval token/byte, and query-compute budgets; compare active-only, active-plus-fallback and full-store search with recovery precision, evidence recall and latency. Test adversarial misleading context.

### 6. Direct and associative reinforcement

- **Mechanism/problem:** A verified observable useful recall can strengthen the recalled passage and a capped set of related items, not every returned result. This may protect useful associations but can amplify errors.
- **Inspiration/math:** Retrieval practice and associative links inspire bounded updates: `S_i←S_i+α(1−S_i)` and `S_j←S_j+β w_ij(1−S_j)` for selected neighbors, where `α,β,w_ij∈[0,1]`; `A_i` can be boosted separately. Similarity alone cannot establish truth or usefulness.
- **Cost/cache distinction:** Link maintenance and neighbor traversal are extra O(neighbor-count) work and graph bytes; frequency caches also reinforce hits. Feedback-confirmed, context-linked effects are the proposed hypothesis, to be compared directly with ordinary hit counts.
- **Test:** Predeclared earlier observed feedback events, not final LongMemEval questions; factorial direct on/off and association on/off, with repeated irrelevant and false-positive feedback. LongMemEval's single terminal question cannot itself establish earlier reinforcement benefit.

### 7. Temporal validity

- **Mechanism/problem:** Keep source time, validity interval and current/historical/uncertain states; a confirmed change can supersede an old value without erasing it. Similarity alone cannot establish contradiction.
- **Inspiration/math:** Episodic temporal context motivates the design. For confirmed interval `[start_i,end_i)`, a time-specific query includes a fact only if `start_i ≤ t < end_i`; uncertainty/provenance are explicit.
- **Cost/cache distinction:** Extra temporal metadata and candidate checks; historical versioning exists in ordinary databases. The hypothesis is that time-aware recall supports adaptive answers, not that versioning itself is novel.
- **Test:** Controlled updates and historical queries, including negation, uncertainty and out-of-order statements; measure current/historical correctness, false supersession and bytes. Existing structured temporal store stays separate until evaluated.

### 8. Optional progressive consolidation

- **Mechanism/problem:** Propose a smaller source-linked representation for redundant experience while retaining originals for audit until fidelity is demonstrated; preserve timestamps and contradictions. Compression may lose critical details.
- **Inspiration/math:** Consolidation is a cognitive inspiration, not simulated sleep. A candidate transformation `C(G)` has byte cost `B(C)` and fidelity `F(C,G)`; apply only under a predeclared budget pressure and validated fidelity criterion. A semantic-similarity threshold alone cannot establish `F`.
- **Cost/cache distinction:** Compression, validation, provenance, archives and indexing cost CPU/bytes; caching systems also compact data. The test is whether it preserves useful details better than a matched byte-budget baseline, not whether a compact form exists.
- **Test:** Dry-run first, exact number/date/negation preservation and retrieval tests under equal total byte budgets. If originals remain, their cost counts; if they are removed, it is irreversible and requires separately reviewed evidence. Earlier dry-run failed its strict fidelity gate.

## First experiment series: isolate components

1. **Representation:** Sessions vs source-linked passages under identical retention/admission/retrieval strategies and comparable total bytes, counting passage embeddings. Use turn-level evidence only with its known missing-label limitations and measure literal/source-span fidelity.
2. **Forgetting:** Permanent eviction vs reversible accessibility reduction under equal total bytes, including dormant text, indexes and metadata. Add a no-forgetting full-store condition when its complete store fits the stated budget; if it does not fit, report it as an unconstrained accuracy reference, not a matched-budget system. Hold query-time compute and output budgets fixed, and also report latency and recall at multiple compute limits.
3. **Admission:** Always-admit FIFO or LRU/frequency caching versus adaptive probation, same passage representation, active/archived accounting and queries. Separate admission from reinforcement; do not alter both simultaneously.

For all: pre-register hypotheses and seeds, validate on synthetic event sequences and development only, measure evidence survival, retrieval, content preservation, access/storage/latency, and negative cases. Report dependence caused by shared histories and session-label artifacts. Keep all 98 held-out questions frozen. Existing v1/v2 and prior results remain unchanged. No one experiment should be interpreted as proving a complex architecture is better.
