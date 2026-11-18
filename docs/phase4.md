# Phase 4: cognitive prototype and evaluation

## Adaptive decision investigation

The Phase 3 adaptive and FIFO pilot recall happened to match; that does not mean they made the same choices. `scripts/phase4_diagnostics.py` replays the ten pilot histories without reading gold evidence or questions. In 6,136 memory-observations the importance minimum/median/maximum were 0.003/0.438/0.500; decay-rate minimum/median/maximum were 0.0155/0.017298/0.029913 per day. In the adaptive trajectory, 93 of 224 evictions picked the oldest currently retained memory. This compares with FIFO's choice from the same adaptive set, not a complete independent FIFO trajectory. The current salience is a word-count proxy capped at 1, so long texts saturate importance at 0.5 without prior recalls. Variation exists but is not evidence of meaningful importance. Equal aggregate recall can arise despite different choices, and this small pilot cannot settle why the same aggregate happens beyond those observations.

## Separate event mechanisms

Explicit `reinforce(id)` records one observed recall and boosts its linked neighbors. `ingestion_boost` is a separate optional configuration, default zero. Before an arriving experience is admitted, it compares its session-centroid embedding to current memories, and boosts up to `max_neighbors` above the threshold by `ingestion_boost * cosine * (1-strength)`. It does not increment explicit-recall counts. It uses only the current incoming text and current stored memories. Similarity is not proof of an association, and repeated irrelevant text can be strengthened. The incoming item can still be evicted. Default parameters are exploratory, not tuned claims.

The adaptive store exposes a chronological `events()` list containing creation, decay, explicit reinforcement, ingestion reinforcement, associative activation and eviction. These records include numeric state, not a user-facing graph layout. Logging is stored inside SQLite and contributes to that database's measured size; baseline stores currently do not emit equivalent event logs. Runtime and disk comparisons must account for that instrumentation overhead. Embedding model, session-level chunking and semantic search remain shared.

## Temporal facts

`TemporalFactStore` is a separate, explicit structured-fact API, not free-form fact extraction or natural language inference. Callers provide subject, attribute, value, valid time, recording time, provenance and whether an update is confirmed. A confirmed conflicting value makes the previous current value historical; an unconfirmed conflicting value is marked potentially contradictory and does not replace the current one. An unconfirmed first claim is uncertain. Historical lookup uses validity intervals and does not reveal a fact before its recording time. The exact-value, single-valued-attribute assumption is unsuitable for many facts, for example multiple jobs or addresses, and caller confirmation is not independent verification. Same-value claims, out-of-order data, typos, negation, and naturally ambiguous statements require human review or a future validated extractor. Temporal fact events include creation, contradiction detection and historical update. The temporal store is not integrated into semantic retrieval or the adaptive benchmark; historical queries are structured lookups.

## Controlled scenarios

`experiments/cognitive_scenarios.py` generates deterministic fictional vectors, labels and event sequences for repeated recall, selective forgetting, associative activation, long-term importance, repeated irrelevant experiences and related-memory interference. The conditions share inputs, but unlimited storage has no capacity bound and salience-only directly sees the hand-assigned salience. These are unit-scale behavior demonstrations, not estimates of model quality. In the current sample the adaptive memory retained the designated item in selective forgetting, long-term importance and related interference, but not repeated recall, associative activation, or repeated irrelevant input. Salience-only retained it in all six; FIFO retained it in none; unlimited retained it in all six. These outcomes show that reinforcement does not guarantee retention and a simple importance baseline can do better under hand-assigned labels.

## Reproducibility and benchmark limits

The Phase 4 runner is separate from earlier files and uses the same chunked representations, cutoff and split. It runs six baseline families, an adaptive condition, ingestion reinforcement and two ablations at a selected capacity; random eviction uses three fixed seeds. Metrics include evidence retained and retrieved, Recall@1/@5, MRR@5, nDCG@5, storage and timings. Ablations set equal decay rates or zero importance weights; turning ingestion reinforcement off is a third comparison. Evaluation is restricted to pilot and development. Store log overhead, the lack of byte-matched budgets, session overlap and the conservative timestamp cutoff continue to limit interpretation. No explicit recall stream is invented for the benchmark.

Example structured update (the caller is responsible for deciding whether to confirm it):

```python
from datetime import datetime, timezone
from mnemoai.temporal import TemporalFactStore

t1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
t2 = datetime(2025, 2, 1, tzinfo=timezone.utc)
with TemporalFactStore('facts.sqlite') as facts:
    facts.add('Alex', 'address', 'Miami', valid_from=t1, recorded_at=t1,
              provenance='user statement', confirmed_update=True)
    facts.add('Alex', 'address', 'Orlando', valid_from=t2, recorded_at=t2,
              provenance='user confirmed move', confirmed_update=True)
    print(facts.lookup('Alex', 'address'))           # Orlando
    print(facts.lookup('Alex', 'address', as_of=t1)) # Miami
```

## Actual development results

The corrected expanded run evaluated 50 development questions (46 eligible for evidence scoring) plus the existing 10-question pilot, at capacities 10, 20 and 40. Per-question records are preserved in `data/results/phase4_c10.json`, `phase4_c20.json` and `phase4_c40.json` (720 records per file), with incremental JSONL checkpoints. No held-out questions were run. `reports/phase4_benchmark_summary.json` contains aggregate configurations and all metrics. Recall@5 is macro session-level evidence recall, not answer accuracy. The random rows show the range across seeds 17, 42 and 2027.

| Policy | Recall@5, 10 | Recall@5, 20 | Recall@5, 40 |
|---|---:|---:|---:|
| Unlimited | 84.0% | 84.0% | 84.0% |
| FIFO | 20.5% | 42.0% | 72.0% |
| Uniform decay | 20.5% | 42.0% | 72.0% |
| Random (seed range) | 14.9–22.3% | 36.5–44.1% | 65.9–78.5% |
| Salience-only (length proxy) | 40.4% | 68.4% | 81.8% |
| Semantic redundancy | 5.9% | 22.6% | 54.3% |
| Adaptive, no ingestion boost | 21.6% | 45.5% | 71.7% |
| Adaptive, ingestion boost | 21.6% | 46.6% | 72.8% |
| Constant-rate ablation with ingestion boost | 20.5% | 44.2% | 72.0% |
| Zero-importance ablation with ingestion boost | 20.5% | 44.2% | 72.0% |

Adaptive evidence retention with ingestion was 23.8%, 50.6% and 81.2%, respectively. At capacity 20, its average SQLite file was 2.79 MB, ingestion 0.75 seconds and cached-query retrieval 28.2 ms; salience-only was 3.20 MB, 0.28 seconds and 33.8 ms. These file sizes include retained contents, chunks and (for adaptive) persistent event logs, but exclude the shared model, cache and raw dataset. The runs shared the Mac concurrently, so timing is not a controlled benchmark. A length-based proxy favors longer sessions and larger byte footprints; session count is not a byte-matched budget. No statistical significance is claimed.

`parse_structured_fact` optionally extracts a caller-formatted `subject | attribute | value` string; it rejects normal free-form sentences. This is a deliberately constrained structured input method, not natural language understanding. Direct user or other trusted confirmation is still required for supersession.

In the controlled repeated-recall scenario, explicit recall raised the target's strength to 0.8070 before competition, versus 0.6281 with recall disabled. Both variants nevertheless evicted it after later arrivals. In the related-interference scenario, the designated memory survived with the ingestion boost and was evicted when it was disabled. Both are deterministic demonstrations with fictional inputs, not performance estimates.
