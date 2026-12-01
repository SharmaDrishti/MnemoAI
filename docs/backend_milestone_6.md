# Backend Milestone 6 — Retrieval performance

## Baseline and implementation gates

The November 21, 2026 baseline passed all 175 tests. The original source tree was copied to a temporary directory before implementation, preserving working-tree changes. The old release means of 11.2 ms noncompact and 105.2 ms compact remain historical results. In the current warm synthetic replay, compact fallback medians were 17.91 ms for one candidate and 101.25 ms for three at the engine boundary. Median regeneration was 17.43 and 99.90 ms. Durable ASGI medians were 39.73 and 128.36 ms. The detailed profile separates encoder work, rank preparation, SQLite operations, checkpoint encoding and committing.

The 20-pair regeneration probe recorded a three-candidate scalar median of 98.59 ms and grouped median of 94.75 ms with identical fixture vectors. One-candidate times were comparable. Group regeneration only for multiple eligible compact candidates and capable encoders. Keep all FTS candidates and preserve the score formula. Reuse already prepared active windows and tokens during a fallback rerank. Hash each serialized durable frame once per save. Changes must preserve ordered returned windows and offsets, candidate and recovered IDs, recovery/event counts, revisions, undo/redo, durable checks and storage limits. A grouped result has one measured model interval and one regeneration event per candidate. Batches retain the existing 32-window model batch limit. Any new workspace is operation-local and contains only the already-bounded search candidates, windows or history-frame descriptors. There is no persistent vector cache.

Acceptance requires exact output parity on the fixed fixtures and approved 13-history development slice, tests for failure rollback, untouched held-out evaluations, and benchmark results reported by workload and boundary. One faster microbenchmark is insufficient. If grouped inference changes meaningful results or adds an unjustified regression, remove or narrow it.

### Integrated gate decision

Grouped regeneration preserved ranked development windows, yet the larger compact fixture's engine median worsened from 101.25 to 105.24 ms, and durable ASGI from 128.36 to 135.59 ms. The initial isolated result did not generalize to the complete path. Grouping is excluded from production.

For repeated searches, the baseline measured regeneration at about 98% of compact recovery engine time and 99.90 ms for the three-candidate median. Test a separately opt-in, per-instance reuse policy for only the latest dormant candidate set. Require exact payload matching, no on-disk vectors, explicit charged bytes and invalidation on state changes, deletion, failed operations and close. Keep scalar calls for misses. Confirm-use, fresh scopes and default deployments must retain their usual recovery behavior. Validate that any measured warm improvement is reported separately from first recovery and durable requests.

## Reproduction and controls

Measurements were collected November 21, 2026 on Apple Silicon with macOS 15.7.4, Python 3.14.2, SQLite 3.50.4, NumPy 2.5.5, Torch 2.15.0, and Sentence Transformers 5.7.0. CPU inference used the cached MiniLM revision shown in the aggregate, with one OpenMP and OpenBLAS thread, fixed hash seed, and tokenizer parallelism disabled.

The synthetic fixture uses 12 and 160 retained memories, 5,000 and 48,000 active-index bytes, a 1.6 MB live SQLite budget, a three-candidate fallback cap, and up to five output windows. Durable trials use a three-operation, 6.4 MB history allowance. Query families cover active success, one- or three-candidate recovery, and a keyword miss. The original and final code read exactly the same frozen images and queries. Timed trials restore a fresh image, discard one warm-up per condition, and record 20 repeats per active and recovery case. Misses get three repeats. The aggregate reports ranges and nearest-rank p95. cProfile, stage hooks and SQL statement counts come from separate diagnostic trials. Durable ASGI measures the request including encoding, body preparation and synchronous commit, without socket transport or a browser. Engine-only excludes query encoding and ASGI. Public core includes query encoding and transaction handling. The cold run loads the cached model in three new processes. The optional cache probe alternates order on continuously open instances using the same frozen initial state.

The development engineering replay reused the already approved checksum-pinned 13 development histories at indices 65–77, cached ingestion embeddings, chronology, 250,000 active bytes, 1.6 MB SQLite, and the archived query/output settings. It uses three repeated warm engine timings per history and compares per-history medians. The held-out histories were never selected or scored. No receipt, event timing, or evidence label enters ranking. Existing release and archived profile artifacts were preserved.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=2027
run="$PWD/data/results/milestone6-replay"
mkdir -p "$run"
baseline=$(mktemp -d /tmp/mnemo-m6-baseline.XXXXXX)
cp -R src scripts "$baseline/"
mkdir "$baseline/studio"
cp -R studio/backend "$baseline/studio/"
ln -s "$PWD/data" "$baseline/data"
source_patch="$PWD/data/results/milestone6/m6-source.patch"
(cd "$baseline" && patch -s -R -p1 < "$source_patch")

python scripts/profile_milestone6.py --source "$baseline" --fixtures "$run/fixtures" \
  --output "$run/original" --variant original
python scripts/profile_milestone6.py --fixtures "$run/fixtures" \
  --output "$run/final" --variant final
python scripts/profile_milestone6.py --development --source "$baseline" --output "$run/dev-original"
python scripts/profile_milestone6.py --development --output "$run/dev-final"
python scripts/probe_milestone6_regeneration.py "$run/fixtures" "$run/batch.json" --source "$baseline"
python scripts/probe_milestone6_components.py "$baseline" "$run/fixtures" "$run/components.json"
python scripts/probe_milestone6_components.py "$baseline" "$run/fixtures" "$run/diagnostics.json" --diagnostics-only
```

The reverse patch captures only this milestone's source changes against the uncommitted Milestone 5 baseline. An existing copy of that baseline can be passed via `--source` instead. Raw trials and the patch are local under ignored `data/results/milestone6`. The [portable aggregate](../reports/backend_milestone_6_profile.json) contains summary distributions, storage, stage timings and quality checks without per-question records.

## Where the time goes

- The original development compact engine averaged 176.93 ms. Regeneration averaged 170.03 ms, about **96%** of that mean. It happened on three-candidate fallback for four histories. The synthetic compact recovery medians put regeneration at roughly **97–99%** of engine time. An active-only query skips this cost. A keyword miss can activate fallback with zero candidates and zero regeneration.
- The independent warm CPU query runs had medians of 4.15–4.39 ms and p95 of 4.76–5.25 ms. Cold process model initialization was 1.98 s median in the original and 2.06 s in the final run. Their first query median was 8.53 and 8.30 ms, respectively. Model loading is separate from search latency.
- Fallback still uses the existing no-active, low-cosine, or no-query-token-overlap conditions. The focused FTS query for the larger recovery fixture took 0.056 ms median and 0.071 ms p95. SQLite used the FTS virtual index, primary-key and node-status lookups, then a temporary order structure for BM25 and sequence. There was no safe content-based prefilter that could discard candidates while preserving hybrid ranking. The existing dormant-status filter and candidate cap were retained.
- The original large compact diagnostic attributed around 0.40 ms to cosine scoring and 0.76 ms to two ranking calls. On the same fixture, engine traces counted 37 read statements and six event writes for recovery, compared with 32 reads and no engine writes for the active query. This excludes restore-time queries and counts actual SQL trace statements by leading verb. Query-time vector reads, row loads, fallback and events remain separate in the aggregate.
- A larger original durable recovery diagnostic attributed about 2.85 ms to restore, 1.59 ms to durable serialization and 11.14 ms to commit. Snapshot and revision processing were about 0.09 and 0.07 ms in that diagnostic. The public API updates search clock/bookkeeping and persists receipts and events through the normal transaction. The compact search vectors themselves are temporary. Response preparation in a focused large compact fixture measured 0.029 ms median for dataclass conversion and JSON serialization, with an approximately 7.4 KB response. The aggregate keeps those focused timings separate from end-to-end ASGI.

## Implemented changes

1. **Exact reuse of active rank preparation.** When fallback expands the pool, reuse the active UTF-8 windows and token counts. BM25 corpus statistics, fusion, ordering and output packing still use the complete candidate set. The isolated two-rank median moved from 0.282 to 0.228 ms, down 0.054 ms (**19.1%**). Warm end-to-end active-path timings were mixed.
2. **Single-pass durable frame digesting.** Compute each frame digest once during checkpoint encoding and use it for the same dimension check and manifest. The isolated three-frame checkpoint median moved from 3.003 to 1.753 ms, down 1.250 ms (**41.6%**). The original and final encoder generated byte-identical envelopes. SQLite journaling, verification, clock semantics and commitment are unchanged.
3. **Opt-in reuse for repeated compact recovery.** A live `MnemoCore` can keep exact packed vectors from its latest eligible dormant candidate set. A hit requires the same retained memory ID and SHA-256 of the exact source payload. The cache belongs to one instance, uses the caller's encoder and introduces no scoring approximation. It defaults to zero, has a 4 MiB configurable ceiling, and charges packed vectors, IDs, digests and a fixed per-entry allowance. Its status reports the configured limit, charged bytes, entries and last search hits. It clears on relevant state changes, rollback, undo/redo, close, or when the next candidate set excludes the entries. Candidates removed by budget enforcement are pruned before the search returns. Confirmed-use regeneration still uses the normal scalar path. The cache is never serialized or restored, and durable Studio and AgentMemory requests keep it disabled.

Grouped inference was rejected after the integrated gate. Its vectors matched in the isolated probe and its development ranking matched, but its larger integrated fixture regressed. FTS restructuring was deferred because the existing indexed query was small. An unbounded or cross-request durable cache would increase resource and invalidation complexity.

## Measured outcomes

Times are milliseconds. Each cell reports mean / median / p95, with cache off unless noted. The table shows representative conditions. The aggregate includes every workload and the absolute paired timing differences.

| Fixture and boundary | Original | Final |
|---|---:|---:|
| 12, compact recovery, engine | 18.04 / 17.91 / 20.21 | 16.47 / 16.39 / 17.13 |
| 12, compact recovery, durable ASGI | 40.12 / 39.73 / 42.45 | 37.75 / 36.79 / 42.52 |
| 160, compact recovery, engine | 101.89 / 101.25 / 108.11 | 88.31 / 84.95 / 101.71 |
| 160, compact recovery, durable ASGI | 129.70 / 128.36 / 137.00 | 114.85 / 113.89 / 120.38 |
| 160, noncompact recovery, engine | 0.96 / 0.94 / 1.10 | 0.94 / 0.92 / 1.06 |
| 160, compact active-only, engine | 0.52 / 0.51 / 0.58 | 0.69 / 0.61 / 1.08 |
| 160, compact active-only, durable ASGI | 36.36 / 36.18 / 39.42 | 35.58 / 35.34 / 39.52 |
| Development, noncompact engine | 6.72 / 5.29 / 10.53 | 5.45 / 5.11 / 6.96 |
| Development, compact engine | 176.93 / 5.16 / 678.87 | 160.36 / 4.97 / 635.42 |

The 160-memory default compact durable median fell 14.47 ms (11.3%). Its encoder-only regeneration time also varied between these sequential runs despite unchanged scalar encoding, so the entire change cannot be credited to rank preparation and serialization. On the 13-history sample, p95 is the maximum per-history median. First-load and active-only numbers vary on this host, and several tails regressed. The isolated probes support the smaller rank and serialization gains.

For the separately interleaved cache-on probe on an already open core:

| Repeated compact recovery | Cache off mean / median / p95 | Cache on mean / median / p95 | Model regenerations per warm search | Charged cache |
|---|---:|---:|---|---:|
| 12 memories, one candidate | 20.90 / 20.62 / 23.83 | 5.12 / 5.03 / 5.61 | 1 → 0 | 1,892 B |
| 160 memories, three candidates | 98.72 / 93.43 / 143.88 | 6.44 / 6.36 / 7.41 | 3 → 0 | 8,748 B |

The larger repeated median saved 87.07 ms (**93.2%**) in that probe. The first recovery still performed all required regenerations and showed no established speedup. Existing timings of 11.2 and 105.2 ms remain separate historical release results.

## Retrieval quality and resource impact

All 36 synthetic size/mode/query/boundary cases matched ordered memory IDs, offsets, source spans, recovered IDs, and final event and byte counts with the cache off. All 26 development pairs matched exact windows, retained IDs, recovery details and budgets. Evidence-session retrieval was **79.2%** in each representation before and after. Marked-turn coverage stayed **74.0% noncompact** and **72.4% compact**. In each representation, four eligible histories had incomplete evidence and one returned no gold evidence. No answer accuracy was evaluated.

The 160-memory compact default fixture retained 44,660 embedding bytes and a 626,688-byte live SQLite image. Its durable ASGI registry reported 1,900,544 bytes before and after the code change. Mean development stored embeddings and SQLite bytes were also identical per representation. Whole-process RSS high-water readings were about 659 MB original and 624 MB final in the synthetic harness. These are process-level readings, not measurements of a single optimization's allocations or a general memory reduction.

The opt-in cache preserved ordered results and dormant state in the repeat probe. It produces regeneration events only when the model runs. The larger repeat fixture retained the same embedding bytes and ended at 634,880 live SQLite bytes with cache, versus 647,168 without. Fewer regeneration events account for the change. Optional-cache event pressure can therefore differ at an eviction boundary. Tests cover invalidation when a candidate is erased during enforcement. The cache bytes are separate from active and live SQLite caps. The documented per-entry charge is an accounting allowance, while actual interpreter allocation can vary.

## Operating recommendations and remaining work

- Use compact dormant storage when embeddings materially constrain recoverable history and the occasional regeneration delay fits the workload. Noncompact can be a better fit for latency-sensitive, infrequent reads with sufficient storage.
- For repeated offline queries on one live instance with a deterministic encoder, opt into `MnemoCore(regeneration_cache_bytes=64_000)` and inspect `regeneration_cache_status()`. Keep the cache off when additional RAM is unwelcome or access patterns rarely repeat. Clear eligibility and budgets remain enforced.
- Durable calls still pay SQLite image validation and commit costs. Large histories are particularly sensitive to whole-image serialization and the filesystem. Socket and multiuser throughput, cache-on development recall, and independent hardware replication remain unmeasured. The fixed sample supports an engineering comparison rather than a general quality claim.

## Verification

All 184 tests passed, including the 175-test baseline and nine new search and fault-injection checks. FastAPI, durable restart, undo/redo, state isolation and concurrent mutation tests passed. All three agent examples ran with the cached local model. Compilation, Git whitespace verification, wheel build and installed-wheel search/cache smoke passed. Full dependency installation in a fresh environment could not resolve NumPy from the available package sources.
