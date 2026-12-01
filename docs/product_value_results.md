# MnemoAI product decision · November 21, 2026

**PIVOT.** Position the working library as local, source-linked memory management for applications that need durable scopes, idempotent writes, inspection and reversible operations. The evidence does not justify pitching it as the best general-purpose retrieval engine for tight storage budgets. Keep compact mode as an option with a workload-dependent tradeoff. Keep INT8 in the evaluation harness.

The acceptance criteria were fixed in the [product decision protocol](product_value_protocol.md). The current baseline passed 184 tests, including the 175-test pre-Milestone 6 baseline. The production engine, existing research artifacts and 98 reserved questions were preserved.

## Public development comparison

All five methods saw the same chronological session payloads in the same 13 reused LongMemEval-S development histories with one abstention history. The 12 eligible histories contribute evidence scores. The study used the local pinned CPU MiniLM encoder, cached ingestion vectors, five windows of at most 1,500 bytes each, an 8,000-byte context cap, and a 1,600,000-byte live database budget. MnemoAI modes additionally shared a 250,000-byte active-index cap and a three-candidate dormant fallback. The simple alternatives searched their entire retained store. This is an intentional product difference. They lack the tier and recovery controls, public deduplication metadata and lifecycle history that cost space in MnemoAI.

The plain dense baseline stores FP32 in SQLite and computes exact cosine over the same source chunks. It uses the same lexical/semantic window-packing logic as MnemoAI. The FTS5 baseline uses BM25 on windows and keeps their indexed text alongside the source and source offsets. Both use FIFO and account for actual SQLite pages. Byte columns are mean stored database and vector payload bytes. Latencies are mean, median and nearest-rank p95 in ms, computed from the medians of three paired searches on restored images. They exclude query encoding. With 13 observations p95 is the maximum.

| Mode | Evidence retained | Evidence retrieved | Marked source coverage | Embedding bytes | SQLite bytes | Engine mean / p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Plain FP32 SQLite | 100.0% | 100.0% | 93.3% | 737,350 | 1,387,914 | 13.44 / 13.44 / 14.14 |
| SQLite FTS5 | 95.8% | 95.8% | 82.2% | 0 | 1,587,673 | 1.04 / 1.01 / 1.81 |
| MnemoAI noncompact | 79.2% | 79.2% | 74.0% | 425,811 | 1,508,273 | 5.38 / 4.96 / 6.91 |
| MnemoAI compact | 91.7% | 79.2% | 72.4% | 238,732 | 1,549,863 | 101.20 / 4.91 / 385.84 |
| MnemoAI dormant INT8 prototype | 83.3% | 79.2% | 72.4% | 297,935 | 1,502,917 | 5.42 / 4.98 / 7.18 |

Plain dense never needed to evict in this slice. Its simpler storage layout fit the complete input under the common cap. FTS5 needed no query model. Its evidence retrieval was 16.7 percentage points higher than both shipping MnemoAI modes. Within MnemoAI, compact kept more evidence sessions and reduced vector payload bytes by 43.9% at the cost of higher SQLite consumption and a large recovery tail. The search path returned six dormant records across the slice in each MnemoAI mode, including distractors. Counts of returned dormant records do not establish evidence recovery or answer quality. Storage assertions held for the final database, active bytes and output in every completed trial. SQLite allocations during writes or VACUUM are distinct from final database pages.

The compact variant executed 12 model regenerations across four histories. Average regeneration was 95.54 ms across the full slice, approximately 94% of 101.20 ms mean engine search. Mean active processing took 4.66 ms, measured fallback including regeneration took 95.84 ms, and final ranking took 0.60 ms. Query embedding, measured separately, took 6.89 / 6.77 / 9.49 ms. The first-after-restore vs subsequent process-warm timings and exact-window agreement are in the aggregate. These sample sizes and overlapping histories do not support reliable high-percentile estimates or independent confidence intervals. Historical release means of 11.2 ms and 105.2 ms remain separate.

## INT8 and the simpler batching alternative

The prototype uses a versioned six-byte header, one little-endian FP32 scale and 384 signed codes per vector. It calibrates each vector against its maximum absolute component, clips to ±127, and deterministically encodes zero vectors. It expands only the bounded keyword-candidate pool for scoring with the existing cosine implementation and applies no cached model calls. The experiment uses per-vector scales. Sentence Transformers documents a separate approach using per-dimension calibration ranges. [Sentence Transformers quantization reference](https://sbert.net/docs/package_reference/util/quantization.html)

On the four compact regeneration histories, engine p95 fell from 385.84 to 7.18 ms, approximately 54×, with zero regeneration. Evidence recall and marked coverage matched compact, but exact ranked windows matched only 10 of 13 histories. INT8 consumed about 59 KB more embedding bytes than compact and preserved 8.3 percentage points less evidence. SQLite was about 47 KB smaller because less material was retained and regeneration events were absent. The measured query expense includes decoding and scoring. Transient output is ordinary FP32 at 1,536 bytes per decoded vector, plus NumPy intermediates. Codec-only RSS and durable INT8 costs were not isolated. The experiment never writes the format to production snapshots, changes fallback candidate discovery, or promises reactivation or migration compatibility.

A separate eight-repeat encoder-only batch check preserved exact vectors. Grouping three candidates reduced median model time from 54.46 to 47.58 ms. Grouping one candidate moved 10.63 to 10.66 ms. Milestone 6 previously found regressions when grouped encoding ran through the full recovery path. This narrower measurement did not justify enabling batching. The bounded live-instance cache remains available for repeated queries in non-durable use.

## Current search and persistence boundaries

A separate replay used the existing synthetic 12- and 160-memory images with eight timed repetitions per main case. It separates model initialization, pure engine, public Python core and durable ASGI request timing. The 160-memory result below includes optional history in the durable registry and excludes socket/browser transport.

| 160-memory condition | Engine p50 / p95 | Public Python p50 / p95 | Durable ASGI p50 / p95 |
|---|---:|---:|---:|
| Noncompact recovery | 0.89 / 1.06 ms | 7.12 / 8.90 ms | 42.96 / 48.34 ms |
| Compact active-only | 0.55 / 0.74 ms | 7.52 / 9.91 ms | 43.75 / 58.65 ms |
| Compact recovery | 81.13 / 91.77 ms | 100.74 / 122.40 ms | 135.74 / 153.32 ms |

Three fresh processes measured model start medians of about 1.92 s and first query encoding medians of 9.03 ms. For one separate compact durable diagnostic, query embedding took 6.82 ms, row loading with regeneration 110.13 ms, cosine 0.41 ms, ranking 0.45 ms, restore 2.60 ms, checkpoint snapshot 0.19 ms, serialization 1.61 ms and durable commit 11.84 ms. SQLite tracing observed 53 reads, 7 writes and 32 control statements. Hooks and SQLite tracing were diagnostic, so their times are separate from the main repetitions. The synthetic harness process high-water RSS was about 673 MB, including the model and instrumentation. It is not codec-specific RSS.

## Independent fictional reference assistant

The [frozen assistant fixture](product_reference_fixture.md) used eight application scopes and 40 questions. Each scope ingested 68 notes and reopened its storage before query. The caller-facing path used actual AgentMemory, stable SQLite persistence and the real CPU model. The no-memory control provided no retrieved source. Plain SQLite and MnemoAI used the same source inputs, 192 KiB live cap, question set and 6,000-byte serialized context limit. MnemoAI also used a 12,000-byte active cap and durable retry receipts.

| Mode | Evidence retrieved (32 answerable questions) | Request mean / p50 / p95 | Mean live SQLite | Mean persistent registry/file | Mean notes retained |
|---|---:|---:|---:|---:|---:|
| No persistent memory | 0/32 | Control, no search | 0 B | 0 B | 0/68 |
| Plain FP32 SQLite | 24/32 | 6.54 / 6.20 / 8.63 ms | 147,456 B | 147,456 B | 68/68 |
| MnemoAI noncompact | 0/32 | 21.28 / 20.23 / 27.12 ms | 192,512 B | 221,184 B | 2/68 |

The result cleared the reference latency goal and failed the usefulness gate. The public comparison also failed the predeclared baseline advantage. The clustered interval over the eight fictional users is −75 to −75 percentage points. Every user produced the same gap on shared templates, so this interval is descriptive of the fixture and conveys no generalization. Plain dense always retrieved both historical and current records in the temporal cases. It provided irrelevant context on every missing-information question. MnemoAI also supplied irrelevant context on every missing question. Neither retrieval behavior demonstrates correct temporal answers or abstention. No Ollama server or other local answer model was available, so answer correctness is outstanding.

MnemoAI recorded an average of 24 transactional budget rejections per scope. The unscored diagnostic scope retained only 3,080 embedding bytes near the database cap and recorded 106 events with 15,378 bytes of event fields before SQLite overhead. Source rows, metadata, FTS structures, event history and schema share the cap. These observations do not isolate the byte contribution of each table. The fixed engine can continue to accumulate lifecycle events while demanding live memory fit in the same database. This is operationally important under the tested cap even though rejected writes fail safely.

## Stop decision and qualifications

Developers can already store and inspect sources, search from a local model, reopen isolated sessions across processes, repeat requests safely, and use bounded reversible operations. The integration avoids implementing those mechanisms separately. No external developer timing or adoption study establishes the size of that practical benefit.

Choose plain FP32 SQLite for similar small workloads when retrieval is the only requirement, or try FTS5 when lexical cues are enough and inference cost matters. MnemoAI's specific demonstrated advantage is within its own tiered modes, where compaction retained more evidence with fewer dense bytes. General retrieval superiority, answer correctness and reliable retention for the tested tight durable budget remain open. If the owner revisits product development, first choose whether inspectable lifecycle provides enough value to warrant a separate bounded budget-capacity investigation. Treat explicit budgeting for audit and usable live source bytes as the initial diagnostic, rather than adding another retrieval architecture.

The product-gated website stage stayed deferred. No release candidate is asserted. Package build and real cached-model example execution passed from an installed wheel with shared preinstalled dependencies. A clean dependency fetch could not resolve NumPy in this environment. Independent public validation also remains open. The stronger protocol uses [LongMemEval's upstream schema](https://github.com/xiaowu0162/longmemeval) and identifies [LoCoMo](https://github.com/snap-research/LoCoMo) as a possible group-separated check. Download from the source host failed in this environment. Do not promote the fictional fixture into a public-corpus claim.

## Reproduce

From the checkout with local released development data, the existing ingestion cache, and the pinned cached model:

```bash
HF_HUB_OFFLINE=1 python scripts/product_value.py data/results/product-value-repro
HF_HUB_OFFLINE=1 python scripts/product_reference_assistant.py data/results/product-reference-repro.json
HF_HUB_OFFLINE=1 python scripts/profile_milestone6.py --fixtures data/results/milestone6/fixtures --output data/results/product-pipeline-repro --repetitions 8 --variant product-current
HF_HUB_OFFLINE=1 python scripts/probe_milestone6_regeneration.py data/results/milestone6/fixtures data/results/product-batch-repro.json --repetitions 8
```

The assistant runner optionally accepts `--model MODEL_NAME` for a running local Ollama instance. The aggregate [results JSON](../reports/product_value_2026_11_21.json) contains no evaluation queries, source content or memory text. Per-history outputs stay under ignored `data/results/`.

## Verification

- Baseline: 184 of 184 Python tests passed. Final: 187 of 187 passed with the real cached-model test enabled, including FastAPI, durable restart and undo/redo coverage.
- Three existing agent examples passed, including process-restart isolation and explicit feedback. The new assistant replay completed all eight scopes without an answer model.
- The package wheel built. An installed-wheel smoke test used the real cached encoder and preinstalled dependencies. The existing environment passed `pip check`. A clean dependency install remains outstanding.
- MnemoStudio's existing TypeScript and Vite production build passed. Browser workflows and the outstanding Playground functionality were outside this validation.
- Compilation, aggregate JSON parsing and `git diff --check` passed.
