# MnemoAI release candidate

**Status: READY FOR OWNER REVIEW.** The supported local short-note workload and the durable API journey passed. Browser rendering and a fully independent dependency download remain owner-review checks because this environment could not start a listener or reach PyPI.

## What ships

- Source-linked, local semantic search, configurable active and total budgets, optional compact dormant vectors, and confirmed-use recovery.
- Scoped persistence across restarts, duplicate policy and idempotency, inspection and deletion, and separately bounded undo and redo.
- The provider-independent AgentMemory adapter for controlled ingestion and structured prompt context.
- Studio Advanced mode supports saved and temporary sessions, duplicate-aware ingestion, versioned undo and redo, source inspection, memory deletion, and saved-session deletion. Guided mode uses a separate temporary scope and reports real recovery outcomes. Store Memory reports acknowledged saves separately from failed refreshes.
- Home includes the seven-stage **How MnemoAI Works** illustration with a stable example note, optional compaction, and reduced-motion support. The hero implementation remains unchanged.

## Defaults and practical capacity

New scopes keep full-precision vectors with `compact_dormant=False`, `active_bytes=250_000`, and `total_bytes=1_600_000`. Reversible tiering and bounded recovery remain available. Studio's Advanced mode selects duplicate reuse and allocates up to eight history operations and 6.4 MB of separate history. Python history remains opt-in. Existing snapshots preserve their settings and original page size when reopened.

Start with at least **512 KiB** of live SQLite capacity for comparable short-note workloads. **384 KiB** was the lowest tested cap that kept all 68 notes with the normal active budget, with approximately 2 KiB remaining. It is a measured fixture boundary. The actual requirement depends on note length, embedding count, indexes and lifecycle activity. Very small values that cannot hold the schema return a budget error with guidance. The original 192 KiB value remains supported for smaller workloads and explicit pressure tests.

The original database allocated 168 KiB before adding a note. The new public store allocates 47 KiB with duplicate reuse. It uses 1 KiB pages and merges reusable full-text-search space before choosing a victim. The engine also reclaims index space after each eviction before deciding whether to remove the next source. A plain VACUUM kept old FTS postings and could evict the just-inserted note even when the remaining live rows fit after index reclamation. Schema, event history, offsets, embeddings, and provenance remain inside the metered database. The change uses SQLite's documented FTS operation. [SQLite FTS5 optimize](https://www.sqlite.org/fts5.html#the_optimize_command)

Representative physical page allocation from the unscored fixture. SQL indexes are separate from FTS postings and table pages. Each column represents the full file at that boundary.

| SQLite page class (bytes) | Original 192 KiB | Corrected 192 KiB | Corrected default |
|---|---:|---:|---:|
| SQL indexes | 77,824 | 46,080 | 90,112 |
| FTS structures | 16,384 | 7,168 | 17,408 |
| Lifecycle events | 24,576 | 41,984 | 13,312 |
| Record, source mapping and admission metadata | 28,672 | 30,720 | 84,992 |
| Embeddings table | 4,096 | 41,984 | 140,288 |
| Shared source text table | 4,096 | 11,264 | 34,816 |
| Other schema and tables | 36,864 | 13,312 | 14,336 |
| **Live database** | **192,512** | **192,512** | **395,264** |

The pressure case retained more records and accumulated more lifecycle events. Those events are charged to SQLite. Vector payloads in the three columns were 3,080, 30,800, and 104,720 bytes respectively. The gap between payloads and allocated pages includes SQLite record and page overhead. The original pressure log showed 24 rejections and 42 evictions in the diagnostic scope, driven by a nearly full empty schema, FTS overhead and fixed FIFO pressure. Admission and archive policy ordering, lifecycle event content, source mapping, durable receipts and history were preserved.

## Matched assistant replay

The replay uses the existing eight fictional users, 68 chronological notes per scope, 40 questions, the pinned MiniLM CPU encoder, and a 6,000-byte returned context limit. The original cap and its 12,000-byte active pressure condition stayed frozen. Practical and default evaluations use 250,000 active bytes. Plain SQLite accepts and retains all 68 notes at every matched total cap tested. It scored 24 of 32 in every replay. MnemoAI scopes use durable receipts and disable optional history for these measurements. Bytes are averages per scope. End-to-end latency includes encoding, retrieval and persistence, without model answer generation, HTTP transport, or rendering.

| Configuration | Accepted / retained / rejected per scope | Evidence / 32 | Mean / p95 ms | Live / persisted bytes |
|---|---:|---:|---:|---:|
| Original MnemoAI FP32, 192 KiB | 44 / 2 / 24 | 0 | 21.28 / 27.12 | 192,512 / 221,184 |
| Corrected FP32, same 192 KiB and active cap | 68 / 20 / 0 | 8 | 23.67 / 27.37 | 192,768 / 227,840 |
| Corrected FP32, 384 KiB | 68 / 68 / 0 | 24 | 25.28 / 29.42 | 391,168 / 425,472 |
| **Default FP32, 1,600,000 B** | **68 / 68 / 0** | **24** | **23.49 / 25.64** | **401,024 / 434,688** |
| Plain FP32 SQLite at matched default cap | 68 / 68 / 0 | 24 | 7.50 / 9.08 | 147,456 / 147,456 |
| Compact with deliberately tight active cap | 68 / 68 / 0 | 9 | 30.22 / 44.65 | 292,096 / 327,680 |
| Noncompact with same tight active cap | 68 / 68 / 0 | 9 | 22.26 / 24.69 | 418,304 / 453,632 |

Default persistence incurred 33,664 additional physical bytes at rest, with no journal bytes at inventory time. Registry metadata and retry receipts are included in file size. In-progress rollback journals and optional history add more bytes. A history allowance bounds retained undo frames separately from live SQLite. The lifecycle log uses the live cap and long-running applications should monitor it. The current local registry supports eight saved scopes. A scope has a 512-receipt ceiling shared by keyed operations. At that boundary existing keys can still replay and new keys produce a capacity error. Use deliberately scoped retention and account for receipts when integrating an active application.

The archived 13-history development comparison provides an additional like-for-like FP32, compact and INT8 comparison. Plain FP32 retrieved 100% of eligible evidence sessions, versus 79.2% for each MnemoAI representation. Engine p95 was 14.14 ms plain FP32, 6.91 ms noncompact, 385.84 ms compact, and 7.18 ms experimental INT8. INT8 retained less evidence than compact despite removing regeneration. It stays outside the release configuration. Those archive timings exclude query encoding and are separate from the durable replay here. [Archived product comparison](product_value_results.md)

Neither mode found the fixture's paraphrased beverage notes within the five-window budget. The current dormant fallback also depends on query cues. The comparison supports local usefulness at the recommended budget and parity with plain SQLite on this fixture. Plain SQLite is smaller and faster for simple retrieval here. Generated answer correctness and independent public-corpus generalization were outside this release verification. The 98 reserved questions and historical artifacts remain untouched.

```bash
HF_HUB_OFFLINE=1 python scripts/verify_release_capacity.py data/results/new-release-capacity.json
```

[Machine-readable release measurements](../reports/release_candidate_capacity.json)

## Installation and developer verification

From a local checkout using Python 3.11 or newer with SQLite FTS5 and snapshot support:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -c 'from mnemoai.core import LocalEncoder; LocalEncoder()'
HF_HUB_OFFLINE=1 python examples/agent_minimal.py
HF_HUB_OFFLINE=1 python examples/agent_chatbot.py
HF_HUB_OFFLINE=1 python examples/agent_multisession.py
```

The initial model load may require network access. The examples use the cached real retrieval model and require no paid API. The [developer integration guide](agent_integration.md) covers ingestion, failure handling, scope limits, inspection, reversible deletion and history. The [Studio setup](../studio/README.md) shows the saved registry configuration.

## Exact verification and browser checklist

- Python baseline: **187/187**. Final: **191/191** with the cached model enabled. Tests covered page layout and old snapshots, eviction under pressure, FastAPI duplicate and retry outcomes, source attribution, confirmed use, conflicts, deletion, undo, redo, parallel callers and independent-process recovery. The complete saved-session journey ran over ASGI with both deterministic and real CPU encoders.
- Frontend: **3/3** request tests passed. TypeScript and Vite production build passed. The wheel built and executed from a fresh virtual environment using existing installed dependencies. All three agent examples passed using the cached model. Fully independent dependency installation could not resolve NumPy because PyPI DNS was unavailable inside the environment.
- Browser: FastAPI and Vite both failed to bind to loopback with `EPERM`. A headless Chrome probe exited 134. The ASGI journey and frontend request tests do not establish WebGL rendering or browser interaction.

Owner browser checklist with both servers running:

1. In **Advanced**, select **Save across restarts**, name a scope and create it. Store a note. Expect one node and **Memory saved**. Submit identical text and metadata again. Expect **Already stored** and one node.
2. Search for that note. Open **Source spans and metadata** and confirm the exact source. Add a second note, inspect it, undo the add and redo it. Verify the second node disappears and returns. With two tabs, change state in one and choose undo in the stale tab. Expect the conflict message and refreshed state.
3. Reload the browser and restart FastAPI with the same session directory. Reopen the saved scope and verify IDs, source text and history. Close it and confirm it remains in the list. Delete it, then verify it cannot reopen. A temporary scope should end on backend restart.
4. After a confirmed write, block the optional `events` request in DevTools. Expect the save notification and a separate timeline warning. Restore it and choose **Refresh**. A retry after an interrupted response should leave one logical note.
5. Run Guided mode through storage, dormancy, search and confirmed use. Check that events and notes match the inspector and that a missed result is reported plainly. On Home, walk through all seven stages and toggle compact at stage five. Verify the original note stays visible as the vector releases and regenerates. Repeat with reduced motion.

No known critical defect remains in the tested local default workflow. Owner review covers the browser, independent installation, and any publication decision.
