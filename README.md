# MnemoAI

**MnemoAI is resource-aware, recoverable memory infrastructure for AI agents.** Set an active embedding budget and a total SQLite budget, preserve source-linked text as records go dormant, and regenerate their embeddings when the engine recovers them. MnemoCore provides local embedding generation, configurable admission and archive policies, inspectable lifecycle events, snapshots, and a reusable Python API.

Biologically inspired decay, reinforcement, adaptive admission and automatic importance scoring remain experimental. Automatic importance scoring improved some fictional workloads and tied oldest-first on source recall in a short LongMemEval-S development check. [Retention trace](reports/retention_miss_trace.json)

## Install

Python **3.11 or newer** is required. The package metadata now matches MnemoCore’s existing dependency on SQLite serialization and deserialization, which Python added in 3.11. Use a build with FTS5 and both snapshot methods. The current local verification used Apple Silicon and Python 3.14.2. CI is configured for Python 3.11 and 3.12. [Python sqlite3 documentation](https://docs.python.org/3.11/library/sqlite3.html#sqlite3.Connection.serialize)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The default free CPU model is `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its first use can download model files; subsequent runs can use the local cache. No paid API, account or GPU is required. Use `local_files_only=True` to prevent model downloads once the model is cached.

## Quick start: MnemoCore

```python
from mnemoai import MnemoCore

with MnemoCore(active_bytes=250_000, total_bytes=1_600_000) as memory:
    identity = memory.add('I prefer mango tea.', {'source': 'conversation'})
    response = memory.search('What drink do I like?')
    for result in response.results:
        print(result.text, result.metadata, result.source_spans)

    # Confirm only after your application observes that the result was useful.
    if any(result.id == identity for result in response.results):
        memory.confirm_use(identity)
    print(memory.inspect(identity))
    print(memory.stats())
    memory.save('memory.sqlite')

with MnemoCore.load('memory.sqlite', local_files_only=True) as memory:
    print(memory.search('mango tea').results)
```

`save()` writes an atomic SQLite snapshot; changes after the last save are not automatically persisted. Use `memory.delete(id)` for explicit deletion, `memory.list_memories()` for inspection and `memory.events()` for recorded decisions. A search returns stored source windows, not a generated answer or calibrated confidence. A useful-result confirmation may reactivate a dormant memory; direct reinforcement is disabled by default and can be enabled with `reinforcement=True`.

Set `admission='fifo'`, `'lru'`, `'lfu'`, `'probation'` or `'adaptive'`. Adaptive admission, decay and association reinforcement are experimental and do not have a demonstrated retrieval advantage. `total_bytes` covers the whole SQLite image, including retained text, indexes, metadata and events. `active_bytes` limits a **logical count of active embedding and memory-ID bytes**; it is not a cap on all active text or RAM. Model weights, temporary tensors and snapshot-writing memory are outside the database budget. Dormant keyword recovery can miss paraphrases; regeneration costs CPU time. If an operation cannot fit, `BudgetError` is raised and the public API restores the prior in-memory state.

For custom embeddings, pass an object with `embed(text)` and optionally `embed_chunks(text)`, plus a stable `encoder_id`. Supply the same encoder and identity to `MnemoCore.load`. See [architecture and API notes](docs/architecture.md) for examples and constraints.


Use `duplicate_policy="reuse"` to return the same ID for an exact match, or `"reject"` for an explicit duplicate error. Python defaults to `"allow"`. Use `add_result()` with an idempotency key to distinguish a new write, reuse and a replay. `search_with_receipt()` and `confirm_use_result()` support retry-safe feedback. See the [Python and HTTP operation contracts](docs/backend_milestone_2.md).

Opt-in history supports undo and redo for memory mutations, metadata edits and reversible deletion. See the [memory management and history contract](docs/backend_milestone_3.md).

## Local agent integration

```bash
python examples/local_memory_agent.py --demo
```

This working example uses the real local embedding model for memory retrieval and a small rule-based agent to select store or search actions. It is not an LLM. Add `--allow-download` on first use if the model is not cached. Without `--demo`, it runs interactively.

Use `AgentMemory.open_session()` to give an existing application scoped, durable memory without changing its model provider. It returns bounded, source-linked context and supports manual adds, opt-in turn ingestion, application filters and external extractors. Confirm useful recall explicitly. Each user/agent scope keeps its own budgets and retry receipts.

```bash
python examples/agent_minimal.py
python examples/agent_chatbot.py
python examples/agent_multisession.py
```

The examples use the cached local encoder. The chatbot defaults to a deterministic callback and can optionally use local Ollama. The [integration guide](docs/agent_integration.md) covers the public API, trust boundary, persistence, retry behavior and legacy adapter compatibility.

## Storage defaults

New scopes keep FP32 vectors by default (`compact_dormant=False`). The defaults are 250,000 active-index bytes and 1,600,000 live SQLite bytes. The active cap should fit the working set you need to search routinely. Start with at least 512 KiB of live SQLite space for workloads like the release short-note fixture. A 192 KiB cap can create a scope and store some data, but it did not hold the full fixture. Choose `compact_dormant=True` when dormant vector bytes matter and you can tolerate regeneration. Existing saved scopes keep their settings.

See the [release candidate report](docs/RELEASE_CANDIDATE.md) for matched retrieval, measured storage overhead and verification.

## MnemoBench and evidence

MnemoBench's paired-checkpoint helpers are available in `mnemoai.bench`. The research scripts and historical reports are kept separately; the dataset, split manifests, cache and per-question results are not included in the package. See [the release validation](docs/release_validation.md) and [historical research README](docs/README_research_history.md).

In the fixed 13-history development comparison, compact dormant storage lowered mean stored embedding bytes from **425,811 to 238,732** (43.9% less), retained **15.77 versus 10.31** dormant sessions on average, and had **208 versus 279** permanent-deletion events. Evidence-session **retention increased from 79.2% to 91.7%**, while evidence-session **retrieval remained 79.2%** in both conditions among 12 eligible questions. Marked-turn partial retrieval was **74.0% versus 72.4%**; these measures describe source evidence and are not answer accuracy. Mean total SQLite size increased from **1.508 MB to 1.549 MB** as the compact condition retained more material. Mean search time rose from **11.2 ms to 105.2 ms**, excluding the approximately 12.0 ms shared query-embedding mean. These exploratory results come from a small, previously used development sample and are not a held-out result or a guarantee for other workloads. The 98 held-out questions remain untouched. See the separate [retrieval engineering replay](docs/product_search_profile.md) and [expanded evaluation protocol](docs/product_evaluation_protocol.md).


For current engineering measurements and the optional in-process regeneration cache, see [retrieval performance](docs/backend_milestone_6.md). The [product qualification](docs/product_value_results.md) evaluates conventional SQLite alternatives and shows where they were more effective under the measured budgets. The [developer evaluation guide](docs/developer_evaluation.md) walks through adoption tasks for applications that need durable scopes, source inspection, and reversible changes.

## MnemoStudio

MnemoStudio is a local visual workbench with a guided demonstration, a live compact/noncompact comparison, and a developer sandbox. See the [local startup guide](studio/README.md).

Set `MNEMOAI_SESSION_DIR` to opt into saved Studio sessions. The Python `SessionStore` API uses the same atomic checkpoint with durable revisions, retry receipts and bounded undo/redo. New saved sessions can opt into smaller undo history in Studio or with `compact_history=True` in Python. See the [durable session guide](docs/backend_milestone_4.md).

## Tests

```bash
python -m unittest discover -s tests -v
# Optional real cached-model smoke test:
MNEMOAI_REAL_MODEL_TEST=1 HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```

MnemoAI is available under the [MIT License](LICENSE), copyright 2026 Drishti Sharma. See also [third-party terms](docs/third_party_terms.md).
