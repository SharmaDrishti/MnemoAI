# MnemoAI

**MnemoAI — Resource-Efficient Reversible Long-Term Memory for AI Agents** is an experimental local Python memory library. It keeps source-linked text in SQLite, can move memories out of the active search set without deleting their text, and can regenerate embeddings when dormant memories are recovered. Memory events make these decisions inspectable.

MnemoAI is not a language model and does not generate answers. Biologically inspired decay, reinforcement and adaptive admission are experimental options; the project does not claim they outperform conventional memory management.

## Install

Python **3.10 or newer** is declared. The current local verification was performed on macOS Apple Silicon with Python 3.14.2; CI is configured for Python 3.11 and 3.12 but has not yet been run on GitHub. A working SQLite build with FTS5 is required.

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

## Local agent integration

```bash
python examples/local_memory_agent.py --demo
```

This working example uses the real local embedding model for memory retrieval and a small rule-based agent to select store or search actions. It is not an LLM. Add `--allow-download` on first use if the model is not cached. Without `--demo`, it runs interactively.

## MnemoBench and evidence

MnemoBench's paired-checkpoint helpers are available in `mnemoai.bench`. The research scripts and historical reports are kept separately; the dataset, split manifests, cache and per-question results are not included in the package. See [the release validation](docs/release_validation.md) and [historical research README](docs/README_research_history.md).

In the fixed 13-history development comparison, compact dormant storage lowered mean stored embedding bytes from **425,811 to 238,732** (43.9% less), retained **15.77 versus 10.31** dormant sessions on average, and had **208 versus 279** permanent-deletion events. Evidence-session **retention increased from 79.2% to 91.7%**, while evidence-session **retrieval remained 79.2%** in both conditions among 12 eligible questions. Marked-turn partial retrieval was **74.0% versus 72.4%**; these measures describe source evidence and are not answer accuracy. Mean total SQLite size increased from **1.508 MB to 1.549 MB** as the compact condition retained more material. Mean search time rose from **11.2 ms to 105.2 ms**, excluding the approximately 12.0 ms shared query-embedding mean. These exploratory results come from a small, previously used development sample and are not a held-out result or a guarantee for other workloads. The 98 held-out questions remain untouched.

## MnemoStudio

MnemoStudio is a future visualization interface. The library exposes events, but no frontend is included.

## Tests

```bash
python -m unittest discover -s tests -v
# Optional real cached-model smoke test:
MNEMOAI_REAL_MODEL_TEST=1 HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```

MnemoAI is available under the [MIT License](LICENSE), copyright 2026 Drishti Sharma. See also [third-party terms](docs/third_party_terms.md).
