# Architecture and public API

`MnemoCore` is the public facade in `mnemoai.core`. It delegates to the existing configurable session-memory engine and preserves historical implementations. The core stores source-linked spans, metadata, compact vector representations, a keyword index, states and events in SQLite. Active search ranks source windows. If observable signals trigger fallback, a bounded keyword search finds dormant candidates and the local encoder regenerates their vectors from retained text.

## API

- `MnemoCore(active_bytes=..., total_bytes=..., admission='fifo', ...)` creates an in-memory engine. `admission` supports FIFO, LRU, LFU, probation and experimental adaptive admission. `decay`, `reinforcement`, `associations`, `compact_dormant`, `reversible`, `recovery`, `separate_strength` and `temporal` are explicit booleans; `archive_policy` accepts FIFO or strength-based deletion.
- `add(text, metadata=None)` returns a memory ID. Metadata must be a JSON-compatible dictionary and is stored within the SQLite budget.
- `search(query, limit=5)` returns a `SearchResponse` with source-window results, fallback reasons and regeneration timing. Results contain IDs, text, metadata and source spans. It does not generate a response or auto-confirm usefulness.
- `confirm_use(id)` acts only on a result of the latest search. It can reactivate dormant information and applies direct reinforcement only when enabled. `delete(id)` explicitly removes the memory; `inspect(id)`, `list_memories()`, `stats()` and `events()` expose state.
- `save(path)` atomically writes a complete SQLite snapshot. `MnemoCore.load(path)` restores it, including public configuration and mechanism switches. It is not autosave; call `save` after changes. Explicit delete compacts SQLite and the keyword index before later snapshots, but cannot remove copies already saved elsewhere or held by callers.

Operations that mutate the database take an in-memory rollback snapshot first. If a budget failure or other exception occurs, the prior database image is restored. This improves failure behavior but temporarily consumes additional RAM; the SQLite budget does not cover rollback images, model weights, temporary regenerated vectors or the raw input text. Instances are not thread-safe. If a process or machine fails before save, unsaved changes are lost.

By default, `LocalEncoder` loads the pinned CPU Sentence Transformer and chunks long input to the model's token limit. For deterministic tests or another model, supply an object with `embed(text)` and optionally `embed_chunks(text)`, along with a stable `encoder_id`. That ID is stored in the snapshot and must be supplied again with the same custom encoder on load. The application is responsible for ensuring that the ID actually represents compatible embedding behavior.

`mnemoai.bench.read_pairs(path)` and `summarize_retrieval(pairs)` read complete local paired benchmark checkpoints. The historical benchmark scripts require the external dataset and cached model; they are not run automatically when the library is installed.

The source-based retrieval design cannot guarantee a semantic match. The keyword gate can miss paraphrases, scoring is not calibrated confidence, and historical knowledge requires the lower-level explicit structured temporal API; no automatic fact extraction is provided. The experimental graph and decay mechanisms are not claims of neurological realism or empirical superiority.
