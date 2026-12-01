# Backend Milestone 3

MnemoCore adds metadata updates, scoped record deletion and a bounded undo/redo timeline. Existing source text, retrieval, admission and compaction logic remain in the engine. The new timeline is opt-in.

## Python API

```python
from mnemoai import MnemoCore

with MnemoCore(history_max_operations=8, history_bytes=8_000_000) as memory:
    identity = memory.add("My favorite drink is mango tea.", {"source": "chat"})
    edit = memory.update(identity, metadata={"source": "profile"})
    removed = memory.delete_result(identity, reversible=True,
                                   expected_version=edit.state_version)
    undone = memory.undo(expected_version=removed.state_version)
    assert memory.inspect(identity)["metadata"] == {"source": "profile"}
    redone = memory.redo(expected_version=undone.state_version)
    assert redone.transition == "delete"
```

- `inspect(id)` and `list_memories()` read retained records. `stats()` reports live engine storage and counts. `events()` reports the effective engine event log. Existing add, search and feedback signatures retain their return shapes.
- `update(id, metadata=...)` replaces the JSON metadata of a retained memory. The original source, ID, timestamps, offsets and embedding remain intact. Identical metadata in a different key order is a no-op. Under `reuse` or `reject`, an update that would collide with a different retained memory raises `DuplicateMemoryError`. Text edits can be represented by adding a new occurrence. Metadata updates can trigger normal total-budget eviction. If the target cannot remain stored, the whole update fails and rolls back.
- `delete(id)` retains its `None` return. `delete_result(id)` returns the action, affected IDs, current version and undo/redo flags. Both raise `KeyError` for a missing target. By default they remove the live record, reclaim its index entries and unreferenced embeddings, and discard both history stacks. This is irreversible within the live scope. Explicit `reversible=True` removes the same live material and captures the transition in memory. If a reversible deletion cannot fit in history it fails without modifying the store.
- `history_status()` exposes availability, counts, byte usage, configured limits and the current scope version. `history_events()` exposes the bounded control audit. Python update, delete, undo and redo accept `expected_version`. Direct Python calls must be serialized on the owner thread and can omit it for synchronous use.

The optional SQLite duplicate index stores occurrence context for new records so metadata edits can recompute the original identity. Those index pages and the context count towards the live SQLite limit. A Milestone 2 snapshot with a hash-only index keeps its deduplication behavior. If a legacy identity's context can be inferred by checking its hash without a custom occurrence ID, the edit can proceed. Otherwise it raises `UpdateUnavailableError` without modifying the record. Upgrading the column schema is part of the next qualifying write and its transaction.

## What can be undone

| Operation | Behavior |
|---|---|
| Add a new record | Restores the previous records, metadata, embeddings, lifecycle state and events, including prior memories evicted by that add. |
| Metadata update | Restores the original metadata and duplicate index, along with any budget side effects. |
| Explicit reversible deletion | Restores the deleted record and its indexes, metadata, vector state and events. |
| Confirm useful recall | Restores admission and recall counters, reinforcement, reactivation, compaction and other affected records. |
| Search that changes SQLite | Restores the prior engine state. Recovery events, decay and search timestamp writes can make a search the latest history frame. A search that writes no SQLite state creates no frame. |
| Live erasure, session close, snapshot save or load | Outside the undo timeline. Erasure clears both stacks. Closing or reloading ends the previous timeline. |

Each frame stores before and after images of SQLite and the affected engine runtime counters. Undo restores the before image. Redo restores the same after image, including original IDs, without re-encoding or re-running external actions. A new recorded mutation clears redo. Failed actions, exact reuse, unchanged metadata and idempotent replays leave the timeline alone.

The restored `events()` log is the effective lifecycle history of the selected state. For example, undoing a creation removes its creation event from that view. Undo, redo and live erasure appear in a separate bounded control audit rather than as invented memory lifecycle events. It contains operation names, the underlying transition, scope version and wall-clock time. The effective timeline still uses the engine clock.

Undo and redo expire the current search token and confirmation eligibility. Perform a new search before new feedback. Accepted Milestone 2 idempotency receipts stay outside the undoable timeline. The original key replays its original result even if the change was undone or its target was deleted. The receipt carries the historical effect and the HTTP header reports the current scope version. A fresh key represents a distinct action.

## Resource accounting and deletion limits

Both history limits default to zero. Set both to positive integers to enable it. The Studio API allows at most 512 frames and 32,000,000 history bytes per session. The operation cap counts the undo and redo stacks together.

- The live SQLite image remains under `total_bytes`. The active index retains its independent limit. History consumes a separate, explicit RAM allowance. The history status reports `sqlite_bytes`, `history_bytes`, their sum and both ceilings.
- The history charge is the exact raw length of each retained before/after image plus 256 bytes per frame, 64 bytes plus the ID length per affected memory ID, and 128 bytes per control audit entry. The control audit reserves room for up to the lesser of 32 entries or one per 1,024 configured history bytes. Object and allocator overhead can differ from these accounting charges.
- If a new frame fits, the oldest undo frames are pruned to remain within both caps. If a single ordinary mutation cannot fit, it still commits, clears incompatible history and reports `too_large`. A reversible deletion that cannot be tracked returns `history_capacity` and rolls back. A frame within the cap can still be pruned by a later action.
- Undo history creates no files. SQLite temporary storage is configured for memory. An ordinary transaction may transiently hold rollback, new or verification images, each at most one committed live image once validated. An underlying tentative write can exceed the live budget while eviction or rollback runs. SQLite allocator memory, model tensors, rollback buffers and the independently bounded retry ledger are outside the committed-byte totals. `save(path)` explicitly writes one temporary image beside the destination before replacement. The old destination and temporary image can coexist. Exported files consume caller-managed disk space, and history frames are excluded from exports.
- Reversible deletion retains a copy in RAM history. Live erasure clears both stacks and compacts the current SQLite image. It cannot erase prior exports, application copies, backups, allocator remnants or filesystem remnants. A hard delete addresses a currently retained ID. An ID only present in history can be restored before hard deletion, or the live scope can be closed to discard its history. Treat budget evictions in a history-enabled scope as potentially recoverable until the frame expires.

## FastAPI contracts

Paths below are relative to `/api/v1/sessions/{session_id}`. All nine existing operations remain. Session creation accepts the opt-in history options. Session state, add, search, feedback and lifecycle-event responses expose `State-Version` in a response header.

| Method and path | Result |
|---|---|
| `GET /memories` | Retained records in insertion order. |
| `GET /memories/{memory_id}` | One retained record, or `404 memory_not_found`. |
| `PATCH /memories/{memory_id}` | Replace metadata via `{"metadata":{...}}`. |
| `DELETE /memories/{memory_id}` | Live erasure by default. Pass `?reversible=true` for a history-backed delete. |
| `GET /history` | Status, version, limits, committed byte accounting and control audit. |
| `POST /history/undo` | Restore the preceding recorded state. |
| `POST /history/redo` | Restore the following recorded state. |

The four new mutation routes require `If-State-Version` with the most recent value from the same session. An action response includes `operation`, `transition`, `affected_memory_ids`, `state_version`, `can_undo`, `can_redo` and `history_status`. Affected IDs include the requested target and IDs from lifecycle events created by the transition. Search frames with only timestamp writes can have an empty affected-ID list. A stale or foreign version yields `409 stale_state_version`. Unavailable history yields `409` with `history_disabled`, `history_capacity`, `nothing_to_undo` or `nothing_to_redo`. Those conflicts include the current version and availability flags. Missing version headers and invalid request fields return `422`.

Scope versions are opaque live-generation tokens with an independently increasing revision. Undo and redo move the history cursor and still increase the revision. One worker executes each SQLite operation synchronously on its owner thread. Competing new requests based on the same version can apply it only once. Existing unguarded writers are serialized too. When a response to undo or redo is lost, read current history and state to reconcile. Retrying the same version cannot move the cursor a second time.

For future Studio controls, read `GET /history` for button availability. Submit the matching version, then refresh records, stats and effective events. Use `State-Version` to detect reads spanning different revisions. On stale conflicts, refresh and let the user choose the intended action from the current state. Show when a mutation exceeded history capacity and make the difference between reversible delete and live erasure explicit.

## Persistence boundary and Milestone 4

Snapshot exports contain the current state and history configuration. In-memory frames, audit entries, live versions, search tokens and operation receipts end on close or restart. A loaded snapshot gets a fresh generation. Stale versions from a prior generation fail. Milestone 4 should atomically persist committed SQLite state, a scope generation/revision and durable retry receipts with verified format and encoder identity. The first recovery path can start with empty history, as scoped in the roadmap. If history persistence is later enabled, version the frame envelope and validate each image's schema, byte charge, timeline continuity and erasure policy before publishing it. Recovery must reconcile writer ownership and durably acknowledged mutations.

## Verification

The 120-test baseline passed before changes. The final suite passed 145 tests with the cached real model enabled, including 18 new core/history checks and seven new ASGI checks. The full run also reran all nine earlier ASGI checks and the cross-process adapter ownership tests.

A functional storage-pressure check used a 230,000-byte live SQLite limit and 1,000,000-byte history limit. SQLite measured 217,088 bytes before the evicting add, 229,376 after it, 217,088 after undo and 229,376 after redo. Final history charge was 824,448 bytes and combined charge was 1,053,824 bytes of the 1,230,000-byte combined ceiling. The tests compare complete SQLite images, source indexes, events and engine state before and after the history transitions.

The OpenAPI inventory retained all nine earlier operations and added seven. Compilation and whitespace checks passed. The package wheel built and passed a new-environment API smoke using previously installed dependencies. The fully isolated dependency installation could not resolve NumPy from the available package sources.
