# Backend Milestone 4 — Durable sessions

## Enable it locally

Studio remains temporary unless a session directory is configured. From the repository root with the Studio backend requirements and MnemoAI installed:

```bash
MNEMOAI_SESSION_DIR="$PWD/data/studio_sessions" \
  python -m uvicorn studio.backend.main:app --host 127.0.0.1 --port 8000
```

The registry is `sessions.sqlite3` under that directory. SQLite may briefly create `sessions.sqlite3-journal` alongside it. New registry files and directories are created with restricted permissions. Protect existing directories, exports, and copies with local account permissions. Registry data is plaintext. Session IDs are local identifiers and provide no authorization for a public service.

With a registry configured, session creation defaults to durable. Set `"persistent": false` for an explicitly temporary, process-local scope. Saved sessions may have a unique display `name` of up to 128 characters. The registry accepts eight saved sessions. Each app retains its existing independent cap of eight temporary sessions. Saved sessions have no time-based expiration. Temporary sessions disappear on process restart.

## Python

```python
from mnemoai import MnemoCore, SessionStore
from mnemoai.core import LocalEncoder

encoder = LocalEncoder(local_files_only=True)
options = {"embedder": encoder, "encoder_id": encoder.identity}
saved = SessionStore("data/studio_sessions")

# Create once. Keep the returned ID for subsequent runs.
with MnemoCore(history_max_operations=8, history_bytes=8_000_000, **options) as memory:
    session_id = saved.create(memory, name="Notebook")

with saved.open(session_id, **options) as memory:
    receipt = memory.add_result("I like mango tea.", idempotency_key="add-note-1")
# A normal context exit commits before you acknowledge the response.

with SessionStore("data/studio_sessions").open(session_id, **options) as memory:
    assert memory.add_result("I like mango tea.", idempotency_key="add-note-1").replayed
    memory.undo()
```

Use `open(..., write=False)` for inspection. Mutations made in that context fail at exit. On successful exit from a write context the state is durable. An exception before commit discards the provisional state. A terminal keyed duplicate rejection can commit its receipt when no other state mutation occurred, then surface the duplicate error. A fresh `create(memory)` copies the current core image to a new identity and starts new receipt and undo histories. The existing `MnemoCore.save/load` raw snapshot contract remains available.

Pass `compact_history=True` to `SessionStore.create` to use less disk space for undo history in a new saved scope. `AgentMemory.open_session(create=True, compact_history=True, ...)` supports the same option. The scope remembers this choice when it reopens. Undo depth and the configured history budget still use the full size of the restored images.

## Studio API workflow

All paths below are under `/api/v1`.

1. `POST /sessions` with, for example, `{"name":"Notebook","history_max_operations":8,"history_bytes":8000000}`. Save its `session_id` and the `State-Version` header.
2. `POST /sessions/{id}/memories` with `{"text":"I like mango tea."}` and an `Idempotency-Key`. If the response is lost, repeat the same key and body in the same scope.
3. `GET /sessions` lists saved IDs and storage usage, including after restart. `GET /sessions/{id}` automatically opens and validates that saved session. Use `GET /sessions/{id}/history` for history and control audit.
4. `POST /sessions/{id}/search` returns the search receipt used by confirmed-use requests. Metadata updates, memory deletion, undo and redo take the latest `If-State-Version`. A stale revision receives `409 stale_state_version`.
5. `POST /sessions/{id}/close` releases a temporary scope. Saved handles are already released after each request, so this verifies existence and keeps the session. `DELETE /sessions/{id}` removes the saved scope and its recoverable history and receipts. Deleting or recreating a session never reuses its ID. Unknown or deleted IDs return `404 session_not_found`.

The existing sixteen operations retain their routes and successful response shapes. Configuration is saved at creation and immutable within that scope. Create another scope to use different budgets or an encoder configuration. The API automatically checkpoints successful state-changing requests. No separate HTTP save step is needed.

Set `"compact_history": true` when creating a saved session to opt in. The saved-session inventory and the state response with `include_history=true` show `compact_history` when enabled. `history_image_bytes` in inventory measures stored bytes. `history_bytes` in history status continues to measure the full undo budget charge.

## Commit, retries and revisions

One standard SQLite transaction stores the current MnemoCore image, clock and counters, search eligibility, timeline frames, control audit, revision and retry receipts. Database changes close and commit before FastAPI returns a response. A synchronous write scope starts with `BEGIN IMMEDIATE` and opens the latest stored state. This serializes writers across processes. Different scopes remain isolated and can make progress in succession. A writer can receive `409 session_busy` after SQLite's bounded lock wait. A process exit releases its SQLite lock.

Keyed **add and confirmed use** replay their original outcomes across restart, including terminal keyed duplicate rejections. Duplicate reuse with a new key persists the reuse receipt. Keys are scoped by saved session and operation. Changed payloads conflict. Only digests and historical outcomes are stored. A replay does not restore deleted text or resurrect an undone mutation. The receipt ledger holds 512 outcomes per scope for the scope's lifetime. At capacity, new keyed actions fail closed. Previously accepted keys remain replayable. Deleting a scope retires its entire ledger. Temporary sessions keep the Milestone 2 process-local behavior.

Searches, including bookkeeping mutations, checkpoint state before returning. The latest feedback token survives restart and remains subject to the existing confirmation and undo rules. Search and session creation do not have keyed replay contracts. Guarded update, erasure, undo and redo can be reconciled after a lost response by reading the current version and state. Repeating a stale guard cannot apply the operation twice. The scope generation equals the saved session ID. Its revision and undo cursor are committed together and recovered unchanged. A restart never resets an existing saved scope's current revision.

## History and resource accounting

Configured history is durable, including the current undo/redo cursor. Undo and redo restore stored images without re-encoding. Normal frame pruning obeys the existing byte and operation caps. An ordinary mutation whose frame cannot fit clears incompatible history and reports `too_large`. A reversible deletion that cannot fit rolls back. Restored effective lifecycle events and separate control-audit entries preserve their distinct meanings.

| Storage class | Limit and measurement |
|---|---|
| Active index | Existing `active_bytes` limit and `active_index_bytes` statistic. This includes vector and ID bytes, with actual stored embedding bytes also reported separately. |
| Live SQLite image | Existing `total_bytes` limit, up to 32,000,000 per saved scope. |
| History | Existing separate `history_bytes` and operation cap, up to 32,000,000 charged bytes and 512 frames per scope. The registry can store the history as full images or changed blocks. |
| Checkpoint metadata and receipts | Up to 262,144 serialized bytes per scope, including the 512-receipt limit. Inventory reports JSON receipt bytes and count, total metadata bytes, live image bytes and stored history bytes. |
| SQLite registry overhead | The registry file has a separate 522,485,760-byte page-count ceiling. Auto-vacuum reclaims freed pages. Inventory reports actual registry page bytes. |
| Transient durability | SQLite's rollback journal may contain pre-write pages plus SQLite headers and bookkeeping. It is measured separately and can approach the old registry size. It is outside the committed registry ceiling and per-scope limits. Leave disk space for it. Readers and writers can also hold temporary in-memory copies and model tensors. |
| Backups | Automatic managed backups use zero bytes. Explicit exports and offline copies are owner-managed. They may retain deleted data and are outside these limits. |

A fictional two-add check measured 76 active-index bytes, 12 stored embedding bytes, 159,744 live SQLite bytes, 638,976 raw history-image bytes, 1,438 metadata bytes including 439 receipt bytes, and an 819,200-byte registry file. The journal was zero after commit and measured 172,880 and 492,992 bytes just before the two commits. The model and held-out research data were outside this check.

## Recovery and compatibility

The registry schema stays at version 1. Standard scopes use checkpoint version 1, and opted-in scopes use checkpoint version 2. This reader opens both versions in the same registry. Older releases can open standard scopes and report opted-in scopes as unsupported. A new registry can import a compatible legacy raw MnemoCore export by loading it with `MnemoCore.load` and calling `SessionStore.create`. Temporary Studio sessions have no durable image to migrate. Unknown formats return `409 session_version_unsupported`. Corrupt or incompatible saved data returns `500 session_recovery_failed`. The original registry is kept for diagnosis. The service never substitutes a fresh scope during failed restoration.

Recovery validates the registry schema, checksums, session/revision identity, encoder identity, embedding shape and relevant dimensions, inner schema and index definitions, FTS record coverage, SQLite integrity, public metadata, foreign keys, configuration and budgets. It also validates bounded receipts, counters, history checkpoints and frame continuity. A deliberately edited local file is outside the trust boundary. No arbitrary-code deserialization or imported hooks are used.

SQLite runs with rollback journaling, `synchronous=EXTRA` and full sync requested where supported. The subprocess tests kill workers before commit and after commit before the HTTP result reaches the client. This verifies process-crash recovery on the test filesystem. Hardware power-loss behavior depends on the OS, filesystem and storage honoring SQLite's sync requests. Physical power interruption was not tested.

For corrupt state, stop writers and preserve the database and any journal together. Start diagnosis on a copy. For an offline backup, stop backend writers, let SQLite complete recovery, and copy the clean registry into a protected directory. Open that copy separately and validate it before importing the recovered core into a fresh scope. Replacing an active registry with an older copy can revive stale versions and discard newer receipts. The default backend does not do this. An empty registry left by interrupted first-time initialization is reported as a recovery error. An operator can archive it and configure a fresh directory after verifying it contained no acknowledged sessions.

## Verification

All 161 tests passed, including the existing 145 and 16 new persistence checks. Seven run FastAPI workflows in independent subprocesses. The remaining nine cover storage, fault injection, validation and the cached real-model round trip. Compilation, OpenAPI inspection, repository whitespace checks, wheel build and an installed-wheel API smoke passed. Full clean dependency resolution remained unavailable because the package sources supplied no NumPy distribution.
