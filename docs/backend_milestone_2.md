# Backend Milestone 2

MnemoCore supports exact duplicate policies and operation receipts. These are independent controls. Duplicate policy answers whether a matching note should exist twice. An idempotency key identifies one action across retries.

## Python

```python
from mnemoai import MnemoCore

with MnemoCore(duplicate_policy="reuse", local_files_only=True) as memory:
    stored = memory.add_result(
        "My favorite drink is mango tea.",
        {"source": "conversation"},
        occurrence_id="profile-preference",
        idempotency_key="store-42",
    )
    response, search_receipt = memory.search_with_receipt("mango tea")
    # Do this only after the application knows that the retrieved note was useful.
    if stored.id in {result.id for result in response.results}:
        feedback = memory.confirm_use_result(
            stored.id,
            search_receipt=search_receipt,
            idempotency_key="use-42",
        )
```

- `allow` remains the default. A new action can create another copy. `reuse` returns `already_exists` and the existing ID. It skips encoding, admission, clock updates and lifecycle events. `reject` raises `DuplicateMemoryError` with the existing `memory_id`.
- Exact identity uses retained text, canonical JSON metadata, explicit `occurrence_id` and an explicit creation timestamp when supplied. JSON object key order is insignificant. Array order, case, Unicode characters and internal whitespace are significant. Python preserves outer whitespace. HTTP keeps its existing outer trim. The engine-generated time does not enter the identity. Python timestamps normalize to UTC and still obey the engine's monotonic clock for new writes. Use a date in metadata or a different occurrence ID for separate dated events. The occurrence ID is fingerprinted. Put it in metadata too if callers need to read it later.
- `add()` still returns an ID. `add_result()` adds a status and replay flag. `search()` still returns a `SearchResponse`. `search_with_receipt()` also returns the latest search token. `confirm_use()` still returns `None`, and `confirm_use_result()` returns `confirmed` or `already_confirmed`.
- Explicit feedback requires the current search token and a retained ID among the results actually returned after the output limit. Each ID is confirmed at most once per search. A subsequent search permits a new legitimate confirmation. A replay of an accepted keyed confirmation returns its recorded outcome even after a later search. Legacy tokenless confirmation uses the latest local search and is safe against repetition only within that search. Keyed confirmation always requires the token.
- Operation receipts are scoped to one live MnemoCore instance, operation kind and key. New accepted actions and explicit duplicate rejections retain their original result. Changed payloads under a used key raise `IdempotencyConflictError`. Validation, encoder, budget and transaction failures leave the key available for a retry. Deleted or evicted memories remain absent. A replay acknowledges the historical action using only the ID and status.
- A scope can hold 512 keyed outcomes across add and confirmation. At capacity, new keyed actions raise `ReceiptCapacityError` and existing keys remain replayable. Keys accept 1–128 ASCII letters, digits and `._:-`. Each ledger entry holds two 32-byte digests and a 64-character ID plus fixed status/operation and Python container overhead. The raw keys, source text and metadata are never stored in the ledger. Receipt RAM and the bounded rollback copy are outside SQLite. The optional duplicate index lives in SQLite and its pages count towards the total budget. An older snapshot without duplicate policy loads as `allow`.

## FastAPI

Create the session with `{"duplicate_policy":"reuse"}` to reuse exact duplicates. The default leaves existing clients on `allow`. Add accepts optional `occurrence_id` (at most 256 characters). Send `Idempotency-Key` to add and confirmed use. The response body for keyed success is a small receipt such as `{"id":"…","status":"created"}`. The original status/body returns on a replay, plus `Idempotency-Replayed: true`. A keyed receipt can be reconciled through the session read if a current record is needed. Unkeyed requests retain their successful response body shapes. Search sends a `Search-Receipt` response header. Echo the token as a header on feedback. Add and feedback expose `Operation-Status` on completed outcomes.

| Outcome | HTTP |
|---|---|
| Created | 201, `Operation-Status: created` |
| Reused | 200, `Operation-Status: already_exists` |
| Rejected duplicate | 409, `code: duplicate_rejected`, existing ID |
| Confirmed / already confirmed | 200, `Operation-Status: confirmed` / `already_confirmed` |
| Conflicting key / ledger full | 409, `idempotency_conflict` / `receipt_capacity` |
| Invalid input | 422, `invalid_input` |
| Storage constraint | 409 for a mutation, 422 for incompatible initial budgets, `storage_constraint` |
| Missing memory or invalid feedback | 404 `memory_not_found` or 409 `invalid_confirmation` |
| Encoder or transaction failure | 503 `encoder_failure` or 500 `transaction_failure` |

Errors include a readable `detail`. Validation errors retain the location/message/type list. The API runs on one worker and its synchronous engine calls do not yield between the key lookup, mutation, SQLite verification and publication of the receipt. The store's owner thread is responsible for all calls in direct Python use. Receipts and sessions are lost after reset or restart. There is no multi-worker receipt synchronization. Search, session management and read endpoints keep their previous workflow.

## Rollback and ownership

The public mutation boundary captures the full SQLite image and restores it on failure, including ordinary exceptions and caught interruptions. This covers text, provenance, metadata, vectors, FTS, policy counters and events. It also restores the simulation clock, regeneration counters, search eligibility and receipt state. This is necessary because the underlying engine can commit several steps and run VACUUM. After a failed rollback the store is quarantined. Successful public writes check metadata completeness and both configured budgets. Snapshot load checks required schema objects, integrity, foreign-key references, configuration, metadata coverage and budgets before returning a live store. Comprehensive schema versioning and power-loss recovery remain persistence work.

`AgentMemory.open` acquires a SQLite writer lock in a stable local sidecar before it reads the snapshot. It holds the lock until scope close. A concurrent writer gets `ScopeBusyError`. Lock state is released by the OS when the process exits. Direct adapter instances also lock the sidecar for writes and reject a stale snapshot fingerprint. Do not delete the sidecar while the scope can be open. Use a local filesystem with working SQLite locking and manage each scope through the adapter. Direct writes to the same snapshot outside the adapter bypass these protections. A failed agent snapshot replacement restores live state and leaves the previous image available. An external model callback can have its own side effects. The memory transaction cannot undo those effects.

## Studio follow-up

The Playground still uses the unkeyed legacy path. Keep a stable key per submit intent, including after a timeout. Create new Playground scopes with `reuse` when wiring the new UI contract. Treat the mutation receipt as confirmation, then refresh state and events independently. A failed refresh after a successful response should offer a read-only refresh, preserving the fact that storage succeeded. Echo the returned search token on feedback and distinguish `already_exists` from a new creation. Browser regression coverage and visual work remain separate. [Frontend functionality backlog](backend_frontend_backlog.md)

## Verification

Run the contract tests from the repository root after installing the local package and Studio backend requirements:

```bash
python -m pip install -e . -r studio/backend/requirements.txt
python -m unittest discover -s tests -p test_studio_api.py -v
HF_HUB_OFFLINE=1 MNEMOAI_REAL_MODEL_TEST=1 python -m unittest discover -s tests -v
```

The regression tests use a deterministic encoder and exercise FastAPI through ASGI without a browser or network socket. The cached-model test separately exercises Sentence Transformer retrieval. Historical benchmark artifacts were preserved.

The Milestone 2 run passed all 120 tests with the cached real model enabled. The baseline was 86. The new tests cover 19 direct core cases, 9 ASGI cases and 6 adapter cases. Independent API probes produced 201 then 200 under reuse, and 201/200/503/201 for keyed add, state read, injected events failure and same-key replay. Each probe ended with one retained record and one creation event. Compilation, nine-operation OpenAPI inspection and the offline wheel smoke passed. A fully isolated installation could not resolve NumPy from the package sources available in this environment. The wheel smoke used an isolated installation of MnemoAI with the existing environment's dependencies.
