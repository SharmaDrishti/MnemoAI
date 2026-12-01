"""Local FastAPI adapter for the MnemoCore public API."""
import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from mnemoai import (
    BudgetError, DuplicateMemoryError, EncoderError, IdempotencyConflictError,
    HistoryUnavailableError, InvalidConfirmationError, MnemoCore, ReceiptCapacityError,
    ScopeBusyError, StateVersionError, TransactionError, UpdateUnavailableError,
)
from mnemoai.core import LocalEncoder
from mnemoai.sessions import (
    SessionLimitError, SessionNotFoundError, SessionRecoveryError, SessionStore, SessionVersionError,
)


REPORTS = Path(__file__).resolve().parents[2] / "reports"
MAX_SESSIONS = 8
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Budget = Annotated[int, Field(strict=True, gt=0, le=32_000_000)]
RetryKey = Annotated[str | None, Header(alias="Idempotency-Key")]
SearchReceipt = Annotated[str | None, Header(alias="Search-Receipt")]
ExpectedVersion = Annotated[str, Header(alias="If-State-Version")]


def error(status, code, detail):
    return JSONResponse(status_code=status, content={"code": code, "detail": detail})


def operation_reply(response, outcome):
    response.headers["Operation-Status"] = outcome.status
    if outcome.replayed:
        response.headers["Idempotency-Replayed"] = "true"
    return {"id": outcome.id, "status": outcome.status}


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionOptions(RequestBody):
    active_bytes: Budget = 250_000
    total_bytes: Budget = 1_600_000
    admission: Literal["fifo", "lru", "lfu", "probation", "adaptive"] = "fifo"
    archive_policy: Literal["fifo", "strength"] = "fifo"
    compact_dormant: bool = False
    decay: bool = False
    reinforcement: bool = False
    reversible: bool = True
    recovery: bool = True
    duplicate_policy: Literal["allow", "reuse", "reject"] = "allow"
    history_max_operations: Annotated[int, Field(strict=True, ge=0, le=512)] = 0
    history_bytes: Annotated[int, Field(strict=True, ge=0, le=32_000_000)] = 0
    compact_history: Annotated[bool, Field(strict=True)] = False
    persistent: Annotated[bool | None, Field(strict=True)] = None
    name: Annotated[str | None, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] = None


class MemoryInput(RequestBody):
    text: Text
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    occurrence_id: Annotated[str | None, Field(max_length=256)] = None


class MemoryUpdate(RequestBody):
    metadata: dict[str, JsonValue]


class SearchInput(RequestBody):
    query: Text
    limit: Annotated[int, Field(strict=True, ge=1, le=5)] = 5


def create_app(*, encoder_factory=LocalEncoder, session_dir=None) -> FastAPI:
    # Engine calls and durable transaction publication run on the same thread.
    saved = SessionStore(session_dir) if session_dir is not None else None
    sessions: dict[str, MnemoCore] = {}
    encoder = None

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal encoder
        try:
            yield
        finally:
            for engine in sessions.values():
                engine.close()
            sessions.clear()
            encoder = None

    app = FastAPI(title="MnemoStudio API", version="0.1.0", lifespan=lifespan)
    prefix = "/api/v1"

    @app.exception_handler(RequestValidationError)
    async def invalid_body(_request: Request, exc: RequestValidationError):
        detail = [{key: item[key] for key in ("loc", "msg", "type")} for item in exc.errors()]
        return error(422, "invalid_input", detail)

    @app.exception_handler(DuplicateMemoryError)
    async def rejected_duplicate(_request: Request, exc: DuplicateMemoryError):
        headers = {"Operation-Status": "duplicate_rejected"}
        if exc.replayed:
            headers["Idempotency-Replayed"] = "true"
        return JSONResponse(status_code=409, headers=headers, content={
            "code": "duplicate_rejected", "detail": str(exc), "id": exc.memory_id,
        })

    @app.exception_handler(IdempotencyConflictError)
    async def key_conflict(_request: Request, exc: IdempotencyConflictError):
        return error(409, "idempotency_conflict", str(exc))

    @app.exception_handler(InvalidConfirmationError)
    async def invalid_confirmation(_request: Request, exc: InvalidConfirmationError):
        return error(409, "invalid_confirmation", str(exc))

    @app.exception_handler(BudgetError)
    async def storage_limit(_request: Request, exc: BudgetError):
        return error(409, "storage_constraint", str(exc))

    @app.exception_handler(ReceiptCapacityError)
    async def receipt_limit(_request: Request, exc: ReceiptCapacityError):
        return error(409, "receipt_capacity", str(exc))

    def history_conflict(request, code, detail):
        with session(request.path_params["session_id"]) as engine:
            status = engine.history_status()
        return JSONResponse(status_code=409, headers={"State-Version": status.state_version}, content={
            "code": code, "detail": detail, "state_version": status.state_version,
            "can_undo": status.can_undo, "can_redo": status.can_redo,
        })

    @app.exception_handler(StateVersionError)
    async def stale_version(request: Request, exc: StateVersionError):
        return history_conflict(request, "stale_state_version", str(exc))

    @app.exception_handler(HistoryUnavailableError)
    async def unavailable_history(request: Request, exc: HistoryUnavailableError):
        return history_conflict(request, exc.code, str(exc))

    @app.exception_handler(UpdateUnavailableError)
    async def unavailable_update(_request: Request, exc: UpdateUnavailableError):
        return error(409, "update_unavailable", str(exc))

    @app.exception_handler(ValueError)
    async def invalid_value(_request: Request, exc: ValueError):
        return error(422, "invalid_input", str(exc))

    @app.exception_handler(EncoderError)
    async def encoding_failure(_request: Request, _exc: EncoderError):
        return error(503, "encoder_failure", "Could not encode text with the configured model")

    @app.exception_handler(TransactionError)
    @app.exception_handler(sqlite3.Error)
    @app.exception_handler(RuntimeError)
    async def transaction_failure(_request: Request, _exc):
        return error(500, "transaction_failure", "The memory operation could not be completed safely")

    @app.exception_handler(SessionVersionError)
    async def unsupported_session(_request: Request, _exc):
        return error(409, "session_version_unsupported", "The saved registry uses an unsupported format")

    @app.exception_handler(SessionRecoveryError)
    async def failed_recovery(_request: Request, _exc):
        return error(500, "session_recovery_failed", "Saved session could not be opened or committed safely")

    @app.exception_handler(SessionLimitError)
    async def limit_reached(_request: Request, exc):
        return error(409, "session_limit", str(exc))

    @app.exception_handler(ScopeBusyError)
    async def writer_busy(_request: Request, _exc):
        return error(409, "session_busy", "Another process is writing to the local registry")

    @app.exception_handler(SessionNotFoundError)
    async def missing_session(_request: Request, _exc):
        return error(404, "session_not_found", "Session not found")

    def get_encoder():
        nonlocal encoder
        if encoder is None:
            try:
                encoder = encoder_factory()
            except (OSError, RuntimeError) as exc:
                raise EncoderError("Could not load the local embedding model") from exc
        return encoder

    @contextmanager
    def session(session_id: str, *, write=False):
        if session_id in sessions:
            yield sessions[session_id]
        elif saved is not None and saved.exists(session_id):
            model = get_encoder()
            with saved.open(session_id, embedder=model, encoder_id=model.identity, write=write) as engine:
                yield engine
        else:
            raise SessionNotFoundError('Session not found')

    def view(engine: MnemoCore) -> dict:
        return {
            "options": engine.options,
            "memories": engine.list_memories(),
            "stats": engine.stats(),
        }

    def with_version(response, engine, body):
        response.headers["State-Version"] = engine.state_version
        return body

    @app.get(f"{prefix}/health")
    async def health():
        return {"status": "ok", "model_loaded": encoder is not None}

    @app.get(f"{prefix}/sessions")
    async def list_sessions():
        return saved.inventory() if saved is not None else {
            "sessions": [], "registry_bytes": 0, "registry_byte_limit": 0,
            "journal_bytes": 0, "managed_backup_bytes": 0,
        }

    @app.post(f"{prefix}/sessions", status_code=201)
    async def create_session(options: SessionOptions, response: Response):
        persistent = saved is not None if options.persistent is None else options.persistent
        if persistent and saved is None:
            return error(409, "persistence_disabled", "Configure a local session directory first")
        if options.name is not None and not persistent:
            return error(422, "invalid_input", "A named session requires persistence")
        if options.compact_history and not persistent:
            return error(422, "invalid_input", "Smaller undo history requires a saved session")
        if not persistent and len(sessions) >= MAX_SESSIONS:
            raise HTTPException(409, "Close an existing session before creating another")
        if bool(options.history_max_operations) != bool(options.history_bytes):
            return error(422, "invalid_input", "Set both history limits or leave both zero")
        if options.active_bytes > options.total_bytes:
            return error(422, "invalid_input", "Active budget must not exceed the total budget")
        model = get_encoder()
        try:
            engine = MnemoCore(**options.model_dump(exclude={"persistent", "name", "compact_history"}),
                               embedder=model, encoder_id=model.identity)
        except BudgetError as exc:
            return error(422, "storage_constraint", str(exc))
        except ValueError as exc:
            return error(422, "invalid_input", str(exc))
        if persistent:
            with engine:
                body = view(engine)
                session_id = saved.create(engine, name=options.name, compact_history=options.compact_history)
            if options.compact_history:
                body["compact_history"] = True
            response.headers["State-Version"] = f"{session_id}:0"
            return {"session_id": session_id, **body}
        session_id = uuid4().hex
        sessions[session_id] = engine
        return with_version(response, engine, {"session_id": session_id, **view(engine)})

    @app.get(f"{prefix}/sessions/{{session_id}}")
    async def session_state(session_id: str, response: Response, include_history: bool = False):
        with session(session_id) as engine:
            body = {"session_id": session_id, **view(engine)}
            if include_history:
                body.update(persistent=session_id not in sessions, history=asdict(engine.history_status()))
                if getattr(engine, "_durable_compact_history", False):
                    body["compact_history"] = True
            return with_version(response, engine, body)

    @app.post(f"{prefix}/sessions/{{session_id}}/close", status_code=204)
    async def close_session(session_id: str):
        if session_id in sessions:
            sessions.pop(session_id).close()
        elif saved is None or not saved.exists(session_id):
            raise SessionNotFoundError('Session not found')
        # Saved scopes release their SQLite handle at the end of each action.
        return Response(status_code=204)

    @app.delete(f"{prefix}/sessions/{{session_id}}", status_code=204)
    async def delete_session(session_id: str):
        if session_id in sessions:
            sessions.pop(session_id).close()
        elif saved is None or not saved.delete(session_id):
            raise SessionNotFoundError('Session not found')
        return Response(status_code=204)

    @app.post(f"{prefix}/sessions/{{session_id}}/memories", status_code=201)
    async def add_memory(session_id: str, body: MemoryInput, response: Response,
                         idempotency_key: RetryKey = None):
        with session(session_id, write=True) as engine:
            outcome = engine.add_result(body.text, body.metadata, occurrence_id=body.occurrence_id,
                                        idempotency_key=idempotency_key)
            response.status_code = 201 if outcome.status == "created" else 200
            receipt = operation_reply(response, outcome)
            if idempotency_key is not None:
                return with_version(response, engine, receipt)
            return with_version(response, engine, engine.inspect(outcome.id))

    @app.post(f"{prefix}/sessions/{{session_id}}/search")
    async def search(session_id: str, body: SearchInput, response: Response):
        with session(session_id, write=True) as engine:
            result, receipt = engine.search_with_receipt(body.query, limit=body.limit)
            response.headers["Search-Receipt"] = receipt
            return with_version(response, engine, asdict(result))

    @app.post(f"{prefix}/sessions/{{session_id}}/memories/{{memory_id}}/confirm-use")
    async def confirm_use(session_id: str, memory_id: str, response: Response,
                          idempotency_key: RetryKey = None, search_receipt: SearchReceipt = None):
        with session(session_id, write=True) as engine:
            try:
                outcome = engine.confirm_use_result(memory_id, search_receipt=search_receipt,
                                                    idempotency_key=idempotency_key)
            except KeyError:
                return error(404, "memory_not_found", "Memory not found")
            receipt = operation_reply(response, outcome)
            if idempotency_key is not None:
                return with_version(response, engine, receipt)
            try:
                memory = engine.inspect(memory_id)
            except KeyError:
                # Confirmation can itself trigger budget enforcement and deletion.
                memory = None
            return with_version(response, engine, {"memory": memory, "stats": engine.stats()})

    @app.get(f"{prefix}/sessions/{{session_id}}/events")
    async def events(session_id: str, response: Response):
        with session(session_id) as engine:
            return with_version(response, engine, {"events": engine.events()})

    @app.get(f"{prefix}/sessions/{{session_id}}/memories")
    async def list_memories(session_id: str, response: Response):
        with session(session_id) as engine:
            return with_version(response, engine, {"memories": engine.list_memories()})

    @app.get(f"{prefix}/sessions/{{session_id}}/memories/{{memory_id}}")
    async def inspect_memory(session_id: str, memory_id: str, response: Response):
        with session(session_id) as engine:
            try:
                item = engine.inspect(memory_id)
            except KeyError:
                return error(404, "memory_not_found", "Memory not found")
            return with_version(response, engine, item)

    @app.patch(f"{prefix}/sessions/{{session_id}}/memories/{{memory_id}}")
    async def update_memory(session_id: str, memory_id: str, body: MemoryUpdate,
                            response: Response, expected_version: ExpectedVersion):
        with session(session_id, write=True) as engine:
            try:
                result = engine.update(memory_id, metadata=body.metadata, expected_version=expected_version)
            except KeyError:
                return error(404, "memory_not_found", "Memory not found")
            return with_version(response, engine, asdict(result))

    @app.delete(f"{prefix}/sessions/{{session_id}}/memories/{{memory_id}}")
    async def delete_memory(session_id: str, memory_id: str, response: Response,
                            expected_version: ExpectedVersion, reversible: bool = False):
        with session(session_id, write=True) as engine:
            try:
                result = engine.delete_result(memory_id, reversible=reversible, expected_version=expected_version)
            except KeyError:
                return error(404, "memory_not_found", "Memory not found")
            return with_version(response, engine, asdict(result))

    @app.get(f"{prefix}/sessions/{{session_id}}/history")
    async def history(session_id: str, response: Response):
        with session(session_id) as engine:
            return with_version(response, engine, {**asdict(engine.history_status()),
                                                   "actions": [asdict(item) for item in engine.history_events()]})

    @app.post(f"{prefix}/sessions/{{session_id}}/history/undo")
    async def undo(session_id: str, response: Response, expected_version: ExpectedVersion):
        with session(session_id, write=True) as engine:
            return with_version(response, engine, asdict(engine.undo(expected_version=expected_version)))

    @app.post(f"{prefix}/sessions/{{session_id}}/history/redo")
    async def redo(session_id: str, response: Response, expected_version: ExpectedVersion):
        with session(session_id, write=True) as engine:
            return with_version(response, engine, asdict(engine.redo(expected_version=expected_version)))

    @app.get(f"{prefix}/benchmarks/compact-dormant")
    async def compact_dormant_benchmark():
        try:
            return json.loads((REPORTS / "release_validation_summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "The saved benchmark summary is unavailable") from exc

    return app


app = create_app(session_dir=os.environ.get("MNEMOAI_SESSION_DIR") or None)
