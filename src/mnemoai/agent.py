"""Optional synchronous integration for application-owned agent memory."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
from pathlib import Path
import sqlite3
from typing import Callable

from .agent_context import ConversationTurn, FeedbackReceipt, MemoryCandidate, MemoryContext, MemoryScope
from .core import LocalEncoder, MnemoCore
from .operations import (
    EncoderError, IdempotencyConflictError, InvalidConfirmationError, ScopeBusyError, TransactionError,
    fingerprint, retry_slot,
)
from .sessions import SessionLimitError, SessionNotFoundError, SessionStore


_MAX_CANDIDATES = 16


@dataclass(frozen=True)
class _Session:
    store: SessionStore
    id: str
    encoder_options: dict = field(repr=False)


def _validate_context_bytes(value):
    if type(value) is not int or value < 2:
        raise ValueError('context_bytes must be an integer of at least 2')


@contextmanager
def _scope_lock(snapshot):
    """Hold a SQLite writer lock on a stable sidecar, separate from replacement."""
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(snapshot.with_suffix(snapshot.suffix + '.lock.db'), timeout=0)
    try:
        try:
            lock.execute('BEGIN IMMEDIATE')
        except sqlite3.OperationalError as exc:
            primary_code = exc.sqlite_errorcode & 0xff
            if primary_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise ScopeBusyError('This memory scope already has a writer') from exc
            raise
        yield
    finally:
        # Never unlink the sidecar: another owner could lock the old inode.
        lock.close()


def _snapshot_digest(path):
    try:
        return hashlib.sha256(path.read_bytes()).digest()
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class AgentRequest:
    """Untrusted source text is separate from the application's instructions."""
    message: str = field(repr=False)
    memories: tuple[tuple[str, str], ...] = field(repr=False)
    retrieval: MemoryContext | None = field(default=None, repr=False)

    def context_json(self) -> str:
        if self.retrieval is not None:
            return self.retrieval.context_json()
        return json.dumps([{'id': identity, 'text': text} for identity, text in self.memories],
                          ensure_ascii=False)


@dataclass(frozen=True, eq=False)
class AgentTurn:
    answer: str = field(repr=False)
    request: AgentRequest


class AgentMemory:
    """One writer for one trusted application scope. The caller owns authorization."""

    def __init__(self, memory: MnemoCore, snapshot: Path, *, select=None, context_bytes=6000,
                 _owns_scope=False, _session=None):
        _validate_context_bytes(context_bytes)
        if select is not None and not callable(select):
            raise ValueError('select must be callable')
        self.memory = memory
        self.snapshot = Path(snapshot).resolve() if _session is None else None
        self._owns_scope = _owns_scope
        self._session = _session
        self._closed = False
        # Direct construction may receive an already stale in-memory store.
        # For an existing destination, require the supplied image to match it.
        self._expected = None
        if self.snapshot is not None and not _owns_scope and self.snapshot.exists():
            self._expected = hashlib.sha256(memory.db.serialize()).digest()
        self.select = select
        self.context_bytes = context_bytes
        self._latest = None
        self._search_receipt = None
        self._writing = False
        self._confirmed: set[str] = set()

    @classmethod
    @contextmanager
    def open(cls, root, scope: str, *, select=None, context_bytes=6000, **memory_options):
        """Resume or create a scoped store and close it on exit.

        Scope comes from trusted application identity. Use one live owner per
        scope across threads/processes. Existing snapshots keep their budgets.
        """
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError('scope must identify an authenticated user or agent')
        digest = hashlib.sha256(scope.encode('utf-8')).hexdigest()
        snapshot = (Path(root) / (digest + '.sqlite')).resolve()
        with _scope_lock(snapshot):
            if snapshot.exists():
                restore = {key: value for key, value in memory_options.items()
                           if key in ('embedder', 'encoder_id', 'local_files_only')}
                memory = MnemoCore.load(snapshot, **restore)
            else:
                memory = MnemoCore(**memory_options)
            with memory:
                for key, value in memory_options.items():
                    if key not in memory.options and key not in ('embedder', 'local_files_only'):
                        raise TypeError('Unknown memory option: ' + key)
                    if key in memory.options and memory.options[key] != value:
                        raise ValueError('Snapshot conflicts with requested option: ' + key)
                yield cls(memory, snapshot, select=select, context_bytes=context_bytes,
                          _owns_scope=True)

    @classmethod
    @contextmanager
    def open_session(cls, store, scope=None, *, name=None, create=False, context_bytes=6000,
                     limit=5, ingestion='manual', turn_roles=('user',), turn_filter=None,
                     extractor=None, compact_history=None, **memory_options):
        """Open an existing durable session or create a named scope on explicit request.

        A string scope is an ID. A MemoryScope selects a name derived from the
        application's user and agent identities.
        """
        if not isinstance(store, SessionStore):
            raise TypeError('store must be a SessionStore')
        _validate_context_bytes(context_bytes)
        if (scope is None) == (name is None):
            raise ValueError('Supply a session ID, a MemoryScope or a name')
        if type(create) is not bool:
            raise ValueError('create must be boolean')
        if compact_history is not None and type(compact_history) is not bool:
            raise ValueError('compact_history must be boolean')
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError('limit must be between 1 and 5')
        if ingestion not in ('manual', 'turn', 'filtered', 'extracted'):
            raise ValueError('Unknown ingestion mode')
        if (ingestion == 'filtered') != (turn_filter is not None) or (
                ingestion == 'extracted') != (extractor is not None):
            raise ValueError('Provide the callback required by the selected ingestion mode')
        if (turn_filter is not None and not callable(turn_filter)
                or extractor is not None and not callable(extractor)):
            raise TypeError('Ingestion callbacks must be callable')
        roles = frozenset(turn_roles)
        if not roles or not roles <= {'user', 'assistant'}:
            raise ValueError('Select user or assistant turn roles')
        if isinstance(scope, MemoryScope):
            name, scope = scope.name, None
        if name is not None:
            if not isinstance(name, str) or not name.strip() or len(name) > 128:
                raise ValueError('Session name must be a nonblank string of up to 128 characters')
            name = name.strip()
            name.encode('utf-8')
            session_id = store.find(name)
        else:
            if create:
                raise ValueError('Creating a session requires a name or MemoryScope')
            session_id = scope if store.exists(scope) else None
        if session_id is None and not create:
            raise SessionNotFoundError('Session not found')

        options = dict(memory_options)
        if options.get('embedder') is None:
            try:
                model = LocalEncoder(local_files_only=options.get('local_files_only', False))
            except Exception as exc:
                raise EncoderError('Could not initialize the local embedding model') from exc
            if options.get('encoder_id') not in (None, model.identity):
                raise ValueError('Default encoder identity does not match')
            options.update(embedder=model, encoder_id=model.identity)
        encoder_options = {key: options[key] for key in ('embedder', 'encoder_id', 'local_files_only')
                           if key in options}
        if session_id is None:
            with MnemoCore(**options) as core:
                try:
                    session_id = store.create(core, name=name, compact_history=bool(compact_history))
                except SessionLimitError:
                    # Another process may have created this exact scope first.
                    session_id = store.find(name)
                    if session_id is None:
                        raise
        binding = _Session(store, session_id, encoder_options)
        adapter = cls(None, None, context_bytes=context_bytes, _session=binding)
        with adapter._durable_operation(write=False) as core:
            if compact_history is not None and compact_history != core._durable_compact_history:
                raise ValueError('Saved session conflicts with requested option: compact_history')
            for key, value in options.items():
                if key not in ('embedder', 'local_files_only') and (
                        key not in core.options or value != core.options[key]):
                    raise ValueError('Saved session conflicts with requested option: ' + key)
        adapter._limit = limit
        adapter._ingestion = ingestion
        adapter._turn_roles = roles
        adapter._turn_filter = turn_filter
        adapter._extractor = extractor
        try:
            yield adapter
        finally:
            adapter.close()

    @property
    def session_id(self):
        return self._session.id if self._session is not None else None

    def close(self):
        """Close this durable adapter handle. The saved session remains available."""
        if self._session is None:
            raise ValueError('Close a legacy adapter through its owning context')
        self._closed = True

    def _require_durable(self):
        if self._session is None:
            raise ValueError('Use AgentMemory.open_session for durable integration methods')
        if self._closed:
            raise TransactionError('Agent memory handle is closed')

    @contextmanager
    def _durable_operation(self, *, write=True):
        self._require_durable()
        if self._writing:
            raise ScopeBusyError('A memory operation is already running on this adapter')
        self._writing = True
        try:
            binding = self._session
            with binding.store.open(binding.id, write=write, **binding.encoder_options) as memory:
                yield memory
        finally:
            self._writing = False

    def retrieve(self, query, *, limit=None):
        """Return engine-ranked source data in a bounded context and a feedback receipt."""
        self._require_durable()
        limit = self._limit if limit is None else limit
        with self._durable_operation() as memory:
            response, token = memory.search_with_receipt(query, limit=limit)
            return MemoryContext.from_search(memory, response, token, self.session_id, self.context_bytes,
                                             limit=limit)

    def add(self, text, metadata=None, *, occurrence_id=None, timestamp=None, idempotency_key=None):
        """Store a caller-selected memory and return its committed operation receipt."""
        with self._durable_operation() as memory:
            return memory.add_result(text, metadata, occurrence_id=occurrence_id,
                                     timestamp=timestamp, idempotency_key=idempotency_key)

    @staticmethod
    def _candidate_key(slot, index):
        return 'agent:' + fingerprint((slot[1].hex(), index)).hex()

    def _skip_ingestion(self, slot):
        if slot is not None:
            with self._durable_operation(write=False) as memory:
                if retry_slot('add', self._candidate_key(slot, 0)) in memory._receipts:
                    raise IdempotencyConflictError('Idempotency key already used with a different ingestion batch')
        return ()

    def ingest(self, turn, *, idempotency_key=None):
        """Apply the opted-in turn policy and commit its candidates together."""
        self._require_durable()
        slot = retry_slot('agent-ingest', idempotency_key)
        if self._ingestion == 'manual':
            return self._skip_ingestion(slot)
        if not isinstance(turn, ConversationTurn) or not isinstance(turn.text, str) or not turn.text.strip():
            raise ValueError('Expected a conversation turn with nonempty text')
        if turn.role not in ('user', 'assistant'):
            raise ValueError('Turn role must be user or assistant')
        if turn.role not in self._turn_roles:
            return self._skip_ingestion(slot)
        if self._turn_filter is not None:
            selected = self._turn_filter(turn)
            if type(selected) is not bool:
                raise TypeError('Turn filter must return a bool')
            if not selected:
                return self._skip_ingestion(slot)
        if not isinstance(turn.metadata, dict):
            raise ValueError('Turn metadata must be a dictionary')
        timestamp = turn.timestamp
        if timestamp is not None and (not isinstance(timestamp, datetime)
                                      or timestamp.tzinfo is None or timestamp.utcoffset() is None):
            raise ValueError('Turn timestamp must be timezone-aware')
        origin = {'role': turn.role}
        for key, value in (('source', turn.source), ('turn_id', turn.turn_id),
                           ('timestamp', timestamp.astimezone(timezone.utc).isoformat() if timestamp else None)):
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError('Turn source fields must be nonblank strings')
                origin[key] = value
        if self._extractor is None:
            candidates = [MemoryCandidate(turn.text)]
        else:
            candidates = list(islice(self._extractor(turn), _MAX_CANDIDATES + 1))
            if len(candidates) > _MAX_CANDIDATES:
                raise ValueError('Extractor returned more than 16 memory candidates')
        entries = []
        for item in candidates:
            if not isinstance(item, MemoryCandidate) or not isinstance(item.metadata, dict):
                raise TypeError('Extractor must return MemoryCandidate objects with dictionary metadata')
            if not isinstance(item.text, str) or not item.text.strip():
                raise ValueError('Memory candidates require nonempty text')
            metadata = {**turn.metadata, **item.metadata, 'conversation': origin}
            entries.append((item.text, metadata, item.occurrence_id if item.occurrence_id is not None else turn.turn_id))
        if not entries:
            return self._skip_ingestion(slot)
        # Bind every child receipt to the entire ordered application output.
        # A changed nonempty batch conflicts before it can add another note.
        with self._durable_operation() as memory:
            batch = fingerprint([(text, json.loads(memory._encode_metadata(meta)), occurrence)
                                 for text, meta, occurrence in entries]).hex() if slot else None
            return tuple(
                memory.add_result(
                    text, metadata, occurrence_id=occurrence, _receipt_context=batch,
                    idempotency_key=self._candidate_key(slot, index) if slot else None,
                )
                for index, (text, metadata, occurrence) in enumerate(entries)
            )

    def confirm(self, receipt, memory_id, *, idempotency_key=None):
        """Confirm useful context explicitly, including retries after reopening."""
        self._require_durable()
        if isinstance(receipt, MemoryContext):
            receipt = receipt.feedback
        if (not isinstance(receipt, FeedbackReceipt) or receipt.session_id != self.session_id
                or memory_id not in receipt.memory_ids):
            raise InvalidConfirmationError('Feedback must name a memory provided by this session')
        with self._durable_operation() as memory:
            return memory.confirm_use_result(memory_id, search_receipt=receipt.search_receipt,
                                             idempotency_key=idempotency_key)

    def delete(self, memory_id, *, expected_version=None, reversible=False):
        """Delete a memory by ID inside this scope and return its committed outcome."""
        with self._durable_operation() as memory:
            return memory.delete_result(memory_id, expected_version=expected_version, reversible=reversible)

    @contextmanager
    def _write(self):
        if self._writing:
            raise ScopeBusyError('A memory operation is already running on this adapter')
        self._writing = True
        try:
            owner = nullcontext() if self._owns_scope else _scope_lock(self.snapshot)
            with owner:
                if not self._owns_scope and _snapshot_digest(self.snapshot) != self._expected:
                    raise ScopeBusyError('Snapshot changed; reopen the memory scope')
                with self.memory._atomic():
                    yield
                    if not self._owns_scope:
                        expected = hashlib.sha256(self.memory.db.serialize()).digest()
                    self.memory.save(self.snapshot)
                if not self._owns_scope:
                    self._expected = expected
        finally:
            self._writing = False

    def ask(self, message: str, invoke: Callable[[AgentRequest], str], *, idempotency_key=None) -> AgentTurn:
        """Retrieve, invoke the host model, then optionally ingest the user turn."""
        if self._session is not None:
            context = self.retrieve(message)
            request = AgentRequest(message, tuple((hit['id'], hit['text']) for hit in context.as_data()), context)
            answer = invoke(request)
            if not isinstance(answer, str):
                raise TypeError('Model callback must return text')
            self.ingest(ConversationTurn(message), idempotency_key=idempotency_key)
            return AgentTurn(answer, request)
        if idempotency_key is not None:
            raise ValueError('Turn idempotency requires AgentMemory.open_session')
        with self._write():
            response, receipt = self.memory.search_with_receipt(message)
            selected = []
            for window in response.results:
                candidate = AgentRequest(message, (*selected, (window.id, window.text)))
                if len(candidate.context_json().encode('utf-8')) <= self.context_bytes:
                    selected.append((window.id, window.text))
            request = AgentRequest(message, tuple(selected))
            answer = invoke(request)
            if not isinstance(answer, str):
                raise TypeError('Model callback must return text')
            durable = self.select(message, answer) if self.select is not None else None
            if durable is not None:
                self.memory.add(durable, {'source': 'agent-selection'})
        self._confirmed.clear()
        self._search_receipt = receipt
        self._latest = AgentTurn(answer, request)
        return self._latest

    def confirm_use(self, turn: AgentTurn, identity: str) -> None:
        """Confirm an actually forwarded source from the latest successful turn."""
        if self._session is not None:
            if not isinstance(turn, AgentTurn):
                raise InvalidConfirmationError('Expected a retrieved agent turn')
            self.confirm(turn.request.retrieval, identity)
            return
        if not isinstance(turn, AgentTurn) or turn is not self._latest:
            raise ValueError('Feedback must name a source provided on the latest turn')
        if not any(identity == key for key, _ in turn.request.memories):
            raise ValueError('Feedback must name a source provided on the latest turn')
        if identity not in self._confirmed:
            with self._write():
                self.memory.confirm_use(identity, search_receipt=self._search_receipt)
            self._confirmed.add(identity)
