"""Public local memory API. No network service or paid API is required."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import sqlite3
import tempfile
import uuid

import numpy as np

from .configuration import ConfigurableMemory, stable_config
from .embeddings import MODEL_REVISION, SentenceTransformerEmbedder
from .history import Checkpoint, Frame, HistoryStatus, MutationResult, Timeline
from .operations import (
    BudgetError, DuplicateMemoryError, EncoderError, IdempotencyConflictError,
    HistoryUnavailableError, InvalidConfirmationError, OperationResult, ReceiptCapacityError,
    StateVersionError, TransactionError, UpdateUnavailableError,
    fingerprint, retry_slot,
)
from .stage_a_units import make_units


RECEIPT_LIMIT = 512
_TRANSIENT_ENGINE_FIELDS = (
    'now', '_pending', 'regeneration_count', 'regeneration_seconds',
    'regeneration_peak_bytes', 'regeneration_candidate_bytes',
)


class LocalEncoder:
    """CPU Sentence Transformer with token-aware, non-overlapping chunking."""
    identity = 'sentence-transformers/all-MiniLM-L6-v2@' + MODEL_REVISION

    def __init__(self, *, local_files_only=False):
        self._embedder = SentenceTransformerEmbedder(local_files_only=local_files_only)
        self.model = self._embedder.model
        dimensions = getattr(self.model, 'get_embedding_dimension', None)
        self.dimension = (dimensions or self.model.get_sentence_embedding_dimension)()

    def embed(self, text):
        return self._embedder.embed(text)

    def embed_chunks(self, text):
        tokenizer = self.model.tokenizer
        maximum = self.model.max_seq_length
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        size = maximum - tokenizer.num_special_tokens_to_add(pair=False)
        if size <= 0:
            raise ValueError('Invalid embedding model token limit')
        def safe(ids):
            piece = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if len(tokenizer.encode(piece, add_special_tokens=True, truncation=False)) <= maximum:
                return [piece]
            if len(ids) < 2:
                raise ValueError('Cannot fit token window')
            mid = len(ids) // 2
            return safe(ids[:mid]) + safe(ids[mid:])
        pieces = [piece for i in range(0, len(tokens), size) for piece in safe(tokens[i:i + size])] or ['']
        return self.model.encode(pieces, batch_size=32, convert_to_numpy=True, show_progress_bar=False).tolist()


@dataclass(frozen=True)
class MemoryResult:
    id: str
    text: str
    metadata: dict
    source_spans: list


@dataclass(frozen=True)
class SearchResponse:
    results: list
    fallback: bool
    fallback_reasons: list
    regeneration_count: int
    regeneration_seconds: float


class MnemoCore:
    """Configurable local memory backed by a complete SQLite snapshot.

    Changes live in memory until save() is called. Methods are not thread-safe.
    Supply an embedder with ``embed(text)`` and optionally ``embed_chunks(text)``.
    """
    def __init__(self, *, active_bytes=250_000, total_bytes=1_600_000,
                 admission='fifo', compact_dormant=False, decay=False,
                 reinforcement=False, associations=False, temporal=True,
                 reversible=True, recovery=True, separate_strength=True,
                 archive_policy='fifo', embedder=None, encoder_id=None,
                 local_files_only=False, duplicate_policy='allow',
                 history_max_operations=0, history_bytes=0, regeneration_cache_bytes=0):
        for name,value in (('active_bytes',active_bytes),('total_bytes',total_bytes)):
            if isinstance(value,bool) or not isinstance(value,int) or value<=0:
                raise ValueError(name+' must be a positive integer')
        for name, value in (('history_max_operations', history_max_operations), ('history_bytes', history_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(name + ' must be a nonnegative integer')
        if type(regeneration_cache_bytes) is not int or not 0 <= regeneration_cache_bytes <= 4_194_304:
            raise ValueError('regeneration_cache_bytes must be an integer between 0 and 4194304')
        if bool(history_max_operations) != bool(history_bytes):
            raise ValueError('Set both history_max_operations and history_bytes, or leave both zero')
        if duplicate_policy not in ('allow', 'reuse', 'reject'):
            raise ValueError('Unknown duplicate policy')
        if admission not in ('fifo','lru','lfu','probation','adaptive'):
            raise ValueError('Unknown admission policy')
        if archive_policy not in ('fifo','strength'):
            raise ValueError('Unknown archive policy')
        for name, value in [('compact_dormant', compact_dormant), ('decay', decay),
                            ('reinforcement', reinforcement), ('associations', associations),
                            ('temporal', temporal), ('reversible', reversible),
                            ('recovery', recovery), ('separate_strength', separate_strength)]:
            if not isinstance(value, bool):
                raise ValueError(name + ' must be boolean')
        if embedder is None:
            if encoder_id not in (None, LocalEncoder.identity):
                raise ValueError('Default encoder identity does not match')
            embedder = LocalEncoder(local_files_only=local_files_only)
            encoder_id = LocalEncoder.identity
        elif not isinstance(encoder_id, str) or not encoder_id.strip():
            raise ValueError('A stable encoder_id is required for a custom embedder')
        if not callable(getattr(embedder, 'embed', None)):
            raise ValueError('Embedder must provide embed(text)')
        self.embedder = embedder
        self._receipts = {}
        self._generation = uuid.uuid4().hex
        self._timeline = Timeline(history_max_operations, history_bytes)
        self._latest_search = None
        self._confirmed = frozenset()
        self._closed = False
        self._quarantined = False
        self.options = dict(active_bytes=active_bytes, total_bytes=total_bytes, admission=admission,
                            compact_dormant=compact_dormant, decay=decay, reinforcement=reinforcement,
                            associations=associations, temporal=temporal, reversible=reversible,
                            recovery=recovery, separate_strength=separate_strength,
                            archive_policy=archive_policy, encoder_id=encoder_id, duplicate_policy=duplicate_policy,
                            history_max_operations=history_max_operations, history_bytes=history_bytes)
        config = stable_config(active_bytes=active_bytes, total_bytes=total_bytes, admission=admission,
            compact_dormant=compact_dormant, adaptive_decay=decay, reinforcement=reinforcement,
            associative_enabled=associations, temporal_enabled=temporal)
        try:
            self._engine = ConfigurableMemory.create(config, self._embed_chunks, reversible=reversible,
                recovery=recovery, separate_strength=separate_strength, archive_policy=archive_policy)
        except BudgetError as exc:
            raise BudgetError('Total budget cannot fit the memory schema. Start with at least 524288 bytes for short-note workloads.') from exc
        self._engine.configure_regeneration_cache(regeneration_cache_bytes)
        self.db = self._engine.db
        self.db.execute('PRAGMA temp_store=MEMORY')
        self.db.execute('CREATE TABLE api_metadata (memory_id TEXT PRIMARY KEY REFERENCES units(memory_id) ON DELETE CASCADE, metadata TEXT NOT NULL)')
        if duplicate_policy != 'allow':
            self.db.execute("""CREATE TABLE api_identity (
                memory_id TEXT PRIMARY KEY REFERENCES api_metadata(memory_id) ON DELETE CASCADE,
                digest BLOB UNIQUE NOT NULL, context TEXT
            )""")
        self.db.execute("INSERT INTO settings VALUES ('public_config',?)", (json.dumps(self.options, sort_keys=True),))
        self.db.commit()
        if self._engine.sizes()['total_sqlite_bytes'] > total_bytes:
            self.close()
            raise BudgetError('Total budget is too small for the memory schema. Start with at least 524288 bytes for short-note workloads.')

    @staticmethod
    def _encode(encode, text, dimensions):
        try:
            vectors = encode(text)
            array = np.asarray(vectors)
            if (array.ndim != dimensions or not array.size or array.dtype.kind not in 'fiu'
                    or not np.isfinite(array).all()):
                raise ValueError('Encoder produced invalid vectors')
            return vectors
        except Exception as exc:
            raise EncoderError('Could not encode text') from exc

    def _embed_text(self, text):
        return self._encode(self.embedder.embed, text, 1)

    def _embed_chunks(self, text):
        chunks = getattr(self.embedder, 'embed_chunks', None)
        if callable(chunks):
            return self._encode(chunks, text, 2)
        return [self._embed_text(text)]

    def _ensure_open(self):
        if self._quarantined:
            raise TransactionError('Store is unavailable because rollback failed')
        if self._closed:
            raise TransactionError('Store is closed')

    def _restore_operation(self, image):
        # Engine steps commit internally and may VACUUM. A savepoint cannot
        # restore those earlier commits, but the complete before-image can.
        self.db.rollback()
        self.db.deserialize(image)
        self.db.execute('PRAGMA foreign_keys=ON')
        if self.db.serialize() != image:
            raise TransactionError('Restored SQLite image did not match the original')

    def _checkpoint(self):
        engine_state = tuple(getattr(self._engine, name) for name in _TRANSIENT_ENGINE_FIELDS)
        last_event = self.db.execute('SELECT COALESCE(max(id), 0) FROM events').fetchone()[0]
        return Checkpoint(self.db.serialize(), engine_state, last_event)

    def _restore_checkpoint(self, checkpoint):
        self._restore_operation(checkpoint.image)
        for name, value in zip(_TRANSIENT_ENGINE_FIELDS, checkpoint.engine_state):
            setattr(self._engine, name, value)

    @contextmanager
    def _atomic(self):
        self._ensure_open()
        before = self._checkpoint()
        results = set(self._engine.last_result_ids)
        receipts = self._receipts.copy()
        search = self._latest_search, self._confirmed
        timeline = self._timeline
        try:
            yield before
        except BaseException:
            self._engine.clear_regeneration_cache()
            try:
                self._restore_checkpoint(before)
                self._engine.last_result_ids = results
                self._latest_search, self._confirmed = search
                self._receipts = receipts
                self._timeline = timeline
            except BaseException as rollback_failure:
                self._quarantined = True
                try:
                    self.close()
                except Exception:
                    pass
                raise TransactionError('Operation failed and rollback could not be verified') from rollback_failure
            raise

    @property
    def state_version(self):
        self._ensure_open()
        return f'{self._generation}:{self._timeline.revision}'

    def _check_version(self, expected_version):
        if expected_version is not None and expected_version != self.state_version:
            raise StateVersionError('The memory state changed. Refresh and retry with its current version.')

    def history_status(self):
        version = self.state_version
        history = self._timeline
        sqlite_bytes = self._engine.store.physical_bytes()
        sqlite_limit = self.options['total_bytes']
        history_bytes = history.size
        return HistoryStatus(version, bool(history.undo), bool(history.redo), len(history.undo), len(history.redo),
                             history_bytes, history.max_bytes, history.max_operations, len(history.audit),
                             history.last_change, sqlite_bytes, sqlite_limit,
                             sqlite_bytes + history_bytes, sqlite_limit + history.max_bytes)

    def history_events(self):
        self._ensure_open()
        return self._timeline.audit

    def _affected(self, before, ids):
        events = self.db.execute(
            'SELECT DISTINCT node_id FROM events WHERE id > ? AND node_id IS NOT NULL',
            (before.last_event,),
        )
        return tuple(sorted(set(ids).union(row[0] for row in events)))

    def _record_transition(self, operation, before, *ids, required=False):
        affected = self._affected(before, ids)
        if self._timeline.max_operations:
            after = self._checkpoint()
            if operation == 'search' and after.image == before.image:
                return affected
            frame = Frame(operation, affected, before, after)
        else:
            frame = None
        self._timeline = self._timeline.record(frame, required=required)
        return affected

    def _mutation_result(self, operation, transition, ids, *, status=None):
        timeline = self._timeline
        return MutationResult(operation, transition, ids, self.state_version, bool(timeline.undo),
                              bool(timeline.redo), status or timeline.last_change)

    def _clear_feedback(self):
        self._engine.clear_regeneration_cache()
        self._engine.last_result_ids.clear()
        self._latest_search = None
        self._confirmed = frozenset()

    def _commit_operation(self):
        if self.db.execute("""SELECT 1 FROM units u LEFT JOIN api_metadata m USING(memory_id)
                             WHERE m.memory_id IS NULL LIMIT 1""").fetchone():
            raise TransactionError('A retained memory is missing its public metadata')
        if (self._engine.store.physical_bytes() > self.options['total_bytes']
                or self._engine.active_index_bytes() > self.options['active_bytes']):
            raise BudgetError('The operation exceeds the configured memory budgets')
        self.db.commit()

    def _receipt(self, slot, payload):
        if slot is None:
            return None
        previous = self._receipts.get(slot)
        if previous is not None:
            expected, result = previous
            if payload != expected:
                raise IdempotencyConflictError('Idempotency key already used with a different payload')
            return replace(result, replayed=True)
        if len(self._receipts) >= RECEIPT_LIMIT:
            raise ReceiptCapacityError('This live scope has reached its retry receipt limit')
        return None

    def _record_receipt(self, slot, payload, result):
        if slot is not None:
            self._receipts[slot] = (payload, result)

    def add(self, text, metadata=None, *, timestamp=None, importance=None, occurrence_id=None,
            idempotency_key=None):
        """Store text and return its ID. Use add_result for outcome details."""
        return self.add_result(text, metadata, timestamp=timestamp, importance=importance,
                               occurrence_id=occurrence_id, idempotency_key=idempotency_key).id

    def add_result(self, text, metadata=None, *, timestamp=None, importance=None, occurrence_id=None,
                   idempotency_key=None, _receipt_context=None):
        """Store once per retry key, applying the configured exact duplicate policy."""
        self._ensure_open()
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Memory text must be a non-empty string')
        encoded = self._encode_metadata({} if metadata is None else metadata)
        if occurrence_id is not None and (not isinstance(occurrence_id, str) or not occurrence_id.strip()
                                           or len(occurrence_id) > 256):
            raise ValueError('occurrence_id must be a non-blank string of at most 256 characters')
        try:
            text.encode('utf-8')
            if occurrence_id is not None:
                occurrence_id.encode('utf-8')
        except UnicodeError as exc:
            raise ValueError('Text and occurrence ID must be valid UTF-8') from exc
        if timestamp is not None:
            if not isinstance(timestamp, datetime) or timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError('timestamp must be a timezone-aware datetime')
            timestamp = timestamp.astimezone(timezone.utc)
        if importance is not None:
            if not isinstance(importance, (int, float)) or not 0 <= importance <= 1:
                raise ValueError('Importance must be between zero and one')

        slot = retry_slot('add', idempotency_key)
        policy = self.options['duplicate_policy']
        identity = None
        context = occurrence_id, timestamp.isoformat() if timestamp is not None else None
        if slot is not None or policy != 'allow':
            identity = fingerprint((text, json.loads(encoded), *context))
        payload = None
        if slot is not None:
            fields = (identity.hex(), importance)
            if _receipt_context is not None:
                fields += (_receipt_context,)
            payload = fingerprint(fields)
        replay = self._receipt(slot, payload)
        if replay is not None:
            if replay.status == 'duplicate_rejected':
                raise DuplicateMemoryError(replay.id, replayed=True)
            return replay

        if policy != 'allow':
            row = self.db.execute('SELECT memory_id FROM api_identity WHERE digest=?', (identity,)).fetchone()
            if row is not None:
                status = 'duplicate_rejected' if policy == 'reject' else 'already_exists'
                result = OperationResult(row['memory_id'], status)
                self._record_receipt(slot, payload, result)
                if policy == 'reject':
                    raise DuplicateMemoryError(result.id)
                return result

        now = timestamp if timestamp is not None else datetime.now(timezone.utc)
        with self._atomic() as before:
            self._engine.clear_regeneration_cache()
            seq = self.db.execute('SELECT COALESCE(MAX(seq),-1)+1 FROM units').fetchone()[0]
            source_id = uuid.uuid4().hex
            turns = [{'role': 'user', 'content': text}]
            unit = make_units(source_id, source_id, seq, now.isoformat(), turns, 'session')[0]
            self._engine.add(seq, unit, self._embed_chunks(unit.payload), turns, now=now, importance=importance)
            self._require_retained_insertion(unit.memory_id)
            self.db.execute('INSERT INTO api_metadata VALUES (?,?)', (unit.memory_id, encoded))
            if policy != 'allow':
                self._ensure_identity_context()
                self.db.execute('INSERT INTO api_identity(memory_id,digest,context) VALUES (?,?,?)',
                                (unit.memory_id, identity, json.dumps(context)))
            self.db.commit()
            self._engine._enforce_total()
            self._require_retained_insertion(unit.memory_id)
            self._commit_operation()
            result = OperationResult(unit.memory_id, 'created')
            self._record_receipt(slot, payload, result)
            self._record_transition('add', before, unit.memory_id)
        return result

    @staticmethod
    def _encode_metadata(metadata):
        if not isinstance(metadata, dict):
            raise ValueError('metadata must be a dictionary')
        try:
            encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
            encoded.encode('utf-8')
        except (ValueError, TypeError, RecursionError) as exc:
            raise ValueError('Metadata must be valid UTF-8 and JSON') from exc
        return encoded

    def _ensure_identity_context(self):
        # Milestone 2 stored only the hash. Upgrade its schema on first write,
        # inside the same transaction and storage-budget checks as the write.
        if not any(row['name'] == 'context' for row in self.db.execute('PRAGMA table_info(api_identity)')):
            self.db.execute('ALTER TABLE api_identity ADD COLUMN context TEXT')

    def _require_retained_insertion(self, memory_id):
        if not self.db.execute('SELECT 1 FROM units WHERE memory_id=?', (memory_id,)).fetchone():
            raise BudgetError('The memory cannot fit within the configured budgets')

    def search(self, query, *, limit=5):
        response, _ = self.search_with_receipt(query, limit=limit)
        return response

    def search_with_receipt(self, query, *, limit=5):
        """Return (SearchResponse, receipt). Only the latest search is eligible for feedback."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Query must be a non-empty string')
        try:
            query.encode('utf-8')
        except UnicodeError as exc:
            raise ValueError('Query must be valid UTF-8') from exc
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
            raise ValueError('limit must be between 1 and 5')
        with self._atomic() as before:
            previous_changes = self.db.total_changes
            now = datetime.now(timezone.utc)
            if self._engine.now is not None and self._engine.now > now:
                now = self._engine.now
            self._engine.refresh(now)
            output = self._engine.search(query, self._embed_text(query))
            items = []
            for item in output['results']:
                identity = item['row']['memory_id']
                row = self.db.execute('SELECT metadata FROM api_metadata WHERE memory_id=?', (identity,)).fetchone()
                if row is None:
                    continue
                from .stage_a_correction import clipped_spans
                items.append(MemoryResult(identity, item['text'], json.loads(row['metadata']), clipped_spans(item)))
                if len(items) >= limit:
                    break
            response = SearchResponse(items, output['fallback'], output['fallback_reasons'],
                                      output.get('regeneration_count', 0), output.get('regeneration_seconds', 0.0))
            self._engine.last_result_ids = {item.id for item in items}
            self._latest_search = uuid.uuid4().hex
            self._confirmed = frozenset()
            self._commit_operation()
            receipt = self._latest_search
            if self.db.total_changes != previous_changes:
                self._record_transition('search', before)
        return response, receipt

    def confirm_use(self, memory_id, *, search_receipt=None, idempotency_key=None):
        """Apply feedback once per search and memory. Use confirm_use_result for status."""
        self.confirm_use_result(memory_id, search_receipt=search_receipt, idempotency_key=idempotency_key)

    def confirm_use_result(self, memory_id, *, search_receipt=None, idempotency_key=None):
        self._ensure_open()
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError('Memory ID must be a non-empty string')
        slot = retry_slot('confirm_use', idempotency_key)
        if slot is not None and search_receipt is None:
            raise InvalidConfirmationError('Keyed feedback requires a search receipt')
        if search_receipt is not None and (not isinstance(search_receipt, str) or len(search_receipt) != 32):
            raise InvalidConfirmationError('Invalid search receipt')
        payload = fingerprint((memory_id, search_receipt)) if slot is not None else None
        replay = self._receipt(slot, payload)
        if replay is not None:
            return replay
        if not self.db.execute('SELECT 1 FROM api_metadata WHERE memory_id=?', (memory_id,)).fetchone():
            raise KeyError(memory_id)
        if (self._latest_search is None or memory_id not in self._engine.last_result_ids
                or (search_receipt is not None and search_receipt != self._latest_search)):
            raise InvalidConfirmationError('Feedback must name a memory returned by the latest search')
        if memory_id in self._confirmed:
            result = OperationResult(memory_id, 'already_confirmed')
            self._record_receipt(slot, payload, result)
            return result
        with self._atomic() as before:
            self._engine.clear_regeneration_cache()
            self._engine.confirm_use(memory_id)
            self._confirmed = self._confirmed | {memory_id}
            self._commit_operation()
            result = OperationResult(memory_id, 'confirmed')
            self._record_receipt(slot, payload, result)
            self._record_transition('confirm_use', before, memory_id)
        return result

    def update(self, memory_id, *, metadata, expected_version=None):
        """Replace metadata while preserving verbatim source text, provenance and the ID."""
        self._ensure_open()
        self._check_version(expected_version)
        encoded = self._encode_metadata(metadata)
        current = self.inspect(memory_id)
        if fingerprint(json.loads(encoded)) == fingerprint(current['metadata']):
            return self._mutation_result('update', 'update', (), status='unchanged')
        with self._atomic() as before:
            if self.options['duplicate_policy'] != 'allow':
                self._update_duplicate_identity(memory_id, current, encoded)
            self.db.execute('UPDATE api_metadata SET metadata=? WHERE memory_id=?', (encoded, memory_id))
            self._engine._event('metadata_update', memory_id)
            self.db.commit()
            self._engine._enforce_total()
            self._require_retained_insertion(memory_id)
            self._clear_feedback()
            self._commit_operation()
            affected = self._record_transition('update', before, memory_id)
            return self._mutation_result('update', 'update', affected)

    def _update_duplicate_identity(self, memory_id, current, encoded):
        self._ensure_identity_context()
        row = self.db.execute('''SELECT i.digest,i.context,s.timestamp
            FROM api_identity i JOIN units u USING(memory_id) JOIN sessions s USING(session_key)
            WHERE i.memory_id=?''', (memory_id,)).fetchone()
        if row is None:
            raise TransactionError('Memory is missing its duplicate identity')
        if row['context'] is None:
            candidates = ((None, None), (None, row['timestamp']))
            context = next((item for item in candidates
                            if fingerprint((current['text'], current['metadata'], *item)) == row['digest']), None)
            if context is None:
                raise UpdateUnavailableError('Legacy memory is missing the occurrence context needed for this update')
        else:
            context = json.loads(row['context'])
        digest = fingerprint((current['text'], json.loads(encoded), *context))
        duplicate = self.db.execute('SELECT memory_id FROM api_identity WHERE digest=? AND memory_id!=?',
                                    (digest, memory_id)).fetchone()
        if duplicate is not None:
            raise DuplicateMemoryError(duplicate['memory_id'])
        self.db.execute('UPDATE api_identity SET digest=?,context=? WHERE memory_id=?',
                        (digest, json.dumps(context), memory_id))

    def delete(self, memory_id, *, reversible=False, expected_version=None):
        """Remove a memory. Use delete_result for the detailed outcome."""
        self.delete_result(memory_id, reversible=reversible, expected_version=expected_version)

    def delete_result(self, memory_id, *, reversible=False, expected_version=None):
        self._ensure_open()
        self._check_version(expected_version)
        if not isinstance(reversible, bool):
            raise ValueError('reversible must be boolean')
        if not self.db.execute('SELECT 1 FROM api_metadata WHERE memory_id=?', (memory_id,)).fetchone():
            raise KeyError(memory_id)
        if reversible and not self._timeline.max_operations:
            raise HistoryUnavailableError('history_disabled', 'Enable history to delete reversibly')
        with self._atomic() as before:
            self._engine.clear_regeneration_cache()
            self._engine.delete(memory_id)
            # Compact deleted rows and FTS tombstones out of the next snapshot.
            self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('optimize')")
            self.db.commit()
            self.db.execute('VACUUM')
            self._engine.last_result_ids.discard(memory_id)
            self._confirmed = self._confirmed - {memory_id}
            self._commit_operation()
            if reversible:
                affected = self._record_transition('delete', before, memory_id, required=True)
            else:
                affected = self._affected(before, (memory_id,))
                self._timeline = self._timeline.erase(self._generation, datetime.now(timezone.utc))
            return self._mutation_result('delete' if reversible else 'erase', 'delete', affected)

    def undo(self, *, expected_version=None):
        return self._move_history('undo', expected_version)

    def redo(self, *, expected_version=None):
        return self._move_history('redo', expected_version)

    def _move_history(self, direction, expected_version):
        self._ensure_open()
        self._check_version(expected_version)
        timeline, frame = self._timeline.move(direction, self._generation, datetime.now(timezone.utc))
        checkpoint = frame.before if direction == 'undo' else frame.after
        with self._atomic():
            self._restore_checkpoint(checkpoint)
            self._clear_feedback()
            self._commit_operation()
            self._timeline = timeline
            return self._mutation_result(direction, frame.operation, frame.ids)

    def inspect(self, memory_id):
        self._ensure_open()
        row=self.db.execute('''SELECT n.*,m.metadata FROM nodes n JOIN api_metadata m ON n.memory_id=m.memory_id
            WHERE n.node_id=? AND n.is_session=1''',(memory_id,)).fetchone()
        if row is None:raise KeyError(memory_id)
        spans=self.db.execute('''SELECT b.text FROM spans s JOIN blobs b ON b.digest=s.blob_key
            WHERE s.memory_id=? AND s.relation='target' ORDER BY s.position''',(memory_id,)).fetchall()
        return {'id':memory_id,'text':'\n'.join(r['text'] for r in spans),'metadata':json.loads(row['metadata']),
                'status':row['status'],'accessibility':row['accessibility'],'storage_strength':row['storage_strength'],
                'importance':row['importance'],'last_activation':row['last_activation'],'recalls':row['recalls']}

    def list_memories(self):
        self._ensure_open()
        ids=[r[0] for r in self.db.execute('SELECT memory_id FROM units ORDER BY seq')]
        return [self.inspect(identity) for identity in ids]

    def regeneration_cache_status(self):
        """Return the charged in-memory cache bytes and hits in the last search."""
        self._ensure_open()
        return self._engine.regeneration_cache_status()

    def stats(self):
        self._ensure_open()
        return self._engine.sizes()

    def events(self):
        self._ensure_open()
        return self._engine.events()

    def close(self):
        if not self._closed:
            self._engine.clear_regeneration_cache()
            self._engine.close()
            self._closed = True
            self._receipts.clear()
            self._timeline = Timeline(0, 0)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def save(self,path):
        """Atomically replace a snapshot. This does not enable autosave."""
        self._ensure_open()
        target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
        self.db.commit();image=self.db.serialize()
        name=None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.mnemo-',delete=False) as f:
                name=f.name;f.write(image);f.flush();os.fsync(f.fileno())
            os.replace(name,target)
        finally:
            if name and os.path.exists(name):os.unlink(name)

    @classmethod
    def load(cls, path, *, embedder=None, encoder_id=None, local_files_only=False,
             regeneration_cache_bytes=0):
        return cls._load_image(Path(path).read_bytes(), embedder=embedder, encoder_id=encoder_id,
                               local_files_only=local_files_only, regeneration_cache_bytes=regeneration_cache_bytes)

    @staticmethod
    @contextmanager
    def _image_connection(image):
        db = sqlite3.connect(':memory:')
        db.row_factory = sqlite3.Row
        try:
            db.deserialize(image)
            yield db
        finally:
            db.close()

    @staticmethod
    def _schema(db):
        return {(kind, name): re.sub(r'\s*([(),])\s*', r'\1', ' '.join(sql.split())) if sql else None
                for kind, name, sql in db.execute(
                    "SELECT type,name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'")}

    def _validate_image_db(self, db, *, strict=False):
        actual_schema = self._schema(db)
        if not self._snapshot_schema.keys() <= actual_schema.keys():
            raise ValueError('Snapshot is missing required schema')
        if strict:
            if actual_schema.keys() != self._snapshot_schema.keys():
                raise ValueError('Unexpected persistent memory schema')
            for key, expected in self._snapshot_schema.items():
                actual = actual_schema[key]
                legacy = key == ('table', 'api_identity') and actual == expected.replace(',context TEXT', '')
                if actual != expected and not legacy:
                    raise ValueError('Snapshot has incompatible schema fields or indexes')
        if db.execute('PRAGMA quick_check(1)').fetchone()[0] != 'ok':
            raise ValueError('Snapshot failed its integrity check')
        if db.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise ValueError('Snapshot contains invalid references')
        if db.execute("""SELECT 1 FROM units u LEFT JOIN api_metadata m USING(memory_id)
                         WHERE m.memory_id IS NULL LIMIT 1""").fetchone() is not None:
            raise ValueError('Snapshot has retained memories without public metadata')
        if self.options['duplicate_policy'] != 'allow' and db.execute("""
            SELECT 1 FROM api_metadata m LEFT JOIN api_identity i USING(memory_id)
            WHERE i.memory_id IS NULL LIMIT 1
        """).fetchone() is not None:
            raise ValueError('Snapshot has retained memories without duplicate identity')
        stored_config = dict(db.execute("SELECT key,value FROM settings WHERE key IN ('config','public_config')"))
        if json.loads(stored_config['config']) != self._snapshot_config:
            raise ValueError('Snapshot internal configuration does not match public configuration')
        public = json.loads(stored_config['public_config'])
        for key, default in (('duplicate_policy', 'allow'), ('history_max_operations', 0), ('history_bytes', 0)):
            public.setdefault(key, default)
        if public != self.options:
            raise ValueError('Snapshot public configuration does not match scope configuration')
        pages = db.execute('PRAGMA page_count').fetchone()[0] * db.execute('PRAGMA page_size').fetchone()[0]
        active = db.execute("""SELECT COALESCE(sum(length(e.value)+length(CAST(u.memory_id AS BLOB))),0)
            FROM units u JOIN embeddings e ON u.embedding_key=e.digest
            JOIN nodes n USING(memory_id) WHERE n.is_session=1 AND n.status='active'""").fetchone()[0]
        if pages > self.options['total_bytes'] or active > self.options['active_bytes']:
            raise BudgetError('Snapshot exceeds configured budgets')
        if strict:
            if db.execute("""SELECT 1 FROM units u LEFT JOIN nodes n
                             ON n.node_id=u.memory_id AND n.is_session=1
                             LEFT JOIN keyword_index k ON k.rowid=u.seq
                             WHERE n.node_id IS NULL OR k.rowid IS NULL LIMIT 1""").fetchone():
                raise ValueError('Snapshot contains unindexed records')
            if db.execute('SELECT count(*) FROM keyword_index').fetchone()[0] != db.execute(
                    'SELECT count(*) FROM units').fetchone()[0]:
                raise ValueError('Snapshot FTS index does not match its records')
            for (metadata,) in db.execute('SELECT metadata FROM api_metadata'):
                if not isinstance(json.loads(metadata), dict):
                    raise ValueError('Snapshot record metadata is invalid')

    @classmethod
    def _load_image(cls, image, *, embedder=None, encoder_id=None, local_files_only=False, strict=False,
                    regeneration_cache_bytes=0):
        try:
            with cls._image_connection(image) as probe:
                row = probe.execute("SELECT value FROM settings WHERE key='public_config'").fetchone()
                if row is None:
                    raise ValueError('Not a MnemoCore snapshot')
                options = json.loads(row['value'])
        except sqlite3.DatabaseError as exc:
            raise ValueError('Invalid MnemoCore snapshot') from exc
        if not isinstance(options, dict) or 'encoder_id' not in options:
            raise ValueError('Invalid snapshot public configuration')
        expected = options.pop('encoder_id')
        if encoder_id is not None and encoder_id != expected or embedder is not None and encoder_id != expected:
            raise ValueError('Encoder identity does not match snapshot')
        result = cls(**options, embedder=embedder, encoder_id=expected, local_files_only=local_files_only,
                     regeneration_cache_bytes=regeneration_cache_bytes)
        try:
            result._snapshot_schema = result._schema(result.db)
            result._snapshot_config = json.loads(result.db.execute(
                "SELECT value FROM settings WHERE key='config'").fetchone()[0])
            result.db.deserialize(image)
            result.db.execute('PRAGMA foreign_keys=ON')
            result._validate_image_db(result.db, strict=strict)
            row = result.db.execute('SELECT MAX(time) AS time FROM events').fetchone()
            result._engine.now = datetime.fromisoformat(row['time']) if row['time'] else None
            return result
        except sqlite3.DatabaseError as exc:
            result.close()
            raise ValueError('Invalid MnemoCore snapshot') from exc
        except BaseException:
            result.close()
            raise
