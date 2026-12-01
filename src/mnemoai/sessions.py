"""Local durable sessions backed by one standard SQLite transaction per action."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from .compact_history import COMPACT_HISTORY_VERSION, encode_compact_session, restore_compact_session
from .operations import BudgetError, DuplicateMemoryError, ScopeBusyError, TransactionError
from .session_codec import (
    FORMAT_VERSION, MAX_IMAGE_BYTES, MAX_METADATA_BYTES, UnsupportedCheckpointVersion,
    encode_session, json_bytes, restore_session, valid_hex,
)


_APP_ID = 0x4D4E4D34
_PAGE_SIZE = 4096
_MAX_SESSIONS = 8
_DATABASE_LIMIT = ((MAX_IMAGE_BYTES + MAX_METADATA_BYTES) * _MAX_SESSIONS + 8_388_608) // _PAGE_SIZE * _PAGE_SIZE
_SCHEMA = """CREATE TABLE sessions (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT UNIQUE,
    manifest BLOB NOT NULL,
    images BLOB NOT NULL,
    digest BLOB NOT NULL
)"""


class SessionRecoveryError(TransactionError):
    """Saved data could not be validated or opened safely."""


class SessionVersionError(SessionRecoveryError):
    """The saved session database uses an unsupported format."""


class SessionLimitError(ValueError):
    """The local registry has reached its session count or name limit."""


class SessionNotFoundError(KeyError):
    """No durable session has the requested identifier."""


class SessionStore:
    """A per-action scope over a durable registry on a local filesystem."""

    def __init__(self, directory, *, timeout=2.0):
        self.path = Path(directory).expanduser().resolve() / 'sessions.sqlite3'
        self.timeout = timeout
        self._verified = False

    def _connect(self):
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.path.is_symlink():
            raise SessionRecoveryError('The saved registry must be a local database file')
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            created = False
        else:
            os.close(descriptor)
            created = True
        db = sqlite3.connect(self.path, isolation_level=None, timeout=self.timeout)
        try:
            db.execute('PRAGMA trusted_schema=OFF')
            db.execute('PRAGMA synchronous=EXTRA')
            db.execute('PRAGMA fullfsync=ON')
            db.execute('PRAGMA temp_store=MEMORY')
            db.execute('PRAGMA secure_delete=ON')
            if created:
                db.execute(f'PRAGMA page_size={_PAGE_SIZE}')
                db.execute('PRAGMA auto_vacuum=FULL')
                db.execute('BEGIN IMMEDIATE')
                db.execute(_SCHEMA)
                db.execute(f'PRAGMA application_id={_APP_ID}')
                db.execute(f'PRAGMA user_version={FORMAT_VERSION}')
                db.commit()
            elif db.execute('PRAGMA application_id').fetchone()[0] == 0 and self.path.stat().st_size == 0:
                raise SessionRecoveryError('The saved registry is empty or initialization was interrupted')
            if (db.execute('PRAGMA application_id').fetchone()[0] != _APP_ID
                    or db.execute('PRAGMA user_version').fetchone()[0] != FORMAT_VERSION):
                raise SessionVersionError('Unsupported durable session registry version')
            if (db.execute('PRAGMA page_size').fetchone()[0] != _PAGE_SIZE
                    or db.execute('PRAGMA journal_mode').fetchone()[0] != 'delete'
                    or db.execute('PRAGMA auto_vacuum').fetchone()[0] != 1):
                raise SessionRecoveryError('Unexpected durable registry storage format')
            if db.execute(f'PRAGMA max_page_count={_DATABASE_LIMIT // _PAGE_SIZE}').fetchone()[0] != (
                    _DATABASE_LIMIT // _PAGE_SIZE):
                raise SessionRecoveryError('Durable registry exceeds its storage limit')
            return db
        except BaseException:
            db.close()
            raise

    @contextmanager
    def _transaction(self, *, write=False):
        db = None
        try:
            db = self._connect()
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            objects = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'").fetchall()
            if objects != [('table', 'sessions', _SCHEMA)]:
                raise SessionRecoveryError('Malformed durable session registry schema')
            if not self._verified:
                if db.execute('PRAGMA quick_check(1)').fetchone()[0] != 'ok':
                    raise SessionRecoveryError('Durable registry failed its integrity check')
                self._verified = True
            yield db
            if write:
                self._commit(db)
        except sqlite3.Error as exc:
            code = getattr(exc, 'sqlite_errorcode', 0) & 0xff
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise ScopeBusyError('Another process is writing to the local registry') from exc
            if code == sqlite3.SQLITE_FULL:
                raise BudgetError('The local registry or disk is full') from exc
            raise SessionRecoveryError('SQLite could not complete the saved session operation') from exc
        except OSError as exc:
            raise SessionRecoveryError('The saved session registry is unavailable') from exc
        finally:
            if db is not None:
                db.close()

    def _commit(self, db):
        db.commit()

    @staticmethod
    def _validate_id(session_id):
        if not valid_hex(session_id, 32):
            raise SessionNotFoundError('Session not found')

    @staticmethod
    def _digest(session_id, manifest):
        return hashlib.sha256(session_id.encode('ascii') + manifest).digest()

    def create(self, core, *, name=None, compact_history=False):
        """Commit the supplied core as a new saved session and return its identifier."""
        if type(compact_history) is not bool:
            raise ValueError('compact_history must be boolean')
        if name is not None:
            if not isinstance(name, str) or not name.strip() or len(name) > 128:
                raise ValueError('Session name must be a nonblank string of up to 128 characters')
            name = name.strip()
            name.encode('utf-8')
        session_id = uuid4().hex
        encode = encode_compact_session if compact_history else encode_session
        manifest, images = encode(core, new_generation=session_id)
        with self._transaction(write=True) as db:
            if db.execute('SELECT count(*) FROM sessions').fetchone()[0] >= _MAX_SESSIONS:
                raise SessionLimitError('Delete a saved session before creating another')
            if name is not None and db.execute('SELECT 1 FROM sessions WHERE name=?', (name,)).fetchone():
                raise SessionLimitError('A saved session already has that name')
            db.execute('INSERT INTO sessions VALUES (?,?,?,?,?)',
                       (session_id, name, manifest, images, self._digest(session_id, manifest)))
        return session_id

    def find(self, name):
        """Return the ID of a saved session with this name, or None."""
        with self._transaction() as db:
            row = db.execute('SELECT id FROM sessions WHERE name=?', (name,)).fetchone()
            return row[0] if row else None

    def exists(self, session_id):
        self._validate_id(session_id)
        with self._transaction() as db:
            return db.execute('SELECT 1 FROM sessions WHERE id=?', (session_id,)).fetchone() is not None

    def delete(self, session_id):
        """Remove the saved scope in one commit. A repeated deletion is a no-op."""
        self._validate_id(session_id)
        with self._transaction(write=True) as db:
            return bool(db.execute('DELETE FROM sessions WHERE id=?', (session_id,)).rowcount)

    def inventory(self):
        with self._transaction() as db:
            rows = db.execute("""SELECT id,substr(name,1,129),length(manifest),length(images),
                                      CASE WHEN length(manifest) <= ? THEN manifest END
                               FROM sessions ORDER BY name,id LIMIT ?""",
                              (MAX_METADATA_BYTES, _MAX_SESSIONS + 1)).fetchall()
            if len(rows) > _MAX_SESSIONS or any(
                not valid_hex(row[0], 32) or not 0 < row[2] <= MAX_METADATA_BYTES
                or not 0 < row[3] <= MAX_IMAGE_BYTES for row in rows
            ):
                raise SessionRecoveryError('Saved session inventory exceeds its format limits')
            journal = self.path.with_name(self.path.name + '-journal')
            page_bytes = db.execute('PRAGMA page_count').fetchone()[0] * _PAGE_SIZE
            try:
                journal_bytes = journal.stat().st_size
            except FileNotFoundError:
                journal_bytes = 0
            return {
                'sessions': [self._inventory_row(*row) for row in rows],
                'registry_bytes': page_bytes, 'registry_byte_limit': _DATABASE_LIMIT,
                'journal_bytes': journal_bytes, 'managed_backup_bytes': 0,
            }

    @staticmethod
    def _inventory_row(session_id, name, metadata_bytes, image_bytes, manifest):
        result = dict(session_id=session_id, name=name, metadata_bytes=metadata_bytes, image_bytes=image_bytes)
        try:
            data = json.loads(manifest)
            live, receipts = data['live'][0], data['receipts']
            if type(live) is int and 0 < live <= image_bytes and isinstance(receipts, list):
                result.update(live_sqlite_bytes=live, history_image_bytes=image_bytes - live,
                              receipt_count=len(receipts), receipt_bytes=len(json_bytes(receipts)))
                if data['format'] == COMPACT_HISTORY_VERSION:
                    result['compact_history'] = True
        except (ValueError, TypeError, KeyError, IndexError, RecursionError):
            pass  # Inventory still identifies a record that needs recovery.
        return result

    @staticmethod
    def _stamp(core):
        return core._timeline.revision, len(core._receipts), core._latest_search

    @contextmanager
    def open(self, session_id, *, embedder=None, encoder_id=None, local_files_only=False, write=True):
        """Open the current scope under a transaction. A successful exit commits."""
        self._validate_id(session_id)
        rejected = None
        with self._transaction(write=write) as db:
            sizes = db.execute('SELECT length(manifest),length(images) FROM sessions WHERE id=?',
                               (session_id,)).fetchone()
            if sizes is None:
                raise SessionNotFoundError('Session not found')
            if not (0 < sizes[0] <= MAX_METADATA_BYTES and 0 < sizes[1] <= MAX_IMAGE_BYTES):
                raise SessionRecoveryError('Saved session payload exceeds its limits')
            manifest, images, digest = db.execute('SELECT manifest,images,digest FROM sessions WHERE id=?',
                                                  (session_id,)).fetchone()
            try:
                if digest != self._digest(session_id, manifest):
                    raise ValueError('Session digest mismatch')
                data = json.loads(manifest)
                version = data['format']
                compact_history = type(version) is int and version == COMPACT_HISTORY_VERSION
                encoder = dict(embedder=embedder, encoder_id=encoder_id, local_files_only=local_files_only)
                if compact_history:
                    core = restore_compact_session(session_id, data, images, **encoder)
                else:
                    core = restore_session(session_id, manifest, images, **encoder)
            except UnsupportedCheckpointVersion as exc:
                raise SessionVersionError('Unsupported durable session checkpoint version') from exc
            except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError,
                    AttributeError, sqlite3.Error, BudgetError) as exc:
                raise SessionRecoveryError('Saved session failed recovery validation') from exc
            with core:
                core._durable_compact_history = compact_history
                before = self._stamp(core)
                try:
                    yield core
                except DuplicateMemoryError as exc:
                    # A keyed terminal rejection may commit its receipt only.
                    revision, _, token = self._stamp(core)
                    if (revision, token) != (before[0], before[2]):
                        raise
                    rejected = exc
                if self._stamp(core) != before:
                    if not write:
                        raise TransactionError('A read-only session context cannot commit changes')
                    encode = encode_compact_session if compact_history else encode_session
                    updated, payload = encode(core)
                    db.execute('UPDATE sessions SET manifest=?,images=?,digest=? WHERE id=?',
                               (updated, payload, self._digest(session_id, updated), session_id))
        if rejected is not None:
            raise rejected
