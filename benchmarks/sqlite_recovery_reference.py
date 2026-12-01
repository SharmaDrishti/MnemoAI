"""Application-level SQLite reference for the fictional drink preference."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4

import numpy as np

from examples.memory_recovery_demo import KEYS, NOTES, QUESTION, expect_context, require


PRIMARY, SECONDARY = 'fictional-user', 'fictional-other'


class SQLiteReference:
    def __init__(self, directory, encoder):
        self.encoder = encoder
        self.path = Path(directory) / 'reference.sqlite3'
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS memory (
                    scope TEXT PRIMARY KEY, id TEXT NOT NULL, version INTEGER NOT NULL,
                    text TEXT NOT NULL, metadata TEXT NOT NULL, vector BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS audit (
                    scope TEXT, version INTEGER, time TEXT, operation TEXT, memory_id TEXT,
                    before TEXT, after TEXT, PRIMARY KEY(scope, version));
                CREATE TABLE IF NOT EXISTS receipt (
                    scope TEXT, key TEXT, payload TEXT, outcome TEXT, PRIMARY KEY(scope, key));
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def snapshot(row):
        if row is None:
            return None
        return dict(id=row['id'], text=row['text'], metadata=json.loads(row['metadata']))

    def write(self, scope, text, metadata, key, *, operation='write', expected_version=None):
        payload = json.dumps([text, metadata, operation], sort_keys=True)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            receipt = db.execute('SELECT payload,outcome FROM receipt WHERE scope=? AND key=?', (scope, key)).fetchone()
            if receipt:
                require(payload == receipt['payload'], 'Retry payload conflict')
                return dict(json.loads(receipt['outcome']), replayed=True)
            row = db.execute('SELECT * FROM memory WHERE scope=?', (scope,)).fetchone()
            if expected_version is not None:
                require(row is not None and row['version'] == expected_version, 'Stale recovery state')
            previous = self.snapshot(row)
            version = row['version'] + 1 if row else 1
            identity = row['id'] if row else uuid4().hex
            vector = np.asarray(self.encoder.embed_chunks('user: ' + text)[0], dtype='<f4').tobytes()
            db.execute('''INSERT INTO memory VALUES (?,?,?,?,?,?) ON CONFLICT(scope)
                DO UPDATE SET version=excluded.version,text=excluded.text,metadata=excluded.metadata,vector=excluded.vector''',
                       (scope, identity, version, text, json.dumps(metadata), vector))
            current = dict(id=identity, text=text, metadata=metadata)
            db.execute('INSERT INTO audit VALUES (?,?,?,?,?,?,?)', (
                scope, version, datetime.now(timezone.utc).isoformat(), operation, identity,
                json.dumps(previous), json.dumps(current)))
            result = dict(id=identity, version=version, replayed=False)
            db.execute('INSERT INTO receipt VALUES (?,?,?,?)', (scope, key, payload, json.dumps(result)))
            return result

    def inspect(self, scope):
        with self.connect() as db:
            current = db.execute('SELECT * FROM memory WHERE scope=?', (scope,)).fetchone()
            history = [dict(row) for row in db.execute('SELECT * FROM audit WHERE scope=? ORDER BY version', (scope,))]
            for row in history:
                for field in ('before', 'after'):
                    row[field] = json.loads(row[field])
            return dict(version=current['version'], memories=[self.snapshot(current)], events=history)

    def search(self, scope=PRIMARY):
        query = np.asarray(self.encoder.embed(QUESTION))
        with self.connect() as db:
            def cosine(row):
                vector = np.frombuffer(row['vector'], dtype='<f4')
                return vector @ query / max(np.linalg.norm(vector) * np.linalg.norm(query), 1e-12)

            rows = sorted(db.execute('SELECT * FROM memory WHERE scope=?', (scope,)), key=cosine, reverse=True)
            return [self.snapshot(row) for row in rows[:1]]

    def sizes(self):
        with self.connect() as db:
            vectors = db.execute('SELECT sum(length(vector)) FROM memory').fetchone()[0]
            page_size = db.execute('PRAGMA page_size').fetchone()[0]
            free = db.execute('PRAGMA freelist_count').fetchone()[0]
            audit, receipts = db.execute('''SELECT
                (SELECT sum(length(before) + length(after)) FROM audit),
                (SELECT sum(length(payload) + length(outcome)) FROM receipt)''').fetchone()
        return dict(database_bytes=self.path.stat().st_size, embedding_bytes=vectors, free_page_bytes=free * page_size,
                    audit_payload_bytes=audit, retry_payload_bytes=receipts)


def prepare(backend):
    operations = []
    for index in range(3):
        operations.append(backend.write(PRIMARY, *NOTES[index], KEYS[index]))
        expect_context(backend.search(), index)
    backend.write(SECONDARY, *NOTES[3], KEYS[3])
    expect_context(backend.search(SECONDARY), 3)
    erroneous = backend.inspect(PRIMARY)
    origin = erroneous['events'][-1]
    require(origin['after']['metadata'] == NOTES[2][1], 'Incorrect source was not recorded')
    return dict(operations=operations, erroneous=erroneous, offending_event=origin,
                host_context=backend.search())


def recover(backend, incident):
    inspected = backend.inspect(PRIMARY)
    require(inspected == incident['erroneous'], 'Incident state changed')
    bad_event = inspected['events'][-1]
    require(bad_event['after'] == inspected['memories'][0], 'History does not match active memory')
    prior = bad_event['before']
    began = perf_counter()
    mutation = backend.write(PRIMARY, prior['text'], prior['metadata'], 'repair',
                             operation='restore', expected_version=bad_event['version'])
    elapsed = (perf_counter() - began) * 1000
    return dict(operations=[mutation], recovery_ms=elapsed,
                host_context=[expect_context(backend.search(), 1)], restored=backend.inspect(PRIMARY))


def verify(backend):
    starting = backend.inspect(PRIMARY)
    began = perf_counter()
    result = backend.search()
    first_query_ms = (perf_counter() - began) * 1000
    hit = expect_context(result, 1)
    retry = backend.write(PRIMARY, *NOTES[1], KEYS[1])
    old_bad_retry = backend.write(PRIMARY, *NOTES[2], KEYS[2])
    final = backend.inspect(PRIMARY)
    require(starting == final and retry['replayed'] and old_bad_retry['replayed'], 'Retries mutated the store')
    return dict(persisted=final, reopened_version=starting['version'], correction_retry=retry, bad_retry=old_bad_retry,
                host_context=[hit], first_query_after_restart_ms=first_query_ms,
                isolated_context=[expect_context(backend.search(SECONDARY), 3)])
