"""Saved Studio contracts, including independently started ASGI workers."""
import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mnemoai import (
    DuplicateMemoryError, MnemoCore, ScopeBusyError, SessionRecoveryError, SessionStore, SessionVersionError,
)
from mnemoai.operations import ReceiptCapacityError
from mnemoai.session_codec import json_bytes
from test_studio_api import SESSIONS, request
from test_backend_ingestion import Encoder, NOTE, store
from studio.backend.main import create_app


def worker(directory, commands, crash=None):
    async def run():
        app = create_app(encoder_factory=Encoder, session_dir=directory)
        async with app.router.lifespan_context(app):
            for method, path, body, headers in commands:
                reply = await request(app, method, path, body, headers)
                print(json.dumps([reply.status, reply.headers, reply.body]), flush=True)
    if crash is not None:
        original = SessionStore._commit

        def kill_at_commit(registry, db):
            if crash == 'after':
                original(registry, db)
            os._exit(45 if crash == 'after' else 44)
        with patch.object(SessionStore, '_commit', kill_at_commit):
            asyncio.run(run())
    else:
        asyncio.run(run())


def command(method, url, body=None, headers=None):
    return method, url, body, headers or {}


class DurableWorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name
        self.registry = SessionStore(self.root)

    def process(self, *commands, crash=None):
        args = [sys.executable, __file__, 'worker', self.root, json.dumps(commands), crash or 'normal']
        environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
        return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)

    def run_worker(self, *commands, crash=None):
        process = self.process(*commands, crash=crash)
        output, errors = process.communicate(timeout=20)
        self.assertEqual(process.returncode, {None: 0, 'before': 44, 'after': 45}[crash], errors)
        return [json.loads(line) for line in output.splitlines()]

    def session(self, **options):
        reply, = self.run_worker(command('POST', SESSIONS, options))
        self.assertEqual(reply[0], 201, reply[2])
        return SESSIONS + '/' + reply[2]['session_id'], reply[1]['state-version']

    def version(self, scope):
        reply, = self.run_worker(command('GET', scope))
        self.assertEqual(reply[0], 200, reply[2])
        return reply[1]['state-version']

    def test_restart_preserves_dormancy_regeneration_feedback_and_metadata_then_delete(self):
        scope, _ = self.session(name='Field notes', reinforcement=True, active_bytes=76, compact_dormant=True,
                                history_max_operations=10, history_bytes=6_000_000)
        one, two = self.run_worker(command('POST', scope+'/memories', {'text': NOTE, 'metadata': {'source': 'chat'}}),
                                   command('POST', scope+'/memories', {'text': 'printer'}))
        identity = one[2]['id']
        path = scope + '/memories/' + identity
        state, search = self.run_worker(command('GET', scope), command('POST', scope+'/search', {'query': 'mango tea'}))
        self.assertEqual(state[2]['memories'][0]['status'], 'dormant')
        self.assertEqual(state[2]['memories'][1]['id'], two[2]['id'])
        self.assertEqual(state[2]['stats']['embedding_bytes'], 12)
        self.assertEqual(state[2]['options']['active_bytes'], 76)
        self.assertEqual(search[2]['regeneration_count'], 1)
        hit = search[2]['results'][0]
        self.assertEqual((hit['id'], hit['metadata']), (identity, {'source': 'chat'}))
        self.assertTrue(hit['source_spans'])
        keyed = {'Idempotency-Key': 'confirm', 'Search-Receipt': search[1]['search-receipt']}
        confirmed, = self.run_worker(command('POST', path+'/confirm-use', headers=keyed))
        self.assertEqual((confirmed[0], confirmed[2]['status']), (200, 'confirmed'))
        retry, view = self.run_worker(command('POST', path+'/confirm-use', headers=keyed), command('GET', path))
        self.assertEqual(retry[1]['idempotency-replayed'], 'true')
        self.assertEqual((view[2]['status'], view[2]['recalls']), ('active', 1))
        updated, = self.run_worker(command('PATCH', path, {'metadata': {'source': 'manual'}},
                                           {'If-State-Version': view[1]['state-version']}))
        self.assertEqual(updated[0], 200, updated[2])
        edited, events = self.run_worker(command('GET', path), command('GET', scope+'/events'))
        self.assertEqual((edited[2]['text'], edited[2]['metadata']), (NOTE, {'source': 'manual'}))
        self.assertEqual(sum(event['type'] == 'reinforcement' for event in events[2]['events']), 1)
        deleted, = self.run_worker(command('DELETE', path,
                                           headers={'If-State-Version': edited[1]['state-version']}))
        self.assertEqual(deleted[0], 200, deleted[2])
        missing, retained = self.run_worker(command('GET', path), command('GET', scope))
        self.assertEqual(missing[0], 404)
        self.assertEqual([m['id'] for m in retained[2]['memories']], [two[2]['id']])

    def test_crash_after_commit_before_response_and_payload_conflict(self):
        scope, initial = self.session()
        route = scope + '/memories'
        keyed = {'Idempotency-Key': 'lost'}
        self.assertEqual(self.run_worker(command('POST', route, {'text': NOTE}, keyed), crash='after'), [])
        replay, conflict, live, events = self.run_worker(
            command('POST', route, {'text': NOTE}, keyed),
            command('POST', route, {'text': 'changed'}, keyed),
            command('GET', scope), command('GET', scope+'/events'),
        )
        self.assertEqual(replay[0], 201)
        self.assertEqual(replay[1]['idempotency-replayed'], 'true')
        self.assertEqual((conflict[0], conflict[2]['code']), (409, 'idempotency_conflict'))
        self.assertEqual([m['id'] for m in live[2]['memories']], [replay[2]['id']])
        self.assertEqual([item['type'] for item in events[2]['events']], ['memory_creation'])
        self.assertNotEqual(replay[1]['state-version'], initial)

    def test_crash_before_commit_rolls_back_version_memory_and_receipt(self):
        scope, _ = self.session(history_max_operations=6, history_bytes=4_000_000)
        original, = self.run_worker(command('POST', scope+'/memories', {'text': NOTE}))
        before = original[1]['state-version']
        new = command('POST', scope+'/memories', {'text': 'printer'}, {'Idempotency-Key': 'precommit'})
        self.assertEqual(self.run_worker(new, crash='before'), [])
        journal = Path(str(self.registry.path) + '-journal')
        self.assertGreater(journal.stat().st_size, 0)
        state, history = self.run_worker(command('GET', scope), command('GET', scope+'/history'))
        self.assertEqual(state[1]['state-version'], before)
        self.assertEqual([m['id'] for m in state[2]['memories']], [original[2]['id']])
        self.assertEqual(history[2]['undo_count'], 1)
        committed, = self.run_worker(new)
        self.assertEqual(committed[0], 201)
        self.assertNotIn('idempotency-replayed', committed[1])

    def test_undo_redo_delete_transitions_and_stale_versions_survive_restart(self):
        scope, initial = self.session(history_max_operations=8, history_bytes=5_000_000)
        added, = self.run_worker(command('POST', scope+'/memories', {'text': NOTE}, {'Idempotency-Key': 'add'}))
        identity, version = added[2]['id'], added[1]['state-version']
        old, undo = self.run_worker(
            command('POST', scope+'/history/undo', headers={'If-State-Version': initial}),
            command('POST', scope+'/history/undo', headers={'If-State-Version': version}),
        )
        self.assertEqual(old[2]['code'], 'stale_state_version')
        self.assertTrue(undo[2]['can_redo'])
        replay, redo = self.run_worker(
            command('POST', scope+'/memories', {'text': NOTE}, {'Idempotency-Key': 'add'}),
            command('POST', scope+'/history/redo', headers={'If-State-Version': undo[2]['state_version']}),
        )
        self.assertEqual(replay[1]['idempotency-replayed'], 'true')
        self.assertEqual(redo[2]['affected_memory_ids'], [identity])
        removed, = self.run_worker(command('DELETE', scope+'/memories/'+identity+'?reversible=true',
                                           headers={'If-State-Version': redo[2]['state_version']}))
        restored, = self.run_worker(command('POST', scope+'/history/undo',
                                            headers={'If-State-Version': removed[2]['state_version']}))
        self.assertEqual(restored[2]['transition'], 'delete')
        self.run_worker(command('POST', scope+'/memories', {'text': 'branch'}))
        live, history = self.run_worker(command('GET', scope), command('GET', scope+'/history'))
        self.assertEqual(live[2]['memories'][0]['id'], identity)
        self.assertFalse(history[2]['can_redo'])
        self.assertEqual([a['operation'] for a in history[2]['actions']], ['undo', 'redo', 'undo'])

    def test_concurrent_processes_replay_same_key_and_isolate_independent_sessions(self):
        scope, _ = self.session(name='one')
        other, _ = self.session(name='two')
        post = command('POST', scope+'/memories', {'text': NOTE}, {'Idempotency-Key': 'same'})
        independent = command('POST', other+'/memories', {'text': 'printer'}, {'Idempotency-Key': 'same'})
        children = [self.process(c) for c in (post, post, independent)]
        replies = []
        for process in children:
            output, errors = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 0, errors)
            replies.append(json.loads(output))
        self.assertTrue(all(reply[0] == 201 for reply in replies), replies)
        self.assertEqual(replies[0][2], replies[1][2])
        self.assertEqual(sum(r[1].get('idempotency-replayed') == 'true' for r in replies[:2]), 1)
        first, second = self.run_worker(command('GET', scope), command('GET', other))
        self.assertEqual([m['text'] for m in first[2]['memories']], [NOTE])
        self.assertEqual([m['text'] for m in second[2]['memories']], ['printer'])

    def test_compact_history_and_legacy_sessions_reopen_in_the_same_registry(self):
        limits = dict(history_max_operations=8, history_bytes=4_000_000)
        legacy, _ = self.session(name='Legacy', **limits)
        compact, _ = self.session(name='Smaller undo', compact_history=True, **limits)
        for scope in (legacy, compact):
            stored, = self.run_worker(command('POST', scope + '/memories',
                                              {'text': NOTE, 'metadata': {'source': 'chat'}},
                                              {'Idempotency-Key': 'add'}))
            identity = stored[2]['id']
            path = scope + '/memories/' + identity
            removed, = self.run_worker(command('DELETE', path + '?reversible=true',
                                               headers={'If-State-Version': stored[1]['state-version']}))
            self.assertEqual(removed[0], 200, removed[2])
            undo, = self.run_worker(command('POST', scope + '/history/undo',
                                            headers={'If-State-Version': removed[1]['state-version']}))
            self.assertEqual(undo[0], 200, undo[2])
            restored, redo = self.run_worker(command('GET', path), command('POST', scope + '/history/redo',
                headers={'If-State-Version': undo[2]['state_version']}))
            self.assertEqual((restored[2]['id'], restored[2]['metadata']), (identity, {'source': 'chat'}))
            self.assertEqual(redo[0], 200, redo[2])
            missing, replay, state = self.run_worker(command('GET', path), command('POST', scope + '/memories',
                {'text': NOTE, 'metadata': {'source': 'chat'}}, {'Idempotency-Key': 'add'}),
                command('GET', scope + '?include_history=true'))
            self.assertEqual(missing[0], 404)
            self.assertEqual(replay[1]['idempotency-replayed'], 'true')
            self.assertEqual(state[2].get('compact_history', False), scope == compact)

        rows = {row['name']: row for row in self.registry.inventory()['sessions']}
        self.assertTrue(rows['Smaller undo']['compact_history'])
        self.assertLess(rows['Smaller undo']['history_image_bytes'], rows['Legacy']['history_image_bytes'])
        self.assertEqual(rows['Smaller undo']['live_sqlite_bytes'], rows['Legacy']['live_sqlite_bytes'])
        temporary, = self.run_worker(command('POST', SESSIONS, {'persistent': False, 'compact_history': True}))
        self.assertEqual((temporary[0], temporary[2]['code']), (422, 'invalid_input'))

    def test_lock_releases_when_an_external_writer_is_killed(self):
        scope, _ = self.session()
        session_id = scope.rsplit('/', 1)[1]
        code = """import sys,time
from mnemoai import SessionStore
from test_backend_ingestion import Encoder
with SessionStore(sys.argv[1]).open(sys.argv[2], embedder=Encoder(), encoder_id=Encoder.identity):
    print('locked', flush=True)
    time.sleep(30)
"""
        environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parent)}
        process = subprocess.Popen([sys.executable, '-c', code, self.root, session_id],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
        try:
            self.assertEqual(process.stdout.readline().strip(), 'locked')
            with self.assertRaises(ScopeBusyError):
                with SessionStore(self.root, timeout=.05).open(
                        session_id, embedder=Encoder(), encoder_id=Encoder.identity):
                    self.fail('concurrent writer entered')
        finally:
            process.kill()
            process.communicate(timeout=15)
        added, = self.run_worker(command('POST', scope+'/memories', {'text': NOTE}))
        self.assertEqual(added[0], 201)

    def test_named_session_close_delete_recreation_and_temporary_session(self):
        scope, old_version = self.session(name='Notebook')
        closed, listed = self.run_worker(command('POST', scope+'/close'), command('GET', SESSIONS))
        self.assertEqual(closed[0], 204)
        self.assertEqual(listed[2]['sessions'][0]['name'], 'Notebook')
        self.assertEqual(self.version(scope), old_version)
        removed, = self.run_worker(command('DELETE', scope))
        self.assertEqual(removed[0], 204)
        replacement, new_version = self.session(name='Notebook')
        self.assertNotEqual((replacement, new_version), (scope, old_version))
        old, = self.run_worker(command('GET', scope))
        self.assertEqual((old[0], old[2]['code']), (404, 'session_not_found'))
        opened, = self.run_worker(command('POST', SESSIONS, {'persistent': False}))
        temporary, = self.run_worker(command('GET', SESSIONS+'/'+opened[2]['session_id']))
        self.assertEqual(temporary[0], 404)


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.registry = SessionStore(self.root)
        self.embedding = {'embedder': Encoder(), 'encoder_id': Encoder.identity}

    def create(self, **options):
        with store(**options) as memory:
            return self.registry.create(memory)

    def test_ledger_capacity_and_duplicate_rejection_survive_reopen(self):
        scope = self.create(duplicate_policy='reject')
        with self.registry.open(scope, **self.embedding) as memory:
            identity = memory.add(NOTE, idempotency_key='created')
        with self.assertRaises(DuplicateMemoryError):
            with self.registry.open(scope, **self.embedding) as memory:
                memory.add(NOTE, idempotency_key='reject')
        with self.registry.open(scope, **self.embedding) as memory:
            memory.delete(identity)
            memory.add('repeat', idempotency_key='key-0')
            for i in range(1, 510):
                with self.assertRaises(DuplicateMemoryError):
                    memory.add('repeat', idempotency_key=f'key-{i}')
        with self.registry.open(scope, **self.embedding) as memory:
            self.assertTrue(memory.add_result(NOTE, idempotency_key='created').replayed)
            with self.assertRaises(DuplicateMemoryError) as rejection:
                memory.add_result(NOTE, idempotency_key='reject')
            self.assertTrue(rejection.exception.replayed)
            with self.assertRaises(ReceiptCapacityError):
                memory.add('new', idempotency_key='full')
            self.assertEqual(len(memory._receipts), 512)
        self.assertLessEqual(self.registry.inventory()['sessions'][0]['metadata_bytes'], 262_144)

    def test_checkpoint_failure_leaves_previous_state_and_busy_context_releases(self):
        scope = self.create()
        before = self.registry.inventory()
        with patch.object(SessionStore, '_commit', side_effect=sqlite3.OperationalError('injected')):
            with self.assertRaises(SessionRecoveryError):
                with self.registry.open(scope, **self.embedding) as memory:
                    memory.add(NOTE, idempotency_key='retry')
        self.assertEqual(self.registry.inventory(), before)
        with self.registry.open(scope, **self.embedding) as memory:
            self.assertFalse(memory.add_result(NOTE, idempotency_key='retry').replayed)

    def test_corrupt_history_and_wrong_encoder_fail_closed(self):
        scope = self.create(history_max_operations=4, history_bytes=2_000_000)
        with self.registry.open(scope, **self.embedding) as memory:
            memory.add(NOTE)
        with self.assertRaises(SessionRecoveryError):
            with self.registry.open(scope, embedder=Encoder(), encoder_id='unrelated'):
                self.fail('opened with wrong encoder')
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            loaded, = db.execute('SELECT manifest FROM sessions WHERE id=?', (scope,)).fetchone()
            manifest = json.loads(loaded)
            manifest['undo'][0][3][0] = 0
            corrupt = json_bytes(manifest)
            db.execute('UPDATE sessions SET manifest=?,digest=? WHERE id=?',
                       (corrupt, self.registry._digest(scope, corrupt), scope))
        with self.assertRaises(SessionRecoveryError):
            with self.registry.open(scope, **self.embedding):
                self.fail('corrupt history opened')
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            self.assertEqual(db.execute('SELECT manifest FROM sessions WHERE id=?', (scope,)).fetchone()[0], corrupt)

    def test_corrupt_compact_payload_is_rejected_without_rewriting_the_registry(self):
        with store(history_max_operations=4, history_bytes=2_000_000) as memory:
            scope = self.registry.create(memory, compact_history=True)
        with self.registry.open(scope, **self.embedding) as memory:
            memory.add(NOTE)
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            manifest, images = db.execute('SELECT manifest,images FROM sessions WHERE id=?', (scope,)).fetchone()
            self.assertTrue(json.loads(manifest)['history_lengths'])
            corrupt = images[:-1] + bytes([images[-1] ^ 1])
            db.execute('UPDATE sessions SET images=? WHERE id=?', (corrupt, scope))
        with self.assertRaises(SessionRecoveryError):
            with self.registry.open(scope, **self.embedding):
                self.fail('corrupt compact checkpoint opened')
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            self.assertEqual(db.execute('SELECT images FROM sessions WHERE id=?', (scope,)).fetchone()[0], corrupt)

    def test_unsupported_version_and_truncated_existing_registry_are_preserved(self):
        self.create()
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            db.execute('PRAGMA user_version=999')
        before = self.registry.path.read_bytes()
        with self.assertRaises(SessionVersionError):
            self.registry.inventory()
        self.assertEqual(self.registry.path.read_bytes(), before)
        self.registry.path.write_bytes(b'')
        with self.assertRaises(SessionRecoveryError):
            self.registry.inventory()
        self.assertEqual(self.registry.path.read_bytes(), b'')

    def test_scope_names_cannot_choose_paths_and_recovery_errors_are_explicit(self):
        with self.assertRaises(KeyError):
            self.registry.exists('../sessions')
        self.assertFalse(self.registry.path.exists())
        scope = self.create()
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            raw = db.execute('SELECT manifest FROM sessions WHERE id=?', (scope,)).fetchone()[0]
            data = json.loads(raw)
            data['format'] = 999
            new = json_bytes(data)
            db.execute('UPDATE sessions SET manifest=?,digest=? WHERE id=?',
                       (new, self.registry._digest(scope, new), scope))
        async def recover():
            app = create_app(encoder_factory=Encoder, session_dir=self.root)
            async with app.router.lifespan_context(app):
                return await request(app, 'GET', SESSIONS + '/' + scope)
        result = asyncio.run(recover())
        self.assertEqual((result.status, result.body['code']), (409, 'session_version_unsupported'))

    def test_erasure_after_confirmation_keeps_receipt_but_removes_live_search_eligibility(self):
        scope = self.create(reinforcement=True)
        with self.registry.open(scope, **self.embedding) as memory:
            identity = memory.add(NOTE)
            _, token = memory.search_with_receipt('mango tea')
            memory.confirm_use(identity, search_receipt=token, idempotency_key='use')
        with self.registry.open(scope, **self.embedding) as memory:
            memory.delete(identity)
        with self.registry.open(scope, **self.embedding) as memory:
            result = memory.confirm_use_result(identity, search_receipt=token, idempotency_key='use')
            self.assertTrue(result.replayed)
            self.assertEqual(memory.list_memories(), [])
            self.assertNotIn(identity, memory._confirmed)

    def test_read_only_context_cannot_acknowledge_a_mutation(self):
        scope = self.create()
        from mnemoai import TransactionError
        with self.assertRaises(TransactionError):
            with self.registry.open(scope, write=False, **self.embedding) as memory:
                memory.add(NOTE)
        with self.registry.open(scope, write=False, **self.embedding) as restored:
            self.assertEqual(restored.list_memories(), [])

    @unittest.skipUnless(os.environ.get('MNEMOAI_REAL_MODEL_TEST') == '1', 'requires the cached real model')
    def test_cached_model_roundtrip_validates_real_vector_dimensions(self):
        from mnemoai.core import LocalEncoder
        encoder = LocalEncoder(local_files_only=True)
        with MnemoCore(embedder=encoder, encoder_id=encoder.identity) as memory:
            scope = self.registry.create(memory)
        options = {'embedder': encoder, 'encoder_id': encoder.identity}
        with self.registry.open(scope, **options) as memory:
            identity = memory.add(NOTE, idempotency_key='real')
        with SessionStore(self.root).open(scope, **options) as memory:
            self.assertEqual(memory._durable_dimension, encoder.dimension)
            self.assertEqual(memory.search('favorite beverage').results[0].id, identity)

    def test_history_pruning_and_recovery_from_offline_copy(self):
        scope = self.create(history_max_operations=1, history_bytes=350_000)
        for text in (NOTE, 'printer'):
            with self.registry.open(scope, **self.embedding) as memory:
                memory.add(text)
        backup = self.root / 'offline'
        backup.mkdir()
        offline = SessionStore(backup)
        shutil.copyfile(self.registry.path, offline.path)
        with offline.open(scope, **self.embedding) as memory:
            self.assertEqual(memory.history_status().undo_count, 1)
            self.assertEqual(memory.history_status().last_change, 'pruned')
            self.assertEqual(memory.history_status().history_byte_limit, 350_000)
            self.assertLessEqual(memory.history_status().history_bytes, 350_000)
            memory.undo()
            self.assertEqual([m['text'] for m in memory.list_memories()], [NOTE])
        with self.registry.open(scope, write=False, **self.embedding) as memory:
            self.assertEqual([m['text'] for m in memory.list_memories()], [NOTE, 'printer'])
        self.assertEqual(self.registry.inventory()['managed_backup_bytes'], 0)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        _, _, directory, commands, crash = sys.argv
        worker(directory, json.loads(commands), crash if crash != 'normal' else None)
    else:
        unittest.main()
