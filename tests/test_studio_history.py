"""FastAPI memory-management and concurrency contracts."""
import asyncio
import sqlite3
import unittest
from unittest.mock import patch

from test_studio_api import SESSIONS, request
from test_backend_ingestion import Encoder, NOTE
from mnemoai import MnemoCore
from studio.backend.main import create_app


class StudioHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.encoder = Encoder()
        self.app = create_app(encoder_factory=lambda: self.encoder)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.addAsyncCleanup(self.lifespan.__aexit__, None, None, None)

    async def call(self, method, path, body=None, *, version=None, key=None):
        headers = {}
        if version is not None:
            headers['If-State-Version'] = version
        if key is not None:
            headers['Idempotency-Key'] = key
        return await request(self.app, method, path, body, headers)

    async def session(self, **options):
        opened = await self.call('POST', SESSIONS, options)
        self.assertEqual(opened.status, 201, opened.body)
        return SESSIONS + '/' + opened.body['session_id']

    async def enable_history(self, **options):
        return await self.session(history_max_operations=12, history_bytes=6_000_000, **options)

    async def read(self, scope):
        current = await self.call('GET', scope)
        events = await self.call('GET', scope + '/events')
        history = await self.call('GET', scope + '/history')
        self.assertEqual({r.headers['state-version'] for r in (current, events, history)},
                         {history.body['state_version']})
        return (current.body, events.body, history.body)

    async def test_inspect_list_update_delete_and_undo_redo(self):
        scope = await self.enable_history()
        added = await self.call('POST', scope + '/memories', {'text': NOTE, 'metadata': {'label': 'old'}})
        identity = added.body['id']
        item = scope + '/memories/' + identity
        self.assertEqual((await self.call('GET', item)).body, added.body)
        saved = await self.call('GET', scope + '/memories')
        self.assertEqual(saved.body, {'memories': [added.body]})
        update = await self.call('PATCH', item, {'metadata': {'label': 'new'}},
                                 version=saved.headers['state-version'])
        self.assertEqual(update.status, 200)
        self.assertEqual(update.body['affected_memory_ids'], [identity])
        edited = (await self.read(scope))[:2]
        self.assertEqual(edited[0]['memories'][0]['metadata'], {'label': 'new'})
        undo = await self.call('POST', scope + '/history/undo', version=update.body['state_version'])
        self.assertEqual((undo.body['operation'], undo.body['transition']), ('undo', 'update'))
        self.assertEqual((await self.call('GET', item)).body, added.body)
        redo = await self.call('POST', scope + '/history/redo', version=undo.body['state_version'])
        self.assertEqual((await self.read(scope))[:2], edited)
        deleted = await self.call('DELETE', item, version=redo.body['state_version'])
        self.assertEqual((deleted.status, deleted.body['operation']), (200, 'erase'))
        self.assertFalse(deleted.body['can_undo'] or deleted.body['can_redo'])
        missing = await self.call('GET', item)
        self.assertEqual((missing.status, missing.body['code']), (404, 'memory_not_found'))
        _, events, history = await self.read(scope)
        self.assertEqual([a['operation'] for a in history['actions']], ['undo', 'redo', 'erase'])
        self.assertEqual(events['events'][-1]['type'], 'permanent_deletion')

    async def test_concurrent_undo_and_new_update_only_one_accepts_the_version(self):
        scope = await self.enable_history()
        first = await self.call('POST', scope + '/memories', {'text': NOTE})
        identity = first.body['id']
        version = first.headers['state-version']
        undo, update = await asyncio.gather(
            self.call('POST', scope + '/history/undo', version=version),
            self.call('PATCH', scope + '/memories/' + identity, {'metadata': {'x': 1}}, version=version),
        )
        self.assertEqual(sorted((undo.status, update.status)), [200, 409])
        conflict = update if undo.status == 200 else undo
        self.assertEqual(conflict.body['code'], 'stale_state_version')
        live, events, history = await self.read(scope)
        self.assertEqual(conflict.body['state_version'], history['state_version'])
        if undo.status == 200:
            self.assertEqual(live['memories'], [])
            self.assertEqual(events['events'], [])
            self.assertTrue(history['can_redo'])
        else:
            self.assertEqual(live['memories'][0]['metadata'], {'x': 1})
            self.assertEqual(events['events'][-1]['type'], 'metadata_update')
            self.assertFalse(history['can_redo'])

    async def test_concurrent_undo_and_legacy_add_stay_serialized(self):
        scope = await self.enable_history()
        first = await self.call('POST', scope + '/memories', {'text': NOTE})
        version = first.headers['state-version']
        second, undo = await asyncio.gather(
            self.call('POST', scope + '/memories', {'text': 'printer'}),
            self.call('POST', scope + '/history/undo', version=version),
        )
        self.assertEqual(second.status, 201)
        current, events, history = await self.read(scope)
        ids = [m['id'] for m in current['memories']]
        if undo.status == 200:
            self.assertEqual(ids, [second.body['id']])
            self.assertEqual(len(events['events']), 1)
        else:
            self.assertEqual((undo.status, undo.body['code']), (409, 'stale_state_version'))
            self.assertEqual(ids, [first.body['id'], second.body['id']])
            self.assertEqual(len(events['events']), 2)
        self.assertFalse(history['can_redo'])

    async def test_overlapping_undos_apply_once_and_replay_keeps_history_intact(self):
        scope = await self.enable_history(duplicate_policy='reuse')
        await self.call('POST', scope + '/memories', {'text': 'printer'})
        added = await self.call('POST', scope + '/memories', {'text': NOTE}, key='add')
        version = added.headers['state-version']
        responses = await asyncio.gather(*(
            self.call('POST', scope + '/history/undo', version=version) for _ in range(5)
        ))
        self.assertEqual([item.status for item in responses].count(200), 1)
        self.assertEqual([item.status for item in responses].count(409), 4)
        before = await self.read(scope)
        replay = await self.call('POST', scope + '/memories', {'text': NOTE}, key='add')
        self.assertEqual(replay.body, added.body)
        self.assertEqual(replay.headers['idempotency-replayed'], 'true')
        self.assertEqual(await self.read(scope), before)
        self.assertEqual([m['text'] for m in before[0]['memories']], ['printer'])

    async def test_reversible_delete_redo_capacity_and_wrong_scope(self):
        scope = await self.enable_history(active_bytes=76)
        first = await self.call('POST', scope + '/memories', {'text': NOTE})
        item = scope + '/memories/' + first.body['id']
        latest = await self.call('POST', scope + '/memories', {'text': 'printer'})
        v = latest.headers['state-version']
        other = await self.enable_history()
        foreign = await self.call('DELETE', item + '?reversible=true',
                                  version=(await self.call('GET', other)).headers['state-version'])
        self.assertEqual((foreign.status, foreign.body['code']), (409, 'stale_state_version'))
        missing = await self.call('DELETE', other + '/memories/' + first.body['id'],
                                   version=(await self.call('GET', other)).headers['state-version'])
        self.assertEqual((missing.status, missing.body['code']), (404, 'memory_not_found'))
        before = await self.read(scope)
        deleted = await self.call('DELETE', item + '?reversible=true', version=v)
        self.assertEqual((deleted.status, deleted.body['operation']), (200, 'delete'))
        after = await self.read(scope)
        undone = await self.call('POST', scope + '/history/undo', version=deleted.body['state_version'])
        self.assertEqual((await self.read(scope))[:2], before[:2])
        await self.call('POST', scope + '/history/redo', version=undone.body['state_version'])
        self.assertEqual((await self.read(scope))[:2], after[:2])

        tiny = await self.session(history_max_operations=2, history_bytes=1000)
        note = await self.call('POST', tiny + '/memories', {'text': NOTE})
        before = await self.read(tiny)
        refused = await self.call('DELETE', tiny + '/memories/' + note.body['id'] + '?reversible=true',
                                  version=note.headers['state-version'])
        self.assertEqual((refused.status, refused.body['code']), (409, 'history_capacity'))
        self.assertEqual(await self.read(tiny), before)

    async def test_failed_undo_keeps_committed_state_and_can_retry(self):
        scope = await self.enable_history()
        added = await self.call('POST', scope + '/memories', {'text': NOTE}, key='original')
        version = added.headers['state-version']
        before = await self.read(scope)
        original = MnemoCore._restore_operation
        calls = []

        def fail_once(memory, image):
            original(memory, image)
            calls.append(image)
            if len(calls) == 1:
                raise sqlite3.OperationalError('private SQL fixture')

        with patch.object(MnemoCore, '_restore_operation', fail_once):
            failed = await self.call('POST', scope + '/history/undo', version=version)
        self.assertEqual((failed.status, failed.body['code']), (500, 'transaction_failure'))
        self.assertNotIn('private SQL', str(failed.body))
        self.assertEqual(await self.read(scope), before)
        retry = await self.call('POST', scope + '/history/undo', version=version)
        self.assertEqual(retry.status, 200)
        self.assertEqual((await self.read(scope))[0]['memories'], [])

    async def test_new_mutations_require_version_and_existing_shapes_are_unchanged(self):
        scope = await self.session()
        added = await self.call('POST', scope + '/memories', {'text': NOTE})
        seen = await self.call('GET', scope)
        self.assertEqual(set(seen.body), {'session_id', 'memories', 'options', 'stats'})
        self.assertEqual(seen.headers['state-version'], added.headers['state-version'])
        self.assertEqual((await self.call('POST', scope + '/history/undo')).status, 422)
        disabled = await self.call('POST', scope + '/history/undo', version=seen.headers['state-version'])
        self.assertEqual((disabled.status, disabled.body['code']), (409, 'history_disabled'))
        item = scope + '/memories/' + added.body['id']
        bad = await self.call('PATCH', item, {'metadata': {}, 'text': 'invalid'},
                              version=seen.headers['state-version'])
        self.assertEqual((bad.status, bad.body['code']), (422, 'invalid_input'))
        self.assertEqual((await self.call('GET', item)).body, added.body)
        self.assertEqual(sum(len(verbs) for verbs in self.app.openapi()['paths'].values()), 18)
