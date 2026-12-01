"""Release regressions for fixed capacity and the Studio mutation workflow."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from mnemoai import BudgetError, MnemoCore
from mnemoai.core import LocalEncoder
from mnemoai.stage_a_compact import CompactStore
from studio.backend.main import create_app
from test_backend_ingestion import Encoder, NOTE, store
from test_studio_api import SESSIONS, request


class CapacityTests(TestCase):
    def test_new_layout_keeps_legacy_snapshot_readable(self):
        init = CompactStore.__init__

        def original_layout(self, *args, **kwargs):
            kwargs.pop('page_size', None)
            init(self, *args, **kwargs)

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'legacy.sqlite'
            with patch.object(CompactStore, '__init__', original_layout), store(compact_dormant=True) as legacy:
                self.assertEqual(legacy.db.execute('PRAGMA page_size').fetchone()[0], 4096)
                saved = legacy.add(NOTE, {'source': 'migration test'})
                legacy.save(path)
            with MnemoCore.load(path, embedder=Encoder(), encoder_id=Encoder.identity) as reopened:
                self.assertEqual(reopened.inspect(saved)['metadata'], {'source': 'migration test'})
                self.assertTrue(reopened.options['compact_dormant'])
                self.assertEqual(reopened.db.execute('PRAGMA page_size').fetchone()[0], 4096)
                reopened.add('printer')
            with store() as fresh:
                self.assertEqual(fresh.db.execute('PRAGMA page_size').fetchone()[0], 1024)
                self.assertLessEqual(fresh.stats()['total_sqlite_bytes'], 64 * 1024)
                self.assertFalse(fresh.options['compact_dormant'])
            with self.assertRaisesRegex(BudgetError, '524288 bytes'):
                store(active_bytes=76, total_bytes=30_000)

    def test_fts_cleanup_avoids_discarding_new_insert_after_one_eviction(self):
        for archive in ('fifo', 'strength'):
            with self.subTest(archive=archive), store(
                    total_bytes=115_000, active_bytes=76, archive_policy=archive) as memory:
                older = memory.add('mango ' + 'm' * 30_000)
                latest = memory.add('printer ' + 'p' * 18_000)
                self.assertEqual([row['id'] for row in memory.list_memories()], [latest])
                self.assertEqual([e['node_id'] for e in memory.events() if e['type'] == 'permanent_deletion'],
                                 [older])
                self.assertIsNone(memory.db.execute('PRAGMA foreign_key_check').fetchone())
                self.assertLessEqual(memory.stats()['total_sqlite_bytes'], 115_000)


class StudioReleaseJourney(IsolatedAsyncioTestCase):
    async def run_journey(self, encoder_factory):
        with TemporaryDirectory() as directory:
            app = create_app(encoder_factory=encoder_factory, session_dir=directory)
            async with app.router.lifespan_context(app):
                created = await request(app, 'POST', SESSIONS, {
                    'persistent': True, 'name': 'Release notes', 'duplicate_policy': 'reuse',
                    'history_max_operations': 8, 'history_bytes': 6_400_000,
                })
                self.assertEqual(created.status, 201, created.body)
                scope = SESSIONS + '/' + created.body['session_id']
                query_state = scope + '?include_history=true'
                one = await request(app, 'POST', scope + '/memories', {'text': NOTE}, {'Idempotency-Key': 'one'})
                two = await request(app, 'POST', scope + '/memories', {'text': NOTE}, {'Idempotency-Key': 'two'})
                self.assertEqual((one.status, one.body['status']), (201, 'created'))
                self.assertEqual((two.status, two.body), (200, {'id': one.body['id'], 'status': 'already_exists'}))
                replay = await request(app, 'POST', scope + '/memories', {'text': NOTE}, {'Idempotency-Key': 'one'})
                self.assertEqual(replay.headers['idempotency-replayed'], 'true')
                result = await request(app, 'POST', scope + '/search', {'query': 'What do I prefer to drink?'})
                self.assertEqual(result.body['results'][0]['id'], one.body['id'])
                self.assertTrue(result.body['results'][0]['source_spans'])
                self.assertEqual(result.body['regeneration_count'], 0)
                use = await request(app, 'POST', scope + '/memories/' + one.body['id'] + '/confirm-use',
                                    headers={'Search-Receipt': result.headers['search-receipt'],
                                             'Idempotency-Key': 'use-one'})
                self.assertEqual(use.body['status'], 'confirmed')
                extra = await request(app, 'POST', scope + '/memories', {'text': 'The office printer is noisy.'},
                                      {'Idempotency-Key': 'extra'})
                state = await request(app, 'GET', query_state)
                self.assertTrue(state.body['persistent'])
                self.assertTrue(state.body['history']['can_undo'])
                self.assertFalse(state.body['history']['can_redo'])
                self.assertEqual(state.body['history']['state_version'], state.headers['state-version'])
                old_headers = {'If-State-Version': created.headers['state-version']}
                stale = await request(app, 'POST', scope + '/history/undo', headers=old_headers)
                self.assertEqual(stale.body['code'], 'stale_state_version')
                undo = await request(app, 'POST', scope + '/history/undo',
                                     headers={'If-State-Version': state.headers['state-version']})
                self.assertTrue(undo.body['can_redo'])
                restored = await request(app, 'GET', query_state)
                self.assertEqual([row['id'] for row in restored.body['memories']], [one.body['id']])
                redo = await request(app, 'POST', scope + '/history/redo',
                                     headers={'If-State-Version': restored.headers['state-version']})
                self.assertFalse(redo.body['can_redo'])

            reloaded = create_app(encoder_factory=encoder_factory, session_dir=directory)
            async with reloaded.router.lifespan_context(reloaded):
                saved = await request(reloaded, 'GET', SESSIONS)
                self.assertEqual(saved.body['sessions'][0]['name'], 'Release notes')
                state = await request(reloaded, 'GET', query_state)
                self.assertEqual({row['id'] for row in state.body['memories']}, {one.body['id'], extra.body['id']})
                result = await request(reloaded, 'DELETE', scope + '/memories/' + extra.body['id'],
                                       headers={'If-State-Version': state.headers['state-version']})
                self.assertEqual(result.body['operation'], 'erase')
                self.assertEqual((await request(reloaded, 'POST', scope + '/close')).status, 204)
                self.assertEqual((await request(reloaded, 'GET', query_state)).status, 200)
                self.assertEqual((await request(reloaded, 'DELETE', scope)).status, 204)
                self.assertEqual((await request(reloaded, 'GET', query_state)).status, 404)
                self.assertEqual((await request(reloaded, 'GET', SESSIONS)).body['sessions'], [])

    async def test_full_studio_journey(self):
        await self.run_journey(Encoder)

    async def test_full_studio_journey_with_cached_cpu_model(self):
        if os.environ.get('MNEMOAI_REAL_MODEL_TEST') != '1':
            self.skipTest('Enable the cached local model suite explicitly')
        model = LocalEncoder(local_files_only=True)
        await self.run_journey(lambda: model)

        app = create_app(encoder_factory=lambda: model)
        async with app.router.lifespan_context(app):
            response = await request(app, 'POST', SESSIONS, {
                'active_bytes': 1700, 'compact_dormant': True, 'reinforcement': True,
                'persistent': False, 'duplicate_policy': 'reuse',
            })
            self.assertEqual(response.status, 201, response.body)
            scope = SESSIONS + '/' + response.body['session_id']
            notes = (
                'The observatory’s cerulean calibration notebook is inside drawer seven of the instrument cabinet.',
                'The bakery packs its rosemary focaccia in paper bags beside the checkout counter.',
                'The bicycle workshop ordered new rubber tires and a replacement chain for Friday.',
            )
            for i, text in enumerate(notes):
                added = await request(app, 'POST', scope + '/memories', {'text': text},
                                      {'Idempotency-Key': f'demo-{i}'})
                self.assertEqual(added.status, 201)
                if i == 0:
                    focus = added.body['id']
            inspected = await request(app, 'GET', scope + '/memories/' + focus)
            self.assertEqual(inspected.body['status'], 'dormant')
            result = await request(app, 'POST', scope + '/search', {
                'query': "Where is the observatory's cerulean calibration notebook?",
            })
            self.assertIn(focus, {row['id'] for row in result.body['results']})
            self.assertGreater(result.body['regeneration_count'], 0)
            confirmation = await request(app, 'POST', scope + '/memories/' + focus + '/confirm-use',
                                         headers={'Idempotency-Key': 'demo-confirm',
                                                  'Search-Receipt': result.headers['search-receipt']})
            self.assertEqual(confirmation.body['status'], 'confirmed')
            expected = {event['type'] for event in (await request(app, 'GET', scope + '/events')).body['events']
                        if event['node_id'] == focus}
            self.assertTrue({'memory_creation', 'dormancy', 'recovery', 'reactivation'} <= expected)
