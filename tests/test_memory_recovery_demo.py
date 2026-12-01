"""Exercise the fictional incident through durable Python and HTTP APIs."""
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

from examples.memory_recovery_demo import MnemoRecovery, NOTES, QUESTION, USER, prepare, recover, verify
from mnemoai import HistoryUnavailableError, IdempotencyConflictError, StateVersionError
from studio.backend.main import create_app
from test_backend_ingestion import Encoder
from test_studio_api import SESSIONS, request


class RecoveryDemoTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = root.name
        self.backend = MnemoRecovery(self.root, Encoder())

    def test_incident_trace_no_leak_and_repair(self):
        incident = prepare(self.backend)
        initial, correction, erroneous = (incident[key]['memories'][0] for key in ('original', 'valid', 'erroneous'))
        self.assertEqual([initial['text'], correction['text'], erroneous['text']], [t for t, _ in NOTES[:3]])
        self.assertEqual(incident['offending_event']['node_id'], erroneous['id'])
        self.assertEqual(incident['host_context'][0]['metadata'], NOTES[2][1])
        self.assertEqual(incident['host_context'][0]['source_spans'][0]['end'], len(NOTES[2][0]))
        reopened = MnemoRecovery(self.root, Encoder())
        repair = recover(reopened, incident)
        self.assertEqual(repair['restored']['memories'], [correction])
        self.assertEqual([row['transition'] for row in repair['restored']['undo_audit']][-2:], ['add', 'delete'])
        final = verify(MnemoRecovery(self.root, Encoder()))
        self.assertEqual(final['reopened_version'], repair['restored']['version'])
        self.assertEqual(final['persisted']['memories'], [correction])
        self.assertEqual(final['isolated_context'][0]['metadata'], NOTES[3][1])
        with reopened.open(USER) as agent, self.assertRaises(IdempotencyConflictError):
            agent.add('Changed retry payload', idempotency_key='bad-import')

    def test_stale_revision_leaves_the_incident_unchanged(self):
        incident = prepare(self.backend)
        with self.assertRaises(StateVersionError):
            self.backend.undo(incident['session_id'], incident['valid']['version'])
        self.assertEqual(self.backend.inspect(incident['session_id']), incident['erroneous'])

    def test_disabled_history_blocks_undo_without_changing_data(self):
        disabled = MnemoRecovery(self.root, Encoder(), enable_history=False)
        with disabled.open(USER, create=True) as agent:
            disabled.write(agent, 2)
            before = disabled.inspect(agent.session_id)
            with self.assertRaises(HistoryUnavailableError):
                disabled.undo(agent.session_id, before['version'])
            self.assertEqual(disabled.inspect(agent.session_id), before)


class RecoveryStudioApiTests(IsolatedAsyncioTestCase):
    async def test_scripted_repair_via_studio_routes(self):
        with TemporaryDirectory() as directory:
            app = create_app(encoder_factory=Encoder, session_dir=directory)
            async with app.router.lifespan_context(app):
                created = await request(app, 'POST', SESSIONS, {'name': 'Scripted recovery test', 'persistent': True,
                                        'history_max_operations': 8, 'history_bytes': 6400000,
                                        'duplicate_policy': 'reuse'})
                self.assertEqual(created.status, 201)
                session = SESSIONS + '/' + created.body['session_id']
                previous = None
                version = created.headers['state-version']
                ids = []
                for i, (text, metadata) in enumerate(NOTES[:3]):
                    if previous:
                        removed = await request(app, 'DELETE', session + '/memories/' + previous + '?reversible=true',
                                                headers={'If-State-Version': version})
                        self.assertEqual(removed.status, 200)
                    added = await request(app, 'POST', session + '/memories', {'text': text, 'metadata': metadata},
                                          {'Idempotency-Key': str(i)})
                    self.assertEqual(added.status, 201)
                    previous, version = added.body['id'], added.headers['state-version']
                    ids.append(previous)
                bad = await request(app, 'POST', session + '/search', {'query': QUESTION, 'limit': 1})
                self.assertEqual(bad.body['results'][0]['id'], ids[2])
                events = await request(app, 'GET', session + '/events')
                self.assertTrue(any(e['node_id'] == ids[2] and e['type'] == 'memory_creation'
                                    for e in events.body['events']))
                stale = await request(app, 'POST', session + '/history/undo',
                                      headers={'If-State-Version': created.headers['state-version']})
                self.assertEqual(stale.body['code'], 'stale_state_version')
            app = create_app(encoder_factory=Encoder, session_dir=directory)
            async with app.router.lifespan_context(app):
                version = bad.headers['state-version']
                transitions = ('search', 'add', 'delete') if version != added.headers['state-version'] else ('add', 'delete')
                for operation in transitions:
                    reply = await request(app, 'POST', session + '/history/undo',
                                          headers={'If-State-Version': version})
                    self.assertEqual(reply.body['transition'], operation)
                    version = reply.headers['state-version']
                good = await request(app, 'POST', session + '/search', {'query': QUESTION, 'limit': 1})
                self.assertEqual(good.body['results'][0]['id'], ids[1])
                self.assertEqual(good.body['results'][0]['metadata'], NOTES[1][1])
                discarded = await request(app, 'GET', session + '/memories/' + ids[2])
                self.assertEqual(discarded.body['code'], 'memory_not_found')


class SQLiteReferenceTests(TestCase):
    def test_compensating_write_and_durable_receipts(self):
        from benchmarks import sqlite_recovery_reference as sqlite

        class FixtureEncoder(Encoder):
            def embed_chunks(self, text):
                return [self.embed(text)]

        with TemporaryDirectory() as directory:
            backend = sqlite.SQLiteReference(directory, FixtureEncoder())
            bad = sqlite.prepare(backend)
            self.assertEqual(bad['offending_event']['before']['metadata'], NOTES[1][1])
            with self.assertRaisesRegex(RuntimeError, 'Stale recovery state'):
                backend.write(sqlite.PRIMARY, *NOTES[1], 'invalid-restore', expected_version=1)
            self.assertEqual(backend.inspect(sqlite.PRIMARY), bad['erroneous'])
            repaired = sqlite.recover(sqlite.SQLiteReference(directory, FixtureEncoder()), bad)
            final = sqlite.verify(sqlite.SQLiteReference(directory, FixtureEncoder()))
            self.assertEqual(final['persisted'], repaired['restored'])
            self.assertEqual(final['host_context'][0]['metadata'], NOTES[1][1])
            self.assertEqual(final['isolated_context'][0]['metadata'], NOTES[3][1])
