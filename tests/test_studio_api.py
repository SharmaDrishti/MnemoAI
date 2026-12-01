"""FastAPI contract tests over ASGI. No socket, model download or HTTP client required."""
import asyncio
from dataclasses import dataclass
import json
import sqlite3
import unittest
from unittest.mock import patch

try:
    from fastapi.responses import JSONResponse
except ModuleNotFoundError as exc:
    if exc.name != 'fastapi':
        raise
    raise unittest.SkipTest('Install studio/backend/requirements.txt for API contract tests') from exc

from mnemoai import MnemoCore
from studio.backend.main import create_app
from test_backend_ingestion import Encoder, NOTE


SESSIONS = '/api/v1/sessions'


@dataclass
class Reply:
    status: int
    headers: dict
    body: object


async def request(app, method, path, body=None, headers=None):
    """Send an HTTP request through routing, middleware and validation in process."""
    path, _, query = path.partition('?')
    payload = b'' if body is None else json.dumps(body).encode()
    headers = {**(headers or {})}
    if body is not None:
        headers['content-type'] = 'application/json'
    scope = {
        'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
        'http_version': '1.1', 'method': method, 'scheme': 'http',
        'path': path, 'raw_path': path.encode(), 'query_string': query.encode(), 'root_path': '',
        'headers': [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        'client': ('127.0.0.1', 50100), 'server': ('test', 80),
    }
    sent, messages = False, []

    async def receive():
        nonlocal sent
        if sent:
            # A server keeps the request open until the response completes.
            await asyncio.Future()
        sent = True
        await asyncio.sleep(0)
        return {'type': 'http.request', 'body': payload, 'more_body': False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    start = next(m for m in messages if m['type'] == 'http.response.start')
    data = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    return Reply(start['status'], {k.decode(): v.decode() for k, v in start['headers']},
                 json.loads(data) if data else None)


class StudioApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.encoder = Encoder()
        self.app = create_app(encoder_factory=lambda: self.encoder)

        @self.app.middleware('http')
        async def fail_only_events(req, next_handler):
            if req.url.path.endswith('/events') and req.headers.get('X-Test-Fail-Events') == 'yes':
                return JSONResponse(status_code=503, content={'detail': 'Injected refresh failure'})
            return await next_handler(req)

        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.addAsyncCleanup(self.lifespan.__aexit__, None, None, None)

    async def session(self, **options):
        response = await request(self.app, 'POST', SESSIONS, options)
        self.assertEqual(response.status, 201, response.body)
        return SESSIONS + '/' + response.body['session_id']

    async def post(self, path, body=None, key=None, receipt=None):
        headers = {}
        if key is not None:
            headers['Idempotency-Key'] = key
        if receipt is not None:
            headers['Search-Receipt'] = receipt
        return await request(self.app, 'POST', path, body, headers)

    async def states(self, scope):
        saved = await request(self.app, 'GET', scope)
        history = await request(self.app, 'GET', scope + '/events')
        self.assertEqual((saved.status, history.status), (200, 200))
        return saved.body, history.body['events']

    async def test_default_and_unkeyed_reuse_preserve_the_legacy_memory_shape(self):
        scope = await self.session()
        first = await self.post(scope + '/memories', {'text': NOTE, 'metadata': {'public': 'yes'}})
        second = await self.post(scope + '/memories', {'text': NOTE, 'metadata': {'public': 'yes'}})
        self.assertEqual(first.status, 201)
        self.assertEqual(first.headers['operation-status'], 'created')
        self.assertEqual(set(first.body), {'id', 'text', 'metadata', 'status', 'accessibility',
                                           'storage_strength', 'importance', 'last_activation', 'recalls'})
        self.assertNotEqual(first.body['id'], second.body['id'])
        self.assertEqual(len((await self.states(scope))[0]['memories']), 2)

        reuse = await self.session(duplicate_policy='reuse')
        saved = await self.post(reuse + '/memories', {'text': NOTE, 'metadata': {'b': 1, 'a': 2}})
        before = await self.states(reuse)
        found = await self.post(reuse + '/memories', {'text': '  ' + NOTE + '\n', 'metadata': {'a': 2, 'b': 1}})
        self.assertEqual((found.status, found.headers['operation-status'], found.body),
                         (200, 'already_exists', saved.body))
        self.assertEqual(await self.states(reuse), before)
        variants = [
            {'text': NOTE, 'metadata': {'b': 1, 'a': 3}},
            {'text': NOTE, 'metadata': {'b': 1, 'a': 2}, 'occurrence_id': 'May appointment'},
            {'text': NOTE, 'metadata': {'b': 1, 'a': 2}, 'occurrence_id': 'June appointment'},
            {'text': NOTE, 'metadata': {'date': '2026-03-01'}},
            {'text': NOTE, 'metadata': {'date': '2026-04-01'}},
            {'text': NOTE.lower(), 'metadata': {'b': 1, 'a': 2}},
        ]
        for variant in variants:
            self.assertEqual((await self.post(reuse + '/memories', variant)).status, 201)
        self.assertEqual(len((await self.states(reuse))[0]['memories']), 7)

    async def test_reject_reports_existing_id_and_preserves_state(self):
        scope = await self.session(duplicate_policy='reject')
        first = await self.post(scope + '/memories', {'text': NOTE})
        before, calls = await self.states(scope), self.encoder.calls
        duplicate = await self.post(scope + '/memories', {'text': NOTE}, key='duplicate')
        self.assertEqual((duplicate.status, duplicate.body['code'], duplicate.body['id']),
                         (409, 'duplicate_rejected', first.body['id']))
        replay = await self.post(scope + '/memories', {'text': NOTE}, key='duplicate')
        self.assertEqual(replay.body, duplicate.body)
        self.assertEqual(replay.headers['idempotency-replayed'], 'true')
        self.assertEqual(await self.states(scope), before)
        self.assertEqual(self.encoder.calls, calls)

    async def test_lost_response_and_failed_optional_refresh_do_not_repeat_write(self):
        scope = await self.session()
        await self.post(scope + '/memories', {'text': NOTE}, key='lost-response')
        view = await request(self.app, 'GET', scope)
        failed = await request(self.app, 'GET', scope + '/events', headers={'X-Test-Fail-Events': 'yes'})
        self.assertEqual((view.status, failed.status), (200, 503))
        retry = await self.post(scope + '/memories', {'text': NOTE}, key='lost-response')
        self.assertEqual(retry.status, 201)
        self.assertEqual(retry.body, {'id': view.body['memories'][0]['id'], 'status': 'created'})
        self.assertEqual(retry.headers['idempotency-replayed'], 'true')
        final, events = await self.states(scope)
        self.assertEqual(final, view.body)
        self.assertEqual([e['type'] for e in events], ['memory_creation'])
        self.assertEqual(self.encoder.calls, 1)

    async def test_overlapping_adds_same_key_commit_one_effect_and_conflicting_payload_is_rejected(self):
        scope = await self.session()
        replies = await asyncio.gather(
            *(self.post(scope + '/memories', {'text': NOTE}, key='concurrent') for _ in range(8)),
            self.post(scope + '/memories', {'text': 'different'}, key='concurrent'),
        )
        successful = [r for r in replies if r.status == 201]
        conflicts = [r for r in replies if r.status == 409]
        self.assertTrue(successful)
        self.assertTrue(conflicts)
        self.assertEqual(len({r.body['id'] for r in successful}), 1)
        self.assertEqual(sum('idempotency-replayed' not in r.headers for r in successful), 1)
        self.assertTrue(all(r.body['code'] == 'idempotency_conflict' for r in conflicts))
        saved, events = await self.states(scope)
        self.assertEqual(len(saved['memories']), 1)
        self.assertEqual([e['type'] for e in events], ['memory_creation'])
        self.assertEqual(self.encoder.calls, 1)

    async def test_same_key_across_sessions_and_receipt_cannot_cross_scopes(self):
        a = await self.session()
        b = await self.session()
        first, second = [await self.post(scope + '/memories', {'text': NOTE}, key='same')
                         for scope in (a, b)]
        self.assertNotEqual(first.body['id'], second.body['id'])
        foreign = await self.post(a + '/search', {'query': 'mango'})
        await self.post(b + '/search', {'query': 'mango'})
        before = await self.states(b)
        wrong_scope = await self.post(b + '/memories/' + second.body['id'] + '/confirm-use',
                                      key='same', receipt=foreign.headers['search-receipt'])
        missing = await self.post(b + '/memories/' + first.body['id'] + '/confirm-use')
        self.assertEqual((wrong_scope.status, wrong_scope.body['code']), (409, 'invalid_confirmation'))
        self.assertEqual((missing.status, missing.body['code']), (404, 'memory_not_found'))
        self.assertEqual(await self.states(b), before)

    async def test_confirmation_replays_and_new_search_return_distinct_confirmations(self):
        scope = await self.session(reinforcement=True)
        memory = await self.post(scope + '/memories', {'text': NOTE})
        url = scope + '/memories/' + memory.body['id'] + '/confirm-use'
        initial_search = await self.post(scope + '/search', {'query': 'mango', 'limit': 1})
        self.assertEqual(set(initial_search.body), {'results', 'fallback', 'fallback_reasons',
                                                    'regeneration_count', 'regeneration_seconds'})
        receipt = initial_search.headers['search-receipt']
        without = await self.post(url, key='no-receipt')
        self.assertEqual((without.status, without.body['code']), (409, 'invalid_confirmation'))
        replies = await asyncio.gather(*(self.post(url, key='confirmed', receipt=receipt) for _ in range(6)))
        self.assertTrue(all(r.body == {'id': memory.body['id'], 'status': 'confirmed'} for r in replies))
        self.assertEqual(sum('idempotency-replayed' not in r.headers for r in replies), 1)
        same_search = await self.post(url, key='another-key', receipt=receipt)
        self.assertEqual(same_search.body['status'], 'already_confirmed')
        legacy = await self.post(url)
        self.assertEqual(set(legacy.body), {'memory', 'stats'})
        self.assertEqual(legacy.body['memory']['recalls'], 1)
        later = await self.post(scope + '/search', {'query': 'mango'})
        stale = await self.post(url, receipt=receipt)
        self.assertEqual((stale.status, stale.body['code']), (409, 'invalid_confirmation'))
        prior = await self.post(url, key='confirmed', receipt=receipt)
        self.assertEqual(prior.headers['idempotency-replayed'], 'true')
        changed = await self.post(url, key='confirmed', receipt=later.headers['search-receipt'])
        self.assertEqual((changed.status, changed.body['code']), (409, 'idempotency_conflict'))
        await self.post(url, key='later', receipt=later.headers['search-receipt'])
        final, events = await self.states(scope)
        self.assertEqual(final['memories'][0]['recalls'], 2)
        self.assertEqual(sum(e['type'] == 'reinforcement' for e in events), 2)

    async def test_receipts_preserve_compact_dormant_recovery_and_source_provenance(self):
        scope = await self.session(total_bytes=220_000, active_bytes=76, reinforcement=True, compact_dormant=True)
        first = await self.post(scope + '/memories', {'text': NOTE, 'metadata': {'source': 'test'}})
        second = await self.post(scope + '/memories', {'text': 'The printer is noisy.'})
        dormant, _ = await self.states(scope)
        identity = first.body['id']
        by_id = {m['id']: m for m in dormant['memories']}
        self.assertEqual(by_id[identity]['status'], 'dormant')
        self.assertEqual(by_id[second.body['id']]['status'], 'active')
        self.assertEqual(dormant['stats']['embedding_bytes'], 12)
        search = await self.post(scope + '/search', {'query': 'mango tea', 'limit': 1})
        self.assertEqual(search.body['regeneration_count'], 1)
        hit = search.body['results'][0]
        self.assertEqual((hit['id'], hit['metadata']), (identity, {'source': 'test'}))
        self.assertIn(NOTE, hit['text'])
        self.assertEqual(hit['source_spans'][0]['turn_index'], 0)
        endpoint = scope + '/memories/' + identity + '/confirm-use'
        for _ in range(2):
            await self.post(endpoint, key='use', receipt=search.headers['search-receipt'])
        final, events = await self.states(scope)
        self.assertEqual(final['memories'][0]['status'], 'active')
        self.assertEqual(final['memories'][0]['recalls'], 1)
        self.assertLessEqual(final['stats']['active_index_bytes'], 76)
        self.assertLessEqual(final['stats']['total_sqlite_bytes'], 220_000)
        self.assertEqual(sum(e['type'] == 'recovery' for e in events), 1)
        self.assertEqual(sum(e['type'] == 'reactivation' for e in events), 1)

    async def test_input_storage_encoder_and_transaction_errors_are_distinct_and_redacted(self):
        scope = await self.session(total_bytes=220_000, active_bytes=76)
        before = await self.states(scope)
        invalid = await self.post(scope + '/memories', {'text': NOTE, 'metadata': 'private metadata'})
        self.assertEqual((invalid.status, invalid.body['code']), (422, 'invalid_input'))
        self.assertNotIn('private metadata', str(invalid.body))
        invalid_key = await self.post(scope + '/memories', {'text': NOTE}, key='x' * 129)
        self.assertEqual((invalid_key.status, invalid_key.body['code']), (422, 'invalid_input'))
        self.encoder.failure = RuntimeError('private engine details')
        failed = await self.post(scope + '/memories', {'text': NOTE}, key='retry')
        self.encoder.failure = None
        self.assertEqual((failed.status, failed.body['code']), (503, 'encoder_failure'))
        self.assertNotIn('private engine details', str(failed.body))
        with patch.object(MnemoCore, '_commit_operation', side_effect=sqlite3.OperationalError('private SQL')):
            failed = await self.post(scope + '/memories', {'text': NOTE}, key='retry')
        self.assertEqual((failed.status, failed.body['code']), (500, 'transaction_failure'))
        self.assertNotIn('private SQL', str(failed.body))
        budget = await self.post(scope + '/memories', {'text': NOTE, 'metadata': {'large': 'x' * 250_000}}, key='retry')
        self.assertEqual((budget.status, budget.body['code']), (409, 'storage_constraint'))
        self.assertEqual(await self.states(scope), before)
        good = await self.post(scope + '/memories', {'text': NOTE}, key='retry')
        self.assertEqual(good.status, 201)
        self.assertEqual(len((await self.states(scope))[0]['memories']), 1)

    async def test_reset_discards_live_receipts_and_erased_text_is_never_replayed(self):
        scope = await self.session()
        original = await self.post(scope + '/memories', {'text': NOTE}, key='reset')
        self.assertNotIn(NOTE, str(original.body))
        closed = await request(self.app, 'DELETE', scope)
        self.assertEqual(closed.status, 204)
        lost_scope = await self.post(scope + '/memories', {'text': NOTE}, key='reset')
        self.assertEqual(lost_scope.status, 404)
        replacement = await self.session()
        fresh = await self.post(replacement + '/memories', {'text': NOTE}, key='reset')
        self.assertNotEqual(original.body['id'], fresh.body['id'])
        self.assertNotIn('idempotency-replayed', fresh.headers)
