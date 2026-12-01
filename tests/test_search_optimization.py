"""Behavioral equivalents for optimized ranking, recovery and checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from mnemoai import EncoderError, MnemoCore, SessionStore
from mnemoai.stage_a_correction import _prepare_windows, _rank_windows
from test_backend_ingestion import Encoder, state, store


def stable(response):
    return response.results, response.fallback, response.fallback_reasons


class SearchOptimizationTests(unittest.TestCase):
    def seed(self, folder):
        path = Path(folder) / 'fixture.sqlite'
        with store(active_bytes=76, history_bytes=4_000_000, history_max_operations=4,
                   reinforcement=True, compact_dormant=True) as memory:
            ids = [memory.add(f'Mango tea is contained in box {i}.') for i in range(3)]
            memory.add('Office printer is noisy.')
            memory.save(path)
        return path, ids

    def load(self, snapshot, encoder, capacity=0):
        return MnemoCore.load(snapshot, embedder=encoder, encoder_id=Encoder.identity,
                              regeneration_cache_bytes=capacity)

    def test_repeat_reuses_exact_candidates_and_keeps_vectors_dormant(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            encoder = Encoder()
            with self.load(path, Encoder()) as original, self.load(path, encoder, 4096) as optimized:
                scalar = original.search('mango tea')
                first = optimized.search('mango tea')
                self.assertEqual(stable(scalar), stable(first))
                self.assertEqual(first.regeneration_count, 3)
                calls = encoder.calls
                repeat = optimized.search('mango tea')
                self.assertEqual(stable(first), stable(repeat))
                self.assertEqual(repeat.regeneration_count, 0)
                self.assertEqual(encoder.calls - calls, 1)
                status = optimized.regeneration_cache_status()
                self.assertEqual((status['entries'], status['hits']), (3, 3))
                self.assertLessEqual(status['bytes'], status['byte_limit'])
                self.assertTrue(all(optimized.inspect(i)['status'] == 'dormant' for i in ids))
                self.assertEqual(original.stats()['embedding_bytes'], optimized.stats()['embedding_bytes'])

    def test_small_cache_limit_and_candidate_changes(self):
        with TemporaryDirectory() as root:
            path, _ = self.seed(root)
            with self.load(path, Encoder(), 365) as memory:
                memory.search('mango tea')
                self.assertEqual(memory.regeneration_cache_status()['entries'], 1)
                retry = memory.search('mango tea')
                self.assertEqual(retry.regeneration_count, 2)
                self.assertEqual(memory.regeneration_cache_status()['hits'], 1)
                memory.search('office printer')
                self.assertEqual(memory.regeneration_cache_status()['entries'], 0)
                self.assertEqual(memory.search('mango tea').regeneration_count, 3)

    def test_write_undo_and_failure_purge_cache_and_restore_state(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            encoder = Encoder()
            with self.load(path, encoder, 4096) as memory:
                memory.search('mango tea')
                memory.update(ids[0], metadata={'label': 'updated'})
                self.assertEqual(memory.regeneration_cache_status()['entries'], 0)
                memory.search('mango tea')
                memory.undo()
                self.assertEqual(memory.regeneration_cache_status()['entries'], 0)
                memory.search('mango tea')
                initial = state(memory), memory.history_status(), memory.history_events()
                with patch.object(memory._engine, '_event', side_effect=sqlite3.OperationalError('write failed')):
                    with self.assertRaises(sqlite3.OperationalError):
                        memory.search('mango tea')
                self.assertEqual(initial, (state(memory), memory.history_status(), memory.history_events()))
                self.assertEqual(memory.regeneration_cache_status()['entries'], 0)
                encoder.failure = RuntimeError('offline')
                with self.assertRaises(EncoderError):
                    memory.search('mango tea')
                self.assertEqual(initial, (state(memory), memory.history_status(), memory.history_events()))

    def test_confirm_uses_scalar_encoder_and_erased_candidate_cannot_reappear(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            encoder = Encoder()
            with self.load(path, encoder, 4096) as memory:
                _, receipt = memory.search_with_receipt('mango tea')
                calls = encoder.calls
                memory.confirm_use(ids[0], search_receipt=receipt, idempotency_key='confirm')
                self.assertEqual(encoder.calls - calls, 1)
                self.assertEqual(memory.regeneration_cache_status()['entries'], 0)
                memory.delete(ids[0])
                self.assertNotIn(ids[0], {r.id for r in memory.search('mango tea').results})

    def test_cache_isolation_restart_and_durable_undo_redo(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            encoder = Encoder()
            options = dict(embedder=encoder, encoder_id=Encoder.identity)
            registry = SessionStore(root)
            with self.load(path, encoder, 4096) as memory:
                memory.search('mango tea')
                scope = registry.create(memory)
                self.assertGreater(memory.regeneration_cache_status()['bytes'], 0)
                with self.load(path, encoder, 4096) as independent:
                    self.assertEqual(independent.regeneration_cache_status()['entries'], 0)
                    self.assertEqual(independent.search('mango tea').regeneration_count, 3)
            with registry.open(scope, **options) as memory:
                result, receipt = memory.search_with_receipt('mango tea')
                self.assertEqual(result.regeneration_count, 3)
                self.assertEqual(memory.regeneration_cache_status()['byte_limit'], 0)
                memory.confirm_use(ids[0], search_receipt=receipt, idempotency_key='confirmed')
                after = memory.db.serialize()
            with SessionStore(root).open(scope, **options) as memory:
                self.assertEqual(memory.undo().transition, 'confirm_use')
                self.assertEqual(memory.redo().transition, 'confirm_use')
                self.assertEqual(memory.db.serialize(), after)
                self.assertTrue(memory.confirm_use_result(ids[0], search_receipt=receipt,
                                                          idempotency_key='confirmed').replayed)

    def test_cache_prunes_candidate_evicted_during_budget_enforcement(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            with self.load(path, Encoder(), 4096) as memory:
                memory.search('mango tea')
                engine = memory._engine
                enforce = engine._enforce_total

                def enforce_then_evict():
                    enforce()
                    # Apply deletion at the same post-ranking budget boundary.
                    if engine.regeneration_cache_status()['hits'] and memory.db.execute(
                            'SELECT 1 FROM units WHERE memory_id=?', (ids[0],)).fetchone():
                        engine._delete(ids[0], 'total_storage_pressure')

                with patch.object(engine, '_enforce_total', side_effect=enforce_then_evict):
                    result = memory.search('mango tea')
                self.assertNotIn(ids[0], {r.id for r in result.results})
                self.assertEqual(memory.regeneration_cache_status()['entries'], 2)

    def test_concurrent_durable_search_and_mutation_commit_consistently(self):
        with TemporaryDirectory() as root:
            path, ids = self.seed(root)
            registry = SessionStore(root)
            with self.load(path, Encoder()) as memory:
                scope = registry.create(memory)
            gate = Barrier(2)

            def search():
                gate.wait(timeout=3)
                with SessionStore(root).open(scope, embedder=Encoder(), encoder_id=Encoder.identity) as memory:
                    return memory.search('mango tea')

            def mutation():
                gate.wait(timeout=3)
                with SessionStore(root).open(scope, embedder=Encoder(), encoder_id=Encoder.identity) as memory:
                    return memory.add('Accounts printer', idempotency_key='new')

            with ThreadPoolExecutor(max_workers=2) as workers:
                searched = workers.submit(search)
                added = workers.submit(mutation)
                self.assertTrue({r.id for r in searched.result().results} & set(ids))
                new_id = added.result()
            with registry.open(scope, embedder=Encoder(), encoder_id=Encoder.identity) as memory:
                self.assertEqual(memory.inspect(new_id)['text'], 'Accounts printer')
                self.assertEqual(memory.stats()['active_sessions'], 1)
                self.assertLessEqual(memory.stats()['total_sqlite_bytes'], memory.options['total_bytes'])

    def test_prepared_windows_preserve_utf8_ties_order_and_packing(self):
        rows = [
            {'seq': 0, 'memory_id': 'a', 'payload': 'mango 🍵 ' * 3},
            {'seq': 1, 'memory_id': 'b', 'payload': 'mango mango mango'},
        ]
        scores = [0.4, 0.4]
        kwargs = dict(limit=5, output_budget=37, window_bytes=11)
        recomputed = _rank_windows(rows, 'mango', scores, **kwargs)
        combined = _prepare_windows(rows[:1], 11) + _prepare_windows(rows[1:], 11)
        reused = _rank_windows(rows, 'mango', scores, prepared=combined, **kwargs)
        self.assertEqual(reused, recomputed)

    def test_active_windows_are_prepared_once_even_when_fallback_reranks(self):
        with store(active_bytes=76) as memory:
            memory.add('Mango tea is in the kitchen.')
            memory.add('Office printer is noisy.')
            with patch('mnemoai.reversible._prepare_windows', wraps=_prepare_windows) as prepared:
                result = memory.search('mango tea')
            self.assertTrue(result.fallback)
            self.assertEqual(len(prepared.call_args_list), 2)
            active_ids, dormant_ids = [{row['memory_id'] for row in call.args[0]}
                                       for call in prepared.call_args_list]
            self.assertFalse(active_ids & dormant_ids)
