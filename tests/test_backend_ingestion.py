"""Regression tests for public operation receipts and complete rollback."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mnemoai import (
    BudgetError, DuplicateMemoryError, EncoderError, IdempotencyConflictError, InvalidConfirmationError,
    MnemoCore, ReceiptCapacityError, TransactionError,
)


NOTE = 'My favorite drink is mango tea.'


class Encoder:
    identity = 'milestone2-test'

    def __init__(self):
        self.calls = 0
        self.failure = None

    def embed(self, text):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return [1.0, 0.0] if 'mango' in text.casefold() else [0.0, 1.0]


def store(encoder=None, **options):
    return MnemoCore(embedder=encoder or Encoder(), encoder_id=Encoder.identity, **options)


def state(memory):
    engine = memory._engine
    return {
        'image': memory.db.serialize(),
        'memories': memory.list_memories(),
        'stats': memory.stats(),
        'events': memory.events(),
        'index': [tuple(row) for row in memory.db.execute(
            "SELECT rowid FROM keyword_index WHERE keyword_index MATCH 'mango OR printer' ORDER BY rowid")],
        'references': memory.db.execute('PRAGMA foreign_key_check').fetchall(),
        'clock': engine.now,
        'pending': engine._pending,
        'counters': (engine.regeneration_count, engine.regeneration_seconds,
                     engine.regeneration_peak_bytes, engine.regeneration_candidate_bytes),
        'search': (memory._latest_search, set(engine.last_result_ids), memory._confirmed),
        'receipts': memory._receipts.copy(),
    }


@contextmanager
def fail_after(owner, method_name, exception, *, when=lambda *_: True):
    original = getattr(owner, method_name)

    def wrapped(*args, **kwargs):
        value = original(*args, **kwargs)
        if when(*args):
            raise exception
        return value

    with patch.object(owner, method_name, side_effect=wrapped):
        yield


class DuplicateTests(unittest.TestCase):
    def test_allow_retains_distinct_logical_ids(self):
        with store() as memory:
            first = memory.add(NOTE)
            second = memory.add_result(NOTE)
            self.assertNotEqual(first, second.id)
            self.assertEqual(second.status, 'created')
            self.assertEqual([m['id'] for m in memory.list_memories()], [first, second.id])

    def test_reuse_does_not_touch_clock_embedding_events_or_metadata(self):
        encoder = Encoder()
        with store(encoder, duplicate_policy='reuse') as memory:
            first = memory.add_result(NOTE, {'list': [1, 2], 'source': {'b': 2, 'a': 1}})
            before = state(memory)
            calls = encoder.calls
            reused = memory.add_result(NOTE, {'source': {'a': 1, 'b': 2}, 'list': [1, 2]})
            self.assertEqual((reused.status, reused.id), ('already_exists', first.id))
            self.assertEqual(encoder.calls, calls)
            self.assertEqual(state(memory), before)

    def test_distinct_metadata_occurrences_dates_exact_text_and_scopes(self):
        with store(duplicate_policy='reuse') as memory, store(duplicate_policy='reuse') as other:
            day = datetime(2024, 1, 1, tzinfo=timezone.utc)
            cases = [
                (NOTE, {}, {'timestamp': day}),
                (NOTE, {}, {'timestamp': day + timedelta(days=1)}),
                (NOTE, {'date': '2024-02-01'}, {}),
                (NOTE, {'date': '2024-02-02'}, {}),
                (NOTE, {}, {}),
                (NOTE, {}, {'occurrence_id': 'source-1'}),
                (NOTE, {}, {'occurrence_id': 'source-2'}),
                (NOTE.lower(), {}, {}),
                (' ' + NOTE, {}, {}),
                (NOTE.replace('mango tea', 'mango  tea'), {}, {}),
                ('Mango tea is my favorite drink.', {}, {}),
            ]
            ids = [memory.add(text, metadata, **options) for text, metadata, options in cases]
            self.assertEqual(len(set(ids)), len(cases))
            self.assertEqual(len(memory.list_memories()), len(cases))
            self.assertEqual(memory.add(NOTE, timestamp=day.astimezone(timezone(timedelta(hours=-5)))), ids[0])
            self.assertNotIn(other.add(NOTE), ids)

    def test_reject_and_readd_after_deletion(self):
        with store(duplicate_policy='reject') as memory:
            first = memory.add(NOTE)
            before = state(memory)
            with self.assertRaises(DuplicateMemoryError) as duplicate:
                memory.add(NOTE)
            self.assertEqual(duplicate.exception.memory_id, first)
            self.assertEqual(state(memory), before)
            memory.delete(first)
            self.assertNotEqual(memory.add(NOTE), first)
            self.assertEqual(memory.db.execute('SELECT count(*) FROM api_identity').fetchone()[0], 1)

    def test_keyed_rejection_replays_even_after_original_memory_is_deleted(self):
        with store(duplicate_policy='reject') as memory:
            first = memory.add(NOTE)
            with self.assertRaises(DuplicateMemoryError) as original:
                memory.add(NOTE, idempotency_key='rejected')
            self.assertFalse(original.exception.replayed)
            memory.delete(first)
            before = state(memory)
            with self.assertRaises(DuplicateMemoryError) as replay:
                memory.add(NOTE, idempotency_key='rejected')
            self.assertTrue(replay.exception.replayed)
            self.assertEqual(replay.exception.memory_id, first)
            with self.assertRaises(IdempotencyConflictError):
                memory.add('different', idempotency_key='rejected')
            self.assertEqual(state(memory), before)

    def test_policy_and_duplicate_identity_survive_snapshot_but_receipts_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'snapshot.sqlite'
            with store(duplicate_policy='reuse') as memory:
                note = memory.add(NOTE, occurrence_id='dated-event', idempotency_key='one')
                memory.save(path)
            with MnemoCore.load(path, embedder=Encoder(), encoder_id=Encoder.identity) as restored:
                self.assertEqual(restored.options['duplicate_policy'], 'reuse')
                result = restored.add_result(NOTE, occurrence_id='dated-event', idempotency_key='one')
                self.assertEqual((result.id, result.status, result.replayed), (note, 'already_exists', False))
                self.assertNotEqual(restored.add(NOTE), note)

    def test_previous_snapshot_without_duplicate_policy_loads_with_allow(self):
        with tempfile.TemporaryDirectory() as directory, store() as memory:
            path = Path(directory) / 'legacy.sqlite'
            first = memory.add(NOTE)
            memory.db.execute("""UPDATE settings SET value=json_remove(value, '$.duplicate_policy')
                                WHERE key='public_config'""")
            memory.save(path)
            with MnemoCore.load(path, embedder=Encoder(), encoder_id=Encoder.identity) as restored:
                self.assertEqual(restored.options['duplicate_policy'], 'allow')
                self.assertNotEqual(restored.add(NOTE), first)


class ReceiptTests(unittest.TestCase):
    def test_original_add_result_survives_deletion_and_operation_keys_are_scoped(self):
        with store(reinforcement=True) as memory:
            added = memory.add_result(NOTE, idempotency_key='same')
            before = state(memory)
            self.assertTrue(memory.add_result(NOTE, idempotency_key='same').replayed)
            with self.assertRaises(IdempotencyConflictError):
                memory.add_result(NOTE, occurrence_id='changed', idempotency_key='same')
            self.assertEqual(state(memory), before)
            _, receipt = memory.search_with_receipt('mango')
            self.assertEqual(memory.confirm_use_result(added.id, search_receipt=receipt,
                                                       idempotency_key='same').status, 'confirmed')
            memory.delete(added.id)
            erased = memory.add_result(NOTE, idempotency_key='same')
            self.assertEqual((erased.id, erased.status, erased.replayed), (added.id, 'created', True))
            self.assertEqual(memory.list_memories(), [])

    def test_capacity_fails_closed_before_encoder_without_forgetting_receipts(self):
        encoder = Encoder()
        with store(encoder) as memory, patch('mnemoai.core.RECEIPT_LIMIT', 1):
            result = memory.add_result(NOTE, idempotency_key='one')
            before, calls = state(memory), encoder.calls
            with self.assertRaises(ReceiptCapacityError):
                memory.add('new', idempotency_key='two')
            self.assertEqual(memory.add_result(NOTE, idempotency_key='one').id, result.id)
            self.assertEqual(state(memory), before)
            self.assertEqual(encoder.calls, calls)

    def test_confirm_is_bound_to_returned_ids_and_later_search_can_confirm_again(self):
        with store(reinforcement=True) as memory, store() as other:
            memory.add('The printer is noisy.')
            note = memory.add(NOTE)
            response, receipt = memory.search_with_receipt('mango tea', limit=1)
            self.assertEqual([hit.id for hit in response.results], [note])
            nonreturned = next(item['id'] for item in memory.list_memories() if item['id'] != note)
            before = state(memory)
            with self.assertRaises(InvalidConfirmationError):
                memory.confirm_use(nonreturned, search_receipt=receipt)
            _, foreign = other.search_with_receipt('mango')
            with self.assertRaises(InvalidConfirmationError):
                memory.confirm_use(note, search_receipt=foreign)
            with self.assertRaises(InvalidConfirmationError):
                memory.confirm_use(note, idempotency_key='key-without-receipt')
            self.assertEqual(state(memory), before)
            memory.confirm_use(note, search_receipt=receipt, idempotency_key='use-1')
            first = state(memory)
            replay = memory.confirm_use_result(note, search_receipt=receipt, idempotency_key='use-1')
            self.assertTrue(replay.replayed)
            self.assertEqual(state(memory), first)
            self.assertEqual(memory.confirm_use_result(note, search_receipt=receipt,
                                                       idempotency_key='different').status, 'already_confirmed')
            memory.confirm_use(note)
            self.assertEqual(memory.inspect(note)['recalls'], 1)
            _, later = memory.search_with_receipt('mango')
            with self.assertRaises(InvalidConfirmationError):
                memory.confirm_use(note, search_receipt=receipt)
            self.assertTrue(memory.confirm_use_result(note, search_receipt=receipt,
                                                      idempotency_key='use-1').replayed)
            memory.confirm_use(note, search_receipt=later, idempotency_key='use-2')
            self.assertEqual(memory.inspect(note)['recalls'], 2)
            self.assertEqual(sum(event['type'] == 'reinforcement' for event in memory.events()), 2)


class TransactionTests(unittest.TestCase):
    def test_encoder_failure_before_insert_rolls_back_and_key_can_retry(self):
        encoder = Encoder()
        with store(encoder) as memory:
            memory.add(NOTE)
            before = state(memory)
            encoder.failure = RuntimeError('private fixture')
            with self.assertRaises(EncoderError):
                memory.add('printer', idempotency_key='retry')
            self.assertEqual(state(memory), before)
            encoder.failure = None
            memory.add('printer', idempotency_key='retry')
            self.assertEqual(len(memory.list_memories()), 2)

    def test_invalid_encoder_output_cannot_store_or_return_a_memory(self):
        encoder = Encoder()
        with store(encoder) as memory:
            memory.add(NOTE)
            before = state(memory)
            with patch.object(encoder, 'embed', return_value=[float('nan'), 0.0]):
                with self.assertRaises(EncoderError):
                    memory.add('printer', idempotency_key='retry')
                with self.assertRaises(EncoderError):
                    memory.search('mango')
            self.assertEqual(state(memory), before)

    def test_add_interrupt_after_engine_commit_before_public_metadata(self):
        with store(duplicate_policy='reuse') as memory:
            memory.add(NOTE)
            memory.search('mango')
            before = state(memory)
            with fail_after(memory._engine, 'add', KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    memory.add('printer', idempotency_key='retry')
            self.assertEqual(state(memory), before)
            memory.add('printer', idempotency_key='retry')
            self.assertEqual(len(memory.list_memories()), 2)

    def test_add_failures_during_compaction_events_and_receipt_recording(self):
        for component, operation, exception, predicate in [
            ('engine', '_compact', KeyboardInterrupt, lambda *_: True),
            ('engine', '_event', sqlite3.OperationalError('event write'), lambda kind, *_: kind == 'memory_creation'),
            ('public', '_record_receipt', KeyboardInterrupt, lambda *_: True),
        ]:
            with self.subTest(operation=operation), store(active_bytes=76, duplicate_policy='reuse') as memory:
                mango = memory.add(NOTE)
                before = state(memory)
                owner = memory._engine if component == 'engine' else memory
                with fail_after(owner, operation, exception, when=predicate):
                    with self.assertRaises(exception if isinstance(exception, type) else type(exception)):
                        memory.add('printer', idempotency_key='retry')
                self.assertEqual(state(memory), before)
                printer = memory.add('printer', idempotency_key='retry')
                self.assertEqual(memory.inspect(mango)['status'], 'dormant')
                self.assertEqual(memory.inspect(printer)['status'], 'active')
                self.assertLessEqual(memory.stats()['active_index_bytes'], 76)

    def test_real_budget_failure_after_pressure_restores_source_index_and_receipt(self):
        with store(total_bytes=220_000, active_bytes=76, duplicate_policy='reuse') as memory:
            memory.add(NOTE)
            before = state(memory)
            with self.assertRaises(BudgetError):
                memory.add('printer', {'large': 'x' * 250_000}, idempotency_key='retry')
            self.assertEqual(state(memory), before)
            memory.add('printer', idempotency_key='retry')
            self.assertLessEqual(memory.stats()['total_sqlite_bytes'], 220_000)
            self.assertEqual(memory.search('mango').results[0].metadata, {})

    def test_failed_confirmation_after_reactivation_and_second_regeneration_roll_back(self):
        fixtures = ('mango tea is in drawer one', 'mango tea is in drawer two', 'printer')
        with store(active_bytes=76, reinforcement=True, compact_dormant=True) as memory:
            ids = [memory.add(text) for text in fixtures]
            before = state(memory)
            encode = memory._engine._encode
            attempts = []

            def fail_second(payload, identity):
                attempts.append(identity)
                if len(attempts) == 2:
                    raise KeyboardInterrupt
                return encode(payload, identity)

            with patch.object(memory._engine, '_encode', side_effect=fail_second):
                with self.assertRaises(KeyboardInterrupt):
                    memory.search_with_receipt('mango tea')
            self.assertEqual(len(attempts), 2)
            self.assertEqual(state(memory), before)

            result, receipt = memory.search_with_receipt('mango tea')
            self.assertIn(ids[0], [hit.id for hit in result.results])
            self.assertEqual(memory.inspect(ids[0])['status'], 'dormant')
            before = state(memory)
            with fail_after(memory._engine, 'confirm_use', sqlite3.OperationalError('post-confirm')):
                with self.assertRaises(sqlite3.OperationalError):
                    memory.confirm_use(ids[0], search_receipt=receipt, idempotency_key='use')
            self.assertEqual(state(memory), before)
            memory.confirm_use(ids[0], search_receipt=receipt, idempotency_key='use')
            self.assertEqual(memory.inspect(ids[0])['recalls'], 1)
            self.assertEqual(memory.inspect(ids[0])['status'], 'active')

    def test_failed_delete_restores_text_and_fts(self):
        with store(duplicate_policy='reuse') as memory:
            note = memory.add(NOTE)
            _, receipt = memory.search_with_receipt('mango')
            before = state(memory)
            with fail_after(memory._engine, 'delete', KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    memory.delete(note)
            self.assertEqual(state(memory), before)
            memory.confirm_use(note, search_receipt=receipt)

    def test_rollback_failure_quarantines_store(self):
        with store() as memory:
            memory.add(NOTE)
            with fail_after(memory._engine, 'add', KeyboardInterrupt):
                with patch.object(memory, '_restore_operation', side_effect=KeyboardInterrupt):
                    with self.assertRaises(TransactionError):
                        memory.add('printer', idempotency_key='retry')
            for operation in (memory.list_memories, memory.stats, memory.events, lambda: memory.add('printer')):
                with self.assertRaisesRegex(TransactionError, 'rollback failed'):
                    operation()

    def test_incomplete_snapshot_is_rejected_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as directory, store() as memory:
            snapshot = Path(directory) / 'broken.sqlite'
            memory.add(NOTE)
            memory.save(snapshot)
            with sqlite3.connect(snapshot) as db:
                db.execute('DROP TABLE api_metadata')
            before = snapshot.read_bytes()
            with self.assertRaisesRegex(ValueError, 'schema'):
                MnemoCore.load(snapshot, embedder=Encoder(), encoder_id=Encoder.identity)
            self.assertEqual(snapshot.read_bytes(), before)
