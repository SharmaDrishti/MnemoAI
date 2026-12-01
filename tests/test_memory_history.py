"""Full-state regressions for metadata editing, deletion and bounded history."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mnemoai import (
    BudgetError, DuplicateMemoryError, HistoryUnavailableError, InvalidConfirmationError,
    MnemoCore, StateVersionError, UpdateUnavailableError,
)
from test_backend_ingestion import Encoder, NOTE, fail_after, state, store


HISTORY = {'history_max_operations': 16, 'history_bytes': 8_000_000}


def effective(memory):
    """Undo intentionally invalidates feedback and leaves retry receipts alone."""
    snapshot = state(memory)
    del snapshot['search'], snapshot['receipts']
    return snapshot


def complete(memory):
    return state(memory), memory.history_status(), memory.history_events()


class MemoryHistoryTests(unittest.TestCase):
    def test_add_compaction_undo_and_redo_restore_complete_states(self):
        encoder = Encoder()
        with store(encoder, active_bytes=76, compact_dormant=True, **HISTORY) as memory:
            mango = memory.add(NOTE, {'source': 'today'})
            before = effective(memory)
            printer = memory.add('The printer is noisy.', {'source': 'office'})
            after = effective(memory)
            self.assertEqual(memory.inspect(mango)['status'], 'dormant')
            self.assertEqual(memory.inspect(printer)['status'], 'active')
            self.assertEqual(memory.stats()['embedding_bytes'], 12)
            calls, version = encoder.calls, memory.state_version
            undone = memory.undo(expected_version=version)
            self.assertEqual((undone.operation, undone.transition), ('undo', 'add'))
            self.assertCountEqual(undone.affected_memory_ids, [mango, printer])
            self.assertEqual(effective(memory), before)
            self.assertTrue(undone.can_redo)
            redone = memory.redo(expected_version=undone.state_version)
            self.assertEqual(effective(memory), after)
            self.assertEqual(encoder.calls, calls)
            self.assertFalse(redone.can_redo)
            self.assertEqual([a.operation for a in memory.history_events()], ['undo', 'redo'])
            self.assertNotIn('undo', [e['type'] for e in memory.events()])

    def test_undo_eviction_restores_source_and_budget_at_sqlite_boundary(self):
        with store(total_bytes=115_000, active_bytes=76, compact_dormant=True, **HISTORY) as memory:
            mango = memory.add('mango ' + 'm' * 30_000, {'provenance': 'source'})
            before = effective(memory)
            printer = memory.add('printer ' + 'p' * 18_000)
            after = effective(memory)
            self.assertEqual([item['id'] for item in memory.list_memories()], [printer])
            self.assertTrue(any(e['type'] == 'permanent_deletion' and e['node_id'] == mango
                                for e in memory.events()))
            self.assertCountEqual(memory.undo().affected_memory_ids, [mango, printer])
            self.assertEqual(effective(memory), before)
            self.assertEqual(memory.inspect(mango)['metadata'], {'provenance': 'source'})
            memory.redo()
            self.assertEqual(effective(memory), after)
            self.assertLessEqual(memory.stats()['total_sqlite_bytes'], 115_000)
            self.assertLessEqual(memory.stats()['active_index_bytes'], 76)

    def test_reversible_deletion_of_active_and_compact_dormant_notes(self):
        for dormant in (False, True):
            with self.subTest(dormant=dormant), store(active_bytes=76, duplicate_policy='reuse', compact_dormant=True,
                                                     **HISTORY) as memory:
                mango = memory.add(NOTE, {'source': 'chat'}, occurrence_id='favorite')
                printer = memory.add('The printer is noisy.') if dormant else None
                self.assertEqual(memory.inspect(mango)['status'], 'dormant' if dormant else 'active')
                before = effective(memory)
                deleted = memory.delete_result(mango, reversible=True)
                after = effective(memory)
                self.assertEqual((deleted.operation, deleted.affected_memory_ids), ('delete', (mango,)))
                self.assertNotIn(mango, [item['id'] for item in memory.list_memories()])
                self.assertEqual(memory.db.execute(
                    "SELECT count(*) FROM keyword_index WHERE keyword_index MATCH 'mango'"
                ).fetchone()[0], 0)
                self.assertEqual(memory.stats()['embedding_bytes'], 12 if dormant else 0)
                if printer:
                    self.assertEqual(memory.inspect(printer)['status'], 'active')
                self.assertEqual(memory.undo().transition, 'delete')
                self.assertEqual(effective(memory), before)
                self.assertEqual(memory.add(NOTE, {'source': 'chat'}, occurrence_id='favorite'), mango)
                self.assertEqual(memory.redo().transition, 'delete')
                self.assertEqual(effective(memory), after)

    def test_hard_delete_purges_both_stacks_and_export_omits_live_source(self):
        with tempfile.TemporaryDirectory() as folder, store(**HISTORY) as memory:
            note = memory.add('secret phrase MangoZZ')
            memory.add('other')
            memory.undo()
            self.assertTrue(memory.history_status().can_redo)
            result = memory.delete_result(note)
            self.assertEqual(result.operation, 'erase')
            self.assertFalse(result.can_undo or result.can_redo)
            self.assertEqual([a.operation for a in memory.history_events()], ['undo', 'erase'])
            with self.assertRaises(KeyError):
                memory.inspect(note)
            with self.assertRaises(HistoryUnavailableError):
                memory.undo()
            path = Path(folder) / 'export.sqlite'
            memory.save(path)
            self.assertNotIn(b'secret phrase MangoZZ', path.read_bytes())

    def test_missing_delete_preserves_existing_branches_and_budgets(self):
        with store(**HISTORY) as memory:
            memory.add(NOTE)
            memory.undo()
            before = complete(memory)
            with self.assertRaises(KeyError):
                memory.delete('missing', reversible=True)
            with self.assertRaises(KeyError):
                memory.delete('missing')
            self.assertEqual(complete(memory), before)

    def test_metadata_update_undo_and_redo_preserve_exact_source_and_id(self):
        encoder = Encoder()
        with store(encoder, duplicate_policy='reuse', **HISTORY) as memory:
            mango = memory.add(NOTE, {'source': 'old'}, occurrence_id='one')
            before = effective(memory)
            calls = encoder.calls
            updated = memory.update(mango, metadata={'source': 'new'})
            after = effective(memory)
            self.assertEqual((updated.transition, updated.affected_memory_ids), ('update', (mango,)))
            self.assertEqual(memory.inspect(mango)['text'], NOTE)
            self.assertEqual(memory.inspect(mango)['metadata'], {'source': 'new'})
            self.assertEqual(memory.add(NOTE, {'source': 'new'}, occurrence_id='one'), mango)
            self.assertEqual(memory.undo().transition, 'update')
            self.assertEqual(effective(memory), before)
            self.assertEqual(memory.add(NOTE, {'source': 'old'}, occurrence_id='one'), mango)
            self.assertEqual(memory.redo().transition, 'update')
            self.assertEqual(effective(memory), after)
            self.assertEqual(encoder.calls, calls)
            hit = memory.search('mango').results[0]
            self.assertEqual(hit.id, mango)
            self.assertEqual(hit.metadata, {'source': 'new'})
            self.assertEqual(hit.source_spans[0]['turn_index'], 0)

    def test_update_no_op_collision_and_budget_failure_preserve_versions_and_state(self):
        with store(duplicate_policy='reuse', total_bytes=220_000, active_bytes=76, **HISTORY) as memory:
            first = memory.add(NOTE, {'source': {'a': 1, 'b': 2}})
            second = memory.add(NOTE, {'source': 'other'})
            before = complete(memory)
            no_op = memory.update(first, metadata={'source': {'b': 2, 'a': 1}})
            self.assertEqual(no_op.history_status, 'unchanged')
            with self.assertRaises(DuplicateMemoryError) as error:
                memory.update(first, metadata={'source': 'other'})
            self.assertEqual(error.exception.memory_id, second)
            with self.assertRaises(BudgetError):
                memory.update(first, metadata={'too_big': 'x' * 250_000})
            self.assertEqual(complete(memory), before)

    def test_confirm_use_and_recovery_history_replays_original_frames_without_inference(self):
        encoder = Encoder()
        with store(encoder, active_bytes=76, reinforcement=True, compact_dormant=True, **HISTORY) as memory:
            mango = memory.add(NOTE)
            memory.add('The printer is noisy.')
            pre_search = effective(memory)
            result, token = memory.search_with_receipt('mango tea')
            self.assertEqual(result.regeneration_count, 1)
            recovered = effective(memory)
            memory.confirm_use(mango, search_receipt=token, idempotency_key='use')
            confirmed = effective(memory)
            self.assertEqual(memory.inspect(mango)['recalls'], 1)
            self.assertEqual(memory.inspect(mango)['status'], 'active')
            calls = encoder.calls
            self.assertEqual(memory.undo().transition, 'confirm_use')
            self.assertEqual(effective(memory), recovered)
            self.assertEqual(memory.inspect(mango)['status'], 'dormant')
            self.assertTrue(memory.confirm_use_result(mango, search_receipt=token,
                                                     idempotency_key='use').replayed)
            with self.assertRaises(InvalidConfirmationError):
                memory.confirm_use(mango, search_receipt=token, idempotency_key='fresh')
            self.assertEqual(memory.undo().transition, 'search')
            self.assertEqual(effective(memory), pre_search)
            self.assertEqual(memory.redo().transition, 'search')
            self.assertEqual(effective(memory), recovered)
            self.assertEqual(memory.redo().transition, 'confirm_use')
            self.assertEqual(effective(memory), confirmed)
            self.assertEqual(encoder.calls, calls)

    def test_branching_and_milestone_2_no_ops_leave_retries_and_redo_correct(self):
        with store(duplicate_policy='reuse', **HISTORY) as memory:
            first = memory.add(NOTE, idempotency_key='first')
            second = memory.add('printer', idempotency_key='second')
            memory.undo()
            before = memory.history_status()
            self.assertEqual(memory.add(NOTE), first)
            self.assertTrue(memory.add_result('printer', idempotency_key='second').replayed)
            self.assertEqual(memory.history_status(), before)
            self.assertEqual([m['id'] for m in memory.list_memories()], [first])
            memory.add('different', idempotency_key='new-branch')
            with self.assertRaises(HistoryUnavailableError) as error:
                memory.redo()
            self.assertEqual(error.exception.code, 'nothing_to_redo')
            self.assertTrue(memory.add_result('printer', idempotency_key='second').replayed)
            self.assertNotIn(second, [m['id'] for m in memory.list_memories()])

    def test_search_without_database_writes_preserves_redo_and_control_audit_is_bounded(self):
        with store(**HISTORY) as memory:
            mango = memory.add(NOTE)
            memory.undo()
            before = memory.history_status()
            self.assertEqual(memory.search('empty').results, [])
            self.assertEqual(memory.history_status(), before)
            for _ in range(20):
                memory.redo()
                memory.undo()
            self.assertEqual(len(memory.history_events()), 32)
            self.assertEqual(memory.history_events()[-1].state_version, memory.state_version)
            self.assertLessEqual(memory.history_status().history_bytes, HISTORY['history_bytes'])
            self.assertEqual(memory.redo().affected_memory_ids, (mango,))

    def test_stale_version_and_scope_are_rejected_without_touching_history(self):
        with store(**HISTORY) as memory, store(**HISTORY) as other:
            prior = memory.state_version
            note = memory.add(NOTE)
            before = complete(memory)
            for expected in (prior, other.state_version, 'nonsense'):
                with self.assertRaises(StateVersionError):
                    memory.undo(expected_version=expected)
                with self.assertRaises(StateVersionError):
                    memory.update(note, metadata={}, expected_version=expected)
                with self.assertRaises(StateVersionError):
                    memory.delete(note, expected_version=expected)
            self.assertEqual(complete(memory), before)

    def test_interrupted_undo_and_failed_redo_keep_current_state_and_receipts(self):
        with store(**HISTORY) as memory:
            memory.add(NOTE, idempotency_key='initial')
            for operation, exception in ((memory.undo, KeyboardInterrupt),
                                         (memory.redo, sqlite3.OperationalError('fixture'))):
                before = complete(memory)
                original = memory._restore_operation
                attempts = []

                def fail_once(image):
                    original(image)
                    attempts.append(image)
                    if len(attempts) == 1:
                        raise exception

                with patch.object(memory, '_restore_operation', side_effect=fail_once):
                    with self.assertRaises(exception if isinstance(exception, type) else type(exception)):
                        operation()
                self.assertEqual(len(attempts), 2)
                self.assertEqual(complete(memory), before)
                operation()

    def test_failure_publishing_transition_rolls_back_image_and_stack(self):
        with store(**HISTORY) as memory:
            original = memory.add(NOTE)
            before = complete(memory)
            with fail_after(memory, '_record_transition', KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    memory.add('printer', idempotency_key='failed')
            self.assertEqual(complete(memory), before)
            self.assertEqual(memory.undo().affected_memory_ids, (original,))

    def test_history_disabled_and_too_small_reversible_delete_fail_without_mutation(self):
        for options, code in (({}, 'history_disabled'),
                              ({'history_max_operations': 3, 'history_bytes': 1_000}, 'history_capacity')):
            with self.subTest(code=code), store(**options) as memory:
                memory.search('empty')
                original = memory.add(NOTE)
                before = complete(memory)
                if code == 'history_capacity':
                    self.assertEqual(before[1].last_change, 'too_large')
                with self.assertRaises(HistoryUnavailableError) as unavailable:
                    memory.delete(original, reversible=True)
                self.assertEqual(unavailable.exception.code, code)
                self.assertEqual(complete(memory), before)

    def test_byte_and_operation_limits_prune_only_oldest_frames(self):
        for limits in ({'history_max_operations': 1, 'history_bytes': 8_000_000},
                       {'history_max_operations': 8, 'history_bytes': 130_000}):
            with self.subTest(limits=limits), store(**limits) as memory:
                first = memory.add(NOTE)
                before = effective(memory)
                memory.add('printer')
                status = memory.history_status()
                self.assertEqual((status.undo_count, status.last_change), (1, 'pruned'))
                self.assertEqual(status.combined_bytes, status.sqlite_bytes + status.history_bytes)
                self.assertLessEqual(status.history_bytes, status.history_byte_limit)
                self.assertLessEqual(status.combined_bytes, status.combined_byte_limit)
                memory.undo()
                self.assertEqual([item['id'] for item in memory.list_memories()], [first])
                self.assertEqual(effective(memory), before)
                with self.assertRaises(HistoryUnavailableError):
                    memory.undo()

    def test_oversized_ordinary_write_clears_discontinuous_history_and_surfaces_reason(self):
        with store(history_max_operations=8, history_bytes=130_000) as memory:
            old = memory.add(NOTE)
            self.assertTrue(memory.history_status().can_undo)
            memory.undo()
            self.assertTrue(memory.history_status().can_redo)
            large = memory.add('printer ' + 'p' * 30_000)
            info = memory.history_status()
            self.assertEqual(info.last_change, 'too_large')
            self.assertFalse(info.can_undo or info.can_redo)
            self.assertEqual([m['id'] for m in memory.list_memories()], [large])
            self.assertNotEqual(old, large)
            self.assertLessEqual(info.combined_bytes, info.combined_byte_limit)

    def test_history_opt_in_survives_load_but_history_and_versions_do_not(self):
        with tempfile.TemporaryDirectory() as folder, store(**HISTORY) as memory:
            note = memory.add(NOTE)
            old = memory.state_version
            path = Path(folder) / 'export.sqlite'
            memory.save(path)
            with MnemoCore.load(path, embedder=Encoder(), encoder_id=Encoder.identity) as restored:
                self.assertEqual(restored.inspect(note)['text'], NOTE)
                self.assertEqual(restored.history_status().history_operation_limit, HISTORY['history_max_operations'])
                self.assertEqual(restored.history_status().history_bytes, 0)
                self.assertFalse(restored.history_status().can_undo)
                self.assertEqual(restored.history_events(), ())
                with self.assertRaises(StateVersionError):
                    restored.delete(note, expected_version=old)

    def test_old_duplicate_hash_can_update_when_context_can_be_recovered(self):
        with tempfile.TemporaryDirectory() as folder, store(duplicate_policy='reuse', **HISTORY) as memory:
            old = memory.add(NOTE, {'label': 'old'})
            opaque = memory.add(NOTE, {'label': 'old'}, occurrence_id='private-context')
            path = Path(folder) / 'legacy.sqlite'
            memory.db.execute('ALTER TABLE api_identity DROP COLUMN context')
            memory.save(path)
            with MnemoCore.load(path, embedder=Encoder(), encoder_id=Encoder.identity) as restored:
                before = complete(restored)
                with self.assertRaises(UpdateUnavailableError):
                    restored.update(opaque, metadata={'label': 'edited'})
                self.assertEqual(complete(restored), before)
                restored.update(old, metadata={'label': 'edited'})
                self.assertEqual(restored.add(NOTE, {'label': 'edited'}), old)
                self.assertEqual(restored.add(NOTE, {'label': 'old'}, occurrence_id='private-context'), opaque)
