import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mnemoai import InvalidConfirmationError, MnemoCore, ScopeBusyError
from mnemoai.agent import AgentMemory
from mnemoai.reversible import _rank_windows, _unit_scores
from test_backend_ingestion import state


class Encoder:
    def embed(self, text):
        return [1.0, 0.0] if 'mango' in text.lower() else [0.0, 1.0]


OPTIONS = {'embedder': Encoder(), 'encoder_id': 'agent-test-v1'}


class AgentIntegrationTests(unittest.TestCase):
    def test_retrieve_select_confirm_restart_and_isolate(self):
        with tempfile.TemporaryDirectory() as root:
            select = lambda message, _: message.removeprefix('save ') if message.startswith('save ') else None
            with AgentMemory.open(root, 'alice', select=select, reinforcement=True, **OPTIONS) as agent:
                turn = agent.ask('save mango tea', lambda request: 'okay' if not request.memories else 'unexpected')
                self.assertEqual(turn.answer, 'okay')
                turn = agent.ask('mango', lambda request: json.loads(request.context_json())[0]['text'])
                identity = turn.request.memories[0][0]
                self.assertIn('mango tea', turn.answer)
                agent.confirm_use(turn, identity)
                agent.confirm_use(turn, identity)
                agent.ask('hello', lambda request: 'hello')
                with self.assertRaises(ValueError):
                    agent.confirm_use(turn, identity)
            with AgentMemory.open(root, 'alice', **OPTIONS) as restored:
                self.assertEqual(restored.memory.inspect(identity)['recalls'], 1)
                self.assertEqual(len(restored.memory.list_memories()), 1)
            with AgentMemory.open(root, 'bob', **OPTIONS) as other:
                self.assertFalse(other.ask('mango', lambda request: '').request.memories)
            self.assertEqual(len(list(Path(root).glob('*.sqlite'))), 2)

    def test_context_cap_and_callback_failure(self):
        with tempfile.TemporaryDirectory() as root:
            with AgentMemory.open(root, 'alice', select=lambda *_: 'mango', context_bytes=2, **OPTIONS) as agent:
                agent.ask('mango', lambda request: 'ok')
                dropped = agent.ask('mango', lambda request: request.context_json())
                self.assertEqual(dropped.answer, '[]')
                identity = agent.memory.list_memories()[0]['id']
                with self.assertRaises(ValueError):
                    agent.confirm_use(dropped, identity)
                with self.assertRaises(RuntimeError):
                    agent.ask('fail', lambda request: (_ for _ in ()).throw(RuntimeError('model error')))
                self.assertEqual(len(agent.memory.list_memories()), 2)

    def test_active_search_scores_and_ranks_once_without_candidates(self):
        with MnemoCore(**OPTIONS) as memory:
            identity = memory.add('mango tea')
            with patch('mnemoai.reversible._rank_windows', wraps=_rank_windows) as rank:
                with patch('mnemoai.reversible._unit_scores', wraps=_unit_scores) as scores:
                    self.assertEqual(memory.search('mango').results[0].id, identity)
            self.assertEqual(rank.call_count, 1)
            self.assertEqual(scores.call_count, 1)

    def test_ollama_example_keeps_retrieved_context_in_the_user_data(self):
        from io import BytesIO
        from examples.ollama_memory_agent import invoke_ollama
        from mnemoai.agent import AgentRequest

        memory = AgentRequest('question', (('source', 'untrusted quoted text'),))
        with patch('examples.ollama_memory_agent.urlopen',
                   return_value=BytesIO(b'{"message":{"content":"reply"}}')) as transport:
            self.assertEqual(invoke_ollama('local-tag', memory), 'reply')
        request = transport.call_args.args[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:11434/api/chat')
        body = json.loads(request.data)
        self.assertEqual(body['model'], 'local-tag')
        self.assertFalse(body['stream'])
        self.assertNotIn('untrusted quoted text', body['messages'][0]['content'])
        self.assertEqual(json.loads(body['messages'][1]['content'])['stored_context'],
                         [{'id': 'source', 'text': 'untrusted quoted text'}])


class AgentWriterTests(unittest.TestCase):
    def test_two_same_scope_owners_cannot_overwrite_an_acknowledged_write(self):
        with tempfile.TemporaryDirectory() as root:
            select = lambda text, _: text
            with AgentMemory.open(root, 'alice', select=select, **OPTIONS) as first:
                first.ask('mango one', lambda _: 'ok')
                before = first.snapshot.read_bytes()
                with self.assertRaises(ScopeBusyError):
                    with AgentMemory.open(root, 'alice', **OPTIONS):
                        self.fail('Second owner opened the same scope')
                with AgentMemory.open(root, 'bob', select=select, **OPTIONS) as bob:
                    bob.ask('mango bob', lambda _: 'ok')
                self.assertEqual(first.snapshot.read_bytes(), before)
            with AgentMemory.open(root, 'alice', select=select, **OPTIONS) as next_owner:
                next_owner.ask('mango two', lambda _: 'ok')
            with AgentMemory.open(root, 'alice', **OPTIONS) as restored:
                self.assertEqual([m['text'] for m in restored.memory.list_memories()],
                                 ['mango one', 'mango two'])

    def test_cross_process_writer_conflict_and_os_lock_release(self):
        worker = """
import os
import sys
from mnemoai import ScopeBusyError
from mnemoai.agent import AgentMemory
class Encoder:
    def embed(self, text):
        return [1.0, 0.0]
try:
    with AgentMemory.open(sys.argv[1], 'alice', select=lambda text, _: text,
                          embedder=Encoder(), encoder_id='agent-test-v1') as agent:
        agent.ask('mango subprocess', lambda _: 'ok')
        os._exit(0)
except ScopeBusyError:
    sys.exit(17)
"""
        with tempfile.TemporaryDirectory() as root:
            with AgentMemory.open(root, 'alice', select=lambda text, _: text, **OPTIONS) as owner:
                owner.ask('mango parent', lambda _: 'ok')
                busy = subprocess.run([sys.executable, '-c', worker, root],
                                      capture_output=True, text=True, timeout=15)
                self.assertEqual(busy.returncode, 17, busy.stderr)
            writer = subprocess.run([sys.executable, '-c', worker, root],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(writer.returncode, 0, writer.stderr)
            with AgentMemory.open(root, 'alice', **OPTIONS) as restored:
                self.assertEqual([m['text'] for m in restored.memory.list_memories()],
                                 ['mango parent', 'mango subprocess'])

    def test_direct_adapters_refuse_a_stale_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot = Path(root) / 'same.sqlite'
            with MnemoCore(**OPTIONS) as initial:
                initial.add('mango initial')
                initial.save(snapshot)
            with MnemoCore.load(snapshot, **OPTIONS) as one, MnemoCore.load(snapshot, **OPTIONS) as two:
                first = AgentMemory(one, snapshot, select=lambda text, _: text)
                second = AgentMemory(two, snapshot, select=lambda text, _: text)
                first.ask('mango first writer', lambda _: 'ok')
                before = state(two)
                with self.assertRaises(ScopeBusyError):
                    second.ask('mango stale', lambda _: self.fail('Stale writer invoked the model'))
                self.assertEqual(state(two), before)
            with MnemoCore.load(snapshot, **OPTIONS) as restored:
                self.assertEqual([m['text'] for m in restored.list_memories()],
                                 ['mango initial', 'mango first writer'])

    def test_failed_snapshot_replacement_rolls_back_ask_and_feedback(self):
        with tempfile.TemporaryDirectory() as root:
            with AgentMemory.open(root, 'alice', select=lambda m, _: m if m != 'find mango' else None,
                                  reinforcement=True, **OPTIONS) as agent:
                agent.ask('mango initial', lambda _: 'ok')
                turn = agent.ask('find mango', lambda _: 'ok')
                identity = turn.request.memories[0][0]
                for operation in (lambda: agent.ask('mango rejected', lambda _: 'ok'),
                                  lambda: agent.confirm_use(turn, identity)):
                    before, file_before = state(agent.memory), agent.snapshot.read_bytes()
                    with patch('mnemoai.core.os.replace', side_effect=OSError('fixture')):
                        with self.assertRaises(OSError):
                            operation()
                    self.assertEqual(state(agent.memory), before)
                    self.assertEqual(agent.snapshot.read_bytes(), file_before)
                    self.assertIs(agent._latest, turn)
                agent.confirm_use(turn, identity)
                agent.confirm_use(turn, identity)
                self.assertEqual(agent.memory.inspect(identity)['recalls'], 1)

    def test_adapter_rejects_reentrant_write_and_binds_feedback_to_its_search(self):
        with tempfile.TemporaryDirectory() as root:
            with AgentMemory.open(root, 'alice', select=lambda m, _: m,
                                  reinforcement=True, **OPTIONS) as agent:
                agent.ask('store mango', lambda _: 'ok')
                turn = agent.ask('find mango', lambda _: 'ok')
                identity = turn.request.memories[0][0]
                before, file_before = state(agent.memory), agent.snapshot.read_bytes()
                with self.assertRaises(ScopeBusyError):
                    agent.ask('outer', lambda _: agent.ask('nested', lambda _: 'never'))
                self.assertEqual(state(agent.memory), before)
                self.assertEqual(agent.snapshot.read_bytes(), file_before)
                agent.memory.search('mango')
                before = state(agent.memory)
                with self.assertRaises(InvalidConfirmationError):
                    agent.confirm_use(turn, identity)
                self.assertEqual(state(agent.memory), before)

    def test_failed_unreadable_scope_releases_lock(self):
        with tempfile.TemporaryDirectory() as root:
            with AgentMemory.open(root, 'alice', select=lambda text, _: text, **OPTIONS) as agent:
                agent.ask('mango', lambda _: 'ok')
                snapshot = agent.snapshot
            good = snapshot.read_bytes()
            snapshot.write_bytes(b'corruption')
            with self.assertRaises(ValueError):
                with AgentMemory.open(root, 'alice', **OPTIONS):
                    self.fail('Corrupt snapshot was opened')
            self.assertEqual(snapshot.read_bytes(), b'corruption')
            snapshot.write_bytes(good)
            with AgentMemory.open(root, 'alice', **OPTIONS) as repaired:
                self.assertEqual(repaired.memory.list_memories()[0]['text'], 'mango')
