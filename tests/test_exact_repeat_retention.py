"""Check that exact-repeat priority grouping uses the full source identity."""

from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))

from exact_repeat_retention import ExactRepeatPriority


class ExactRepeatPriorityTests(unittest.TestCase):
    def test_shares_priority_only_with_identical_text_source_and_time(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''
            CREATE TABLE units(memory_id TEXT PRIMARY KEY, session_key TEXT);
            CREATE TABLE sessions(session_key TEXT PRIMARY KEY, source_id TEXT, timestamp TEXT);
        ''')
        notes = (
            ('copy-one', 'projector-check', '2025-05-01', 'The adapter is 24 volts.'),
            ('copy-two', 'projector-check', '2025-05-01', 'The adapter is 24 volts.'),
            ('different-value', 'projector-check', '2025-05-01', 'The adapter is 19 volts.'),
            ('different-day', 'projector-check', '2025-05-02', 'The adapter is 24 volts.'),
            ('different-source', 'different-check', '2025-05-01', 'The adapter is 24 volts.'),
        )
        db.executemany('INSERT INTO units VALUES (?,?)', [(key, key) for key, _, _, _ in notes])
        db.executemany('INSERT INTO sessions VALUES (?,?,?)', [(key, source, day) for key, source, day, _ in notes])
        texts = {key: text for key, _, _, text in notes}
        engine = SimpleNamespace(db=db, store=SimpleNamespace(_render=lambda key: (texts[key], [])))
        ordered = [{'node_id': key, 'importance': 0.9, 'seq': i} for i, (key, _, _, _) in enumerate(notes)]

        rule = ExactRepeatPriority()
        self.assertEqual(rule.choose(engine, ordered), set(texts) - {'copy-one'})
        self.assertEqual(rule.demoted_priorities, 1)
