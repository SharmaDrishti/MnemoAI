"""Tests for benchmark preprocessing and reproducible splits."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = load('pilot', 'scripts/run_pilot.py')
inspector = load('inspector', 'scripts/inspect_longmemeval.py')


class BenchmarkTests(unittest.TestCase):
    def test_ingestion_whitelists_role_and_content(self):
        session = [{'role': 'user', 'content': 'Tea', 'has_answer': True, 'hidden': 'gold'}]
        self.assertEqual(pilot.content(session), 'user: Tea')

    def test_splits_reproducible_and_disjoint(self):
        data = [{'question_id': str(i), 'question_type': 'x', 'question_date': '2025/01/01 (Wed) 00:00',
                 'answer': 'x', 'haystack_sessions': [[{'role':'user', 'content':'hello'}]],
                 'haystack_dates': ['2025/01/01 (Wed) 00:00'], 'haystack_session_ids':['s']}
                for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.json'
            path.write_text(json.dumps(data))
            first, second = Path(tmp) / 'a.json', Path(tmp) / 'b.json'
            inspector.inspect(path, first)
            inspector.inspect(path, second)
            a, b = json.loads(first.read_text()), json.loads(second.read_text())
            self.assertEqual(a, b)
            groups = [set(a[k]) for k in ('pilot', 'development', 'held_out')]
            self.assertEqual(list(map(len, groups)), [10, 8, 2])
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


if __name__ == '__main__':
    unittest.main()
