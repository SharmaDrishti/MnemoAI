"""Check link expansion below first place and preserve unambiguous historical recall."""

import json
from pathlib import Path
import sqlite3
import struct
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))

from current_memory_recall import ReplacementCoverage


def row(identity, sequence, score):
    embedding = struct.pack('<Iff', 2, score, (1 - score ** 2) ** 0.5)
    return {'memory_id': identity, 'seq': sequence, 'payload': identity, 'embedding': embedding}


class ReplacementCoverageTests(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''
            CREATE TABLE units(memory_id TEXT PRIMARY KEY, seq INTEGER);
            CREATE TABLE api_metadata(memory_id TEXT PRIMARY KEY, metadata TEXT);
            CREATE TABLE nodes(node_id TEXT PRIMARY KEY, status TEXT, is_session INTEGER);
        ''')
        self.saved = {}
        self.store(db, 'unrelated', 1, 0.20)
        self.store(db, 'previous', 2, 0.60)
        self.store(db, 'replacement', 3, 0.25, replaces='previous')
        self.engine = SimpleNamespace(db=db, config=SimpleNamespace(fallback_threshold=0.35),
                                      _rows=lambda status, ids: [self.saved[key] for key in ids],
                                      search=self.shortlist)

    def store(self, db, identity, sequence, score, replaces=None):
        self.saved[identity] = row(identity, sequence, score)
        db.execute('INSERT INTO units VALUES(?,?)', (identity, sequence))
        db.execute('INSERT INTO api_metadata VALUES(?,?)',
                   (identity, json.dumps({'replaces_memory_id': replaces})))
        db.execute("INSERT INTO nodes VALUES(?,'active',1)", (identity,))

    def shortlist(self, query, vector):
        hits = [{'row': self.saved[key], 'text': key} for key in ('unrelated', 'previous')]
        return {'results': hits, 'output_bytes': sum(len(item['text']) for item in hits)}

    def search(self, query):
        results = self.engine.search(query, [1.0, 0.0])
        self.assertEqual(results['output_bytes'], sum(len(item['text']) for item in results['results']))
        return [item['row']['memory_id'] for item in results['results']]

    def test_lower_link_promotes_the_current_note_and_preserves_other_matches(self):
        ReplacementCoverage(self.engine)
        self.assertEqual(self.search('Which should I use?'), ['replacement', 'unrelated'])
        self.assertEqual(self.search('Which did I use before the switch?'), ['unrelated', 'previous'])

    def test_two_possible_replacements_are_ambiguous(self):
        self.store(self.engine.db, 'alternative', 4, 0.40, replaces='previous')
        ReplacementCoverage(self.engine)
        self.assertEqual(self.search('Which should I use?'), ['unrelated', 'previous'])


if __name__ == '__main__':
    unittest.main()
