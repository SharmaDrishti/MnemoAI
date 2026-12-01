"""Verify that similar notes share a limited amount of extra retention priority."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))

from diverse_retention import diversify


class DiverseRetentionTests(unittest.TestCase):
    def test_three_repeated_notes_share_two_slots_and_unrelated_note_keeps_priority(self):
        ids = ['strongest', 'second', 'third', 'separate']
        vectors = np.array([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
        self.assertEqual(diversify(ids, vectors), {'strongest', 'second', 'separate'})
        self.assertEqual(ids, ['strongest', 'second', 'third', 'separate'])
        self.assertEqual(diversify(ids[:2], vectors[:2]), {'strongest', 'second'})

    def test_similarity_below_the_cutoff_stays_in_a_separate_group(self):
        vectors = np.array([[1., 0.], [1., 0.], [.80, .60]])
        self.assertEqual(diversify(['first', 'second', 'separate'], vectors), {'first', 'second', 'separate'})
