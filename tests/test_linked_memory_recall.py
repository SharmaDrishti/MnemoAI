"""Regression checks for the benchmark-only replacement ranking."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from linked_memory_recall import asks_for_past, order_linked_results


class LinkedMemoryRecallTests(unittest.TestCase):
    def test_linked_order_leaves_unrelated_matches_in_place(self):
        prior = {'row': {'memory_id': 'a', 'seq': 1}}
        unrelated = {'row': {'memory_id': 'b', 'seq': 2}}
        replacement = {'row': {'memory_id': 'c', 'seq': 3}}
        results = [prior, unrelated, replacement]
        order_linked_results(results, {'c': 'a'}, historical=False)
        self.assertEqual(results, [replacement, unrelated, prior])
        order_linked_results(results, {'c': 'a'}, historical=True)
        self.assertEqual(results, [prior, unrelated, replacement])
        order_linked_results(results, {}, historical=False)
        self.assertEqual(results, [prior, unrelated, replacement])

    def test_past_request_differs_from_a_future_deadline(self):
        self.assertTrue(asks_for_past('Where was pickup before the change?'))
        self.assertTrue(asks_for_past('Where did the spring classes meet?'))
        self.assertFalse(asks_for_past('Where should I wait before I head home?'))
        self.assertFalse(asks_for_past('Which pickup spot should I use?'))


if __name__ == '__main__':
    unittest.main()
