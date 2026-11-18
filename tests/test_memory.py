"""Deterministic unit tests for storage and ranking; no model download needed."""

import unittest

from mnemoai.memory import MemoryStore


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, text):
        return self.vectors[text]


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(FakeEmbedder({
            "likes tea": [1, 0], "likes coffee": [0.8, 0.2],
            "has a dog": [0, 1], "favorite drink": [1, 0],
        }))

    def test_search_orders_by_cosine_similarity_and_limits_results(self):
        self.store.add("has a dog")
        self.store.add("likes coffee")
        first = self.store.add(" likes tea ")
        results = self.store.search("favorite drink", limit=2)
        self.assertEqual([r.memory.text for r in results], ["likes tea", "likes coffee"])
        self.assertEqual(results[0].memory.id, first.id)
        self.assertAlmostEqual(results[0].similarity, 1.0)
        self.assertEqual(len(self.store), 3)

    def test_empty_store_and_invalid_input(self):
        self.assertEqual(self.store.search("anything"), [])
        for text in ("", "  "):
            with self.assertRaises(ValueError):
                self.store.add(text)
            with self.assertRaises(ValueError):
                self.store.search(text)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.store.search("anything", limit=limit)

    def test_invalid_vectors_and_dimensions_do_not_add_memory(self):
        store = MemoryStore(FakeEmbedder({"good": [1, 0], "zero": [0, 0],
                                          "nan": [float("nan"), 1], "wrong": [1]}))
        store.add("good")
        for text in ("zero", "nan", "wrong"):
            with self.assertRaises(ValueError):
                store.add(text)
        self.assertEqual(len(store), 1)
        with self.assertRaises(ValueError):
            store.search("wrong")

    def test_ties_keep_insertion_order(self):
        store = MemoryStore(FakeEmbedder({"a": [1, 0], "b": [2, 0], "q": [1, 0]}))
        store.add("a")
        store.add("b")
        self.assertEqual([r.memory.text for r in store.search("q")], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
