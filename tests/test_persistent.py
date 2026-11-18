import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO, UniformDecay, Unlimited, SalienceOnly


class Embedder:
    def embed(self, text):
        return [0, 1] if text == "dog" else [1, 0]


class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimulationClock(datetime(2025, 1, 1, tzinfo=timezone.utc))
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "memory.db")
        self.addCleanup(self.tmp.cleanup)

    def open(self, policy=Unlimited(), space="test"):
        return PersistentMemoryStore(self.path, Embedder(), policy, self.clock, embedding_space=space)

    def test_persistence_and_retrieval_metadata(self):
        with self.open() as store:
            original = store.add("tea", salience=0.7)
            self.clock.advance(timedelta(days=2))
            result = store.search("tea", limit=1)[0].memory
            self.assertEqual(result.retrieval_frequency, 1)
            self.assertEqual(result.last_retrieved_at, self.clock.now())
        with self.open() as store:
            memory = store.list_memories()[0]
            self.assertEqual((memory.id, memory.text, memory.embedding, memory.salience, memory.status),
                             (original.id, "tea", (1.0, 0.0), 0.7, "active"))
            self.assertEqual(memory.retrieval_frequency, 1)
            self.assertEqual(memory.last_retrieved_at, self.clock.now())
        with self.assertRaises(ValueError):
            self.open(space="another-model")

    def test_unlimited_fifo_and_ties(self):
        with self.open() as store:
            for text in ("a", "b", "c"):
                store.add(text)
            self.assertEqual([m.text for m in store.list_memories()], ["a", "b", "c"])
        with self.open(FIFO(2)) as store:
            self.assertEqual([m.text for m in store.list_memories()], ["b", "c"])
            store.add("d")
            self.assertEqual([m.text for m in store.list_memories()], ["c", "d"])

    def test_uniform_decay_and_eviction(self):
        with self.open(UniformDecay(2, 0.1)) as store:
            store.add("a")
            self.clock.advance(timedelta(days=10))
            store.add("b")
            memories = store.list_memories()
            self.assertAlmostEqual(memories[0].retention, math.exp(-1))
            self.assertAlmostEqual(memories[1].retention, 1.0)
            self.clock.advance(timedelta(days=10))
            store.add("c")
            self.assertEqual([m.text for m in store.list_memories()], ["b", "c"])
            self.assertAlmostEqual(store.list_memories()[0].retention, math.exp(-1))

    def test_new_item_can_be_immediately_evicted(self):
        with self.open(SalienceOnly(1)) as store:
            store.add("tea", salience=1.0)
            item = store.add("dog", salience=0.0)
            self.assertEqual(item.status, "evicted")
            self.assertEqual([m.text for m in store.list_memories()], ["tea"])

    def test_time_and_capacity_validation(self):
        with self.assertRaises(ValueError):
            FIFO(0)
        with self.assertRaises(ValueError):
            UniformDecay(2, 0)
        with self.assertRaises(ValueError):
            self.clock.advance(timedelta(seconds=-1))
        with self.open() as store:
            store.add("tea")
            self.clock.advance(timedelta(days=1))
            store.list_memories()
        self.clock = SimulationClock(datetime(2025, 1, 1, tzinfo=timezone.utc))
        with self.assertRaises(ValueError):
            self.open()


if __name__ == "__main__":
    unittest.main()
