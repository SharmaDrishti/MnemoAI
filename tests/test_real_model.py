"""Optional integration smoke test; requires installed dependencies and model files."""

import os
import unittest

from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.memory import MemoryStore


@unittest.skipUnless(os.environ.get("MNEMOAI_REAL_MODEL_TEST") == "1", "Real model test is opt-in")
class RealModelTest(unittest.TestCase):
    def test_semantic_retrieval(self):
        store = MemoryStore(SentenceTransformerEmbedder())
        store.add("My favorite drink is green tea.")
        store.add("My bicycle is blue.")
        results = store.search("What beverage do I enjoy?", limit=1)
        self.assertEqual(results[0].memory.text, "My favorite drink is green tea.")


if __name__ == "__main__":
    unittest.main()
