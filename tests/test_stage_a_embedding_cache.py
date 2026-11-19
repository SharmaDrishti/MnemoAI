import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage_a_embedding_cache import EmbeddingCache

class FakeEncoder:
    max_seq_length = 256
    tokenizer = None
    def get_sentence_embedding_dimension(self): return 2
    def encode(self, texts, **kwargs):
        return np.array([[len(text), 0.25] for text in texts], dtype=np.float32)

class CacheTests(unittest.TestCase):
    def test_reuse_is_exact_and_cache_has_no_source_text(self):
        class Wrapper: model = FakeEncoder()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vectors.sqlite'
            cache = EmbeddingCache(path, Wrapper())
            with patch('stage_a_embedding_cache.chunks', side_effect=lambda text, *_: [text]):
                first, _, cold = cache.prepare(['private source phrase'])
                second, _, warm = cache.prepare(['private source phrase'])
            self.assertEqual(first, second)
            self.assertEqual((cold['misses'], warm['hits']), (1, 1))
            cache.close()
            self.assertNotIn(b'private source phrase', path.read_bytes())

if __name__ == '__main__': unittest.main()
