"""Deterministic checks for the product evaluation, independent of performance."""
from datetime import datetime, timezone
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from product_value import (CognitiveConfig, QuantizedDormant, SimpleSQLite, WIDTH,
                           dequantize, physical, quantize, source_row)
from mnemoai.stage_a_correction import _unit_scores, clipped_spans
from mnemoai.stage_a_units import make_units


def fp32(vectors):
    return struct.pack('<I', WIDTH) + np.asarray(vectors, dtype='<f4').tobytes()


class ProductComparisonTests(unittest.TestCase):
    def test_codec_is_deterministic_and_preserves_cosine_order(self):
        vectors = np.random.default_rng(19).normal(size=(4, WIDTH))
        encoded = quantize(fp32(vectors))
        self.assertEqual(encoded, quantize(fp32(vectors)))
        self.assertEqual(len(encoded), 6 + 4*(WIDTH + 4))
        for blob in (encoded[:-1], b'MQ02' + encoded[4:]):
            with self.assertRaises(ValueError):
                dequantize(blob)
        np.testing.assert_array_equal(dequantize(quantize(fp32(np.zeros((1, WIDTH))))),
                                      fp32(np.zeros((1, WIDTH))))
        original, candidate = (_unit_scores([{'embedding': blob}], vectors[0])[0]
                               for blob in (fp32(vectors), dequantize(encoded)))
        self.assertAlmostEqual(original, candidate, places=3)

    def test_simple_budgets_and_provenance(self):
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        for mode in ('plain_dense', 'fts5'):
            with self.subTest(mode=mode):
                memory = SimpleSQLite(mode, 65_536)
                self.addCleanup(memory.db.close)
                for seq in range(50):
                    text = f'Note {seq} café ' + ('garden workshop ' * 17)
                    unit = make_units('benchmark', str(seq), seq, now.isoformat(),
                                      [{'role': 'user', 'content': text}], 'session')[0]
                    memory.add(seq, source_row(unit, seq), [np.ones(WIDTH)])
                results = memory.search('café workshop', np.ones(WIDTH))
                self.assertLessEqual(physical(memory.db), 65_536)
                self.assertGreater(len(results), 0)
                self.assertNotIn('0', {row['source_id'] for row in memory.retained()})
                for row in results:
                    span, = clipped_spans(row)
                    self.assertEqual(span['start'], 0)
                    self.assertEqual(span['end'], len(row['text']) - len('user: '))

    def test_dormant_codec_has_retained_source_and_skips_regeneration(self):
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        config = CognitiveConfig(2_000, 200_000, mode='reversible', admission='fifo',
                                 adaptive_decay=False, reinforcement=False)

        def fail(_):
            self.fail('INT8 candidate was sent to the encoder')

        memory = QuantizedDormant(config, fail)
        self.addCleanup(memory.close)
        query = np.zeros(WIDTH)
        query[0] = 1
        distractor = np.roll(query, 1)
        for seq, (text, vector) in enumerate((('obsidian beacon', query), ('office supplies', distractor))):
            turns = [{'role': 'user', 'content': text}]
            unit = make_units('fixture', str(seq), seq, now.isoformat(), turns, 'session')[0]
            memory.add(seq, unit, [vector.tolist()], turns, now=now)
        archived, = memory._rows(status='dormant', regenerate=False)
        self.assertTrue(archived['embedding'].startswith(b'MQ01'))
        result = memory.search('obsidian beacon', query)
        self.assertEqual(result['regeneration_count'], 0)
        self.assertIn(archived['memory_id'], result['recovered_ids'])
        self.assertIn('obsidian beacon', result['results'][0]['text'])


if __name__ == '__main__':
    unittest.main()
