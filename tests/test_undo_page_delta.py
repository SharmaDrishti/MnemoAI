"""Check exact history block reconstruction and malformed offsets."""

from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from undo_page_delta import apply_delta, block_delta


class UndoPageDeltaTests(unittest.TestCase):
    def test_exact_reconstruction_with_unchanged_changed_grown_and_shrunk_images(self):
        previous = b'a' * 2048 + b'b' * 593
        for image in (previous, b'c' * 1024 + previous[1024:],
                      previous + b'd' * 1600, previous[:1730], bytes(len(previous))):
            with self.subTest(image_size=len(image)):
                encoded = block_delta(previous, image)
                self.assertLessEqual(len(encoded), len(image))
                self.assertEqual(apply_delta(previous, encoded, len(image)), image)

    def test_rejects_out_of_order_offsets_and_truncated_blocks(self):
        image = bytes(4096)
        offset_one = struct.pack('<I', 1) + bytes(1024)
        for invalid in (b'\x00', offset_one[:-1], offset_one + offset_one, struct.pack('<I', 4) + bytes(1024)):
            with self.subTest(data_size=len(invalid)):
                with self.assertRaises(ValueError):
                    apply_delta(image, invalid, len(image))
