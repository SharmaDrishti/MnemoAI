"""Check the terminal interaction without downloading or loading a model."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from mnemoai.memory import MemoryStore
from mnemoai.playground import run


class TinyEmbedder:
    def embed(self, text):
        return [1.0, 0.0]


class PlaygroundTests(unittest.TestCase):
    def test_add_list_search_and_quit(self):
        store = MemoryStore(TinyEmbedder())
        output = io.StringIO()
        with patch("builtins.input", side_effect=["add", "I like tea", "list", "search", "drink", "quit"]):
            with redirect_stdout(output):
                run(store)
        self.assertEqual(len(store), 1)
        self.assertIn("Saved memory 1: I like tea", output.getvalue())
        self.assertIn("[1] I like tea (similarity: 1.000)", output.getvalue())
        self.assertIn("Goodbye!", output.getvalue())

    def test_invalid_input_and_eof_exit_cleanly(self):
        output = io.StringIO()
        with patch("builtins.input", side_effect=["add", " ", EOFError]):
            with redirect_stdout(output):
                run(MemoryStore(TinyEmbedder()))
        self.assertIn("Please try again", output.getvalue())
        self.assertIn("Goodbye!", output.getvalue())


if __name__ == "__main__":
    unittest.main()
