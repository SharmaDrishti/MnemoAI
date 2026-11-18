"""Embedding interface and a local Sentence Transformer implementation."""

from typing import Protocol, Sequence


class Embedder(Protocol):
    """Convert text into a numerical vector in a consistent vector space."""

    def embed(self, text: str) -> Sequence[float]: ...


MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class SentenceTransformerEmbedder:
    """Run a pretrained sentence encoder on the CPU.

    The first use may download model files; subsequent uses can use the cache.
    Pass local_files_only=True to disallow model downloads.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 *, local_files_only: bool = False, revision: str = MODEL_REVISION) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the project dependencies before using the embedding model. "
                "See README.md."
            ) from exc
        self.model = SentenceTransformer(model_name, device="cpu", local_files_only=local_files_only, revision=revision)

    def embed(self, text: str) -> Sequence[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()
