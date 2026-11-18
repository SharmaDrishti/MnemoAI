"""An in-memory semantic store. No forgetting or updating is implemented yet."""

from dataclasses import dataclass
import math
from typing import Sequence

from .embeddings import Embedder


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class SearchResult:
    memory: Memory
    similarity: float


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding must contain finite numbers and cannot be empty")
    if not any(vector):
        raise ValueError("Embedding cannot be a zero vector")
    return vector


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimensions do not match")
    # Normalize first to avoid overflow in dot products and squared magnitudes.
    a_norm = math.hypot(*a)
    b_norm = math.hypot(*b)
    return sum((x / a_norm) * (y / b_norm) for x, y in zip(a, b))


class MemoryStore:
    """Store texts and retrieve them by cosine similarity, entirely in RAM."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._memories: list[Memory] = []

    def add(self, text: str) -> Memory:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Memory text must be a nonempty string")
        text = text.strip()
        embedding = _vector(self._embedder.embed(text))
        if self._memories and len(embedding) != len(self._memories[0].embedding):
            raise ValueError("Embedding dimensions do not match existing memories")
        memory = Memory(len(self._memories) + 1, text, embedding)
        self._memories.append(memory)
        return memory

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a nonempty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Limit must be a positive integer")
        if not self._memories:
            return []
        query_vector = _vector(self._embedder.embed(query.strip()))
        results = [SearchResult(memory, _cosine(query_vector, memory.embedding))
                   for memory in self._memories]
        return sorted(results, key=lambda result: result.similarity, reverse=True)[:limit]

    def __len__(self) -> int:
        return len(self._memories)
