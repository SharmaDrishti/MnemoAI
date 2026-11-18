"""Retention policies: independent of embeddings and semantic search."""

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Protocol, Sequence


class Candidate(Protocol):
    id: int
    created_at: datetime


class Policy(Protocol):
    capacity: int | None
    def retention(self, created_at: datetime, now: datetime) -> float: ...
    def victim(self, memories: Sequence[Candidate], now: datetime) -> int: ...


def _capacity(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("Capacity must be a positive integer")


@dataclass(frozen=True)
class Unlimited:
    capacity: int | None = None

    def retention(self, created_at: datetime, now: datetime) -> float:
        return 1.0

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        raise ValueError("Unlimited memory does not evict")


@dataclass(frozen=True)
class FIFO:
    capacity: int

    def __post_init__(self) -> None:
        _capacity(self.capacity)

    def retention(self, created_at: datetime, now: datetime) -> float:
        return 1.0

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        return min(memories, key=lambda m: (m.created_at, m.id)).id


@dataclass(frozen=True)
class UniformDecay:
    capacity: int
    rate_per_day: float = 0.01

    def __post_init__(self) -> None:
        _capacity(self.capacity)
        if not math.isfinite(self.rate_per_day) or self.rate_per_day <= 0:
            raise ValueError("Decay rate must be finite and positive")

    def retention(self, created_at: datetime, now: datetime) -> float:
        age_days = (now - created_at).total_seconds() / 86400
        if age_days < 0:
            raise ValueError("Clock cannot precede memory creation")
        return math.exp(-self.rate_per_day * age_days)

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        return min(memories, key=lambda m: (self.retention(m.created_at, now), m.created_at, m.id)).id


@dataclass(frozen=True)
class RandomEviction:
    """Reproducible pseudo-random victim per eviction event; seed is per store."""
    capacity: int
    seed: int = 2027

    def __post_init__(self) -> None:
        _capacity(self.capacity)
        import random
        object.__setattr__(self, '_rng', random.Random(self.seed))

    def retention(self, created_at: datetime, now: datetime) -> float:
        return 1.0

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        return self._rng.choice(sorted(memories, key=lambda m: m.id)).id


@dataclass(frozen=True)
class SalienceOnly:
    """Evict the lowest ingestion-time salience; break ties by age and ID."""
    capacity: int

    def __post_init__(self) -> None:
        _capacity(self.capacity)

    def retention(self, created_at: datetime, now: datetime) -> float:
        return 1.0

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        return min(memories, key=lambda m: (m.salience, m.created_at, m.id)).id


@dataclass(frozen=True)
class SemanticRedundancy:
    """Evict the oldest item in the most similar pair of stored embeddings."""
    capacity: int

    def __post_init__(self) -> None:
        _capacity(self.capacity)

    def retention(self, created_at: datetime, now: datetime) -> float:
        return 1.0

    def victim(self, memories: Sequence[Candidate], now: datetime) -> int:
        from .memory import _cosine
        if len(memories) < 2:
            return memories[0].id
        pairs = ((a, b) for i, a in enumerate(memories) for b in memories[i + 1:])
        a, b = max(pairs, key=lambda pair: _cosine(pair[0].embedding, pair[1].embedding))
        return min((a, b), key=lambda m: (m.created_at, m.id)).id
