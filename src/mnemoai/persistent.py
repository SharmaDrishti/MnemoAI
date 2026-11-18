"""SQLite-backed semantic memory and policy-independent retrieval."""

from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
import sqlite3
from typing import Protocol

from .clock import SystemClock, utc
from .embeddings import Embedder
from .memory import _cosine, _vector
from .policies import Policy, Unlimited


class Clock(Protocol):
    def now(self) -> datetime: ...


@dataclass(frozen=True)
class StoredMemory:
    id: int
    text: str
    embedding: tuple[float, ...]
    created_at: datetime
    last_retrieved_at: datetime | None
    retrieval_frequency: int
    salience: float
    retention: float
    status: str
    source_id: str | None = None


@dataclass(frozen=True)
class StoredResult:
    memory: StoredMemory
    similarity: float


class PersistentMemoryStore:
    """One database per experiment/policy. Eviction deletes records from SQLite."""

    def __init__(self, path: str, embedder: Embedder, policy: Policy | None = None,
                 clock: Clock | None = None, *, embedding_space: str) -> None:
        if not embedding_space.strip():
            raise ValueError("An embedding space identifier is required")
        self.embedder = embedder
        self.policy = policy if policy is not None else Unlimited()
        self.clock = clock if clock is not None else SystemClock()
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
                embedding TEXT NOT NULL, created_at TEXT NOT NULL,
                last_retrieved_at TEXT, retrieval_frequency INTEGER NOT NULL DEFAULT 0,
                salience REAL NOT NULL, retention REAL NOT NULL, status TEXT NOT NULL
            );
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(memories)")}
        if 'source_id' not in columns:
            self.db.execute("ALTER TABLE memories ADD COLUMN source_id TEXT")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_chunks (
            memory_id INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
            embedding TEXT NOT NULL, PRIMARY KEY(memory_id, chunk_index))""")
        self.db.commit()
        existing = self.db.execute("SELECT value FROM metadata WHERE key='embedding_space'").fetchone()
        if existing and existing[0] != embedding_space:
            self.db.close()
            raise ValueError("Embedding space does not match this database")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('embedding_space', ?)", (embedding_space,))
        try:
            self._refresh_and_enforce()
        except Exception:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _now(self) -> datetime:
        now = utc(self.clock.now())
        last = self.db.execute("SELECT value FROM metadata WHERE key='last_operation'").fetchone()
        if last and now < datetime.fromisoformat(last[0]):
            raise ValueError("Clock cannot move backwards relative to the database")
        return now

    def _record_time(self, now: datetime) -> None:
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('last_operation', ?)", (now.isoformat(),))

    @staticmethod
    def _memory(row: sqlite3.Row) -> StoredMemory:
        return StoredMemory(row['id'], row['text'], tuple(json.loads(row['embedding'])),
                            datetime.fromisoformat(row['created_at']),
                            datetime.fromisoformat(row['last_retrieved_at']) if row['last_retrieved_at'] else None,
                            row['retrieval_frequency'], row['salience'], row['retention'], row['status'], row['source_id'])

    def _rows(self) -> list[StoredMemory]:
        return [self._memory(row) for row in self.db.execute("SELECT * FROM memories ORDER BY created_at, id")]

    def _refresh_and_enforce(self) -> None:
        now = self._now()
        with self.db:
            memories = self._rows()
            for memory in memories:
                self.db.execute("UPDATE memories SET retention=? WHERE id=?",
                                (self.policy.retention(memory.created_at, now), memory.id))
            if self.policy.capacity is not None:
                while len(memories) > self.policy.capacity:
                    victim = self.policy.victim(memories, now)
                    self.db.execute("DELETE FROM memory_chunks WHERE memory_id=?", (victim,))
                    self.db.execute("DELETE FROM memories WHERE id=?", (victim,))
                    memories = [memory for memory in memories if memory.id != victim]
            self._record_time(now)

    def list_memories(self) -> list[StoredMemory]:
        self._refresh_and_enforce()
        return self._rows()

    def add(self, text: str, *, salience: float = 1.0, source_id: str | None = None) -> StoredMemory:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Memory text must be a nonempty string")
        if not math.isfinite(salience) or not 0 <= salience <= 1:
            raise ValueError("Salience must be between 0 and 1")
        chunks = [_vector(v) for v in (self.embedder.embed_chunks(text.strip())
                  if hasattr(self.embedder, "embed_chunks") else [self.embedder.embed(text.strip())])]
        if not chunks or any(len(v) != len(chunks[0]) for v in chunks):
            raise ValueError("Chunk embedding dimensions do not match")
        # The session centroid supports redundancy eviction; retrieval uses every chunk.
        vector = _vector([sum(v[i] for v in chunks) / len(chunks) for i in range(len(chunks[0]))])
        now = self._now()
        with self.db:
            dimension = self.db.execute("SELECT value FROM metadata WHERE key='dimensions'").fetchone()
            if dimension and int(dimension[0]) != len(vector):
                raise ValueError("Embedding dimensions do not match database")
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('dimensions', ?)", (str(len(vector)),))
            cursor = self.db.execute("INSERT INTO memories (text, embedding, created_at, salience, retention, status) VALUES (?, ?, ?, ?, 1.0, 'active')",
                                     (text.strip(), json.dumps(vector), now.isoformat(), salience))
            new_id = cursor.lastrowid
            self.db.execute("UPDATE memories SET source_id=? WHERE id=?", (source_id, new_id))
            self.db.executemany("INSERT INTO memory_chunks VALUES (?, ?, ?)",
                                [(new_id, i, json.dumps(v)) for i, v in enumerate(chunks)])
            inserted = self._memory(self.db.execute("SELECT * FROM memories WHERE id=?", (new_id,)).fetchone())
            memories = self._rows()
            if self.policy.capacity is not None and len(memories) > self.policy.capacity:
                victim = self.policy.victim(memories, now)
                self.db.execute("DELETE FROM memory_chunks WHERE memory_id=?", (victim,))
                self.db.execute("DELETE FROM memories WHERE id=?", (victim,))
            self._record_time(now)
        self._refresh_and_enforce()
        row = self.db.execute("SELECT * FROM memories WHERE id=?", (new_id,)).fetchone()
        if row is None:
            return replace(inserted, status="evicted")
        return self._memory(row)

    def search(self, query: str, *, limit: int = 5) -> list[StoredResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a nonempty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Limit must be a positive integer")
        memories = self.list_memories()
        if not memories:
            return []
        vector = _vector(self.embedder.embed(query.strip()))
        chunk_rows = self.db.execute("SELECT memory_id, embedding FROM memory_chunks ORDER BY memory_id, chunk_index").fetchall()
        scores = {}
        for row in chunk_rows:
            score = _cosine(vector, tuple(json.loads(row['embedding'])))
            scores[row['memory_id']] = max(scores.get(row['memory_id'], -float('inf')), score)
        results = sorted((StoredResult(m, scores.get(m.id, _cosine(vector, m.embedding))) for m in memories),
                         key=lambda item: item.similarity, reverse=True)[:limit]
        now = self._now()
        with self.db:
            for result in results:
                self.db.execute("UPDATE memories SET retrieval_frequency=retrieval_frequency+1, last_retrieved_at=? WHERE id=?",
                                (now.isoformat(), result.memory.id))
            self._record_time(now)
        updated = {memory.id: memory for memory in self._rows()}
        return [StoredResult(updated[result.memory.id], result.similarity) for result in results]
