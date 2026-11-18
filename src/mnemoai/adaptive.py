"""Event-based adaptive memory; semantic retrieval remains unchanged.

Reinforcement requires an explicit observed recall event. Searching alone does
not reinforce, so a benchmark's final question cannot alter retention policy.
"""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math

from .memory import _cosine
from .persistent import PersistentMemoryStore
from .policies import _capacity


@dataclass(frozen=True)
class AdaptiveConfig:
    capacity: int
    min_rate_per_day: float = 0.001
    max_rate_per_day: float = 0.03
    importance_bias: float = 0.0
    salience_weight: float = 0.5
    recall_weight: float = 0.2
    direct_boost: float = 0.2
    association_boost: float = 0.1
    ingestion_boost: float = 0.0
    association_threshold: float = 0.7
    max_neighbors: int = 3

    def __post_init__(self):
        _capacity(self.capacity)
        vals = [self.min_rate_per_day, self.max_rate_per_day, self.importance_bias,
                self.salience_weight, self.recall_weight, self.direct_boost,
                self.association_boost, self.ingestion_boost, self.association_threshold]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError('Adaptive parameters must be finite')
        if not 0 <= self.min_rate_per_day <= self.max_rate_per_day:
            raise ValueError('Decay rates must be nonnegative and ordered')
        if not (0 <= self.direct_boost <= 1 and 0 <= self.association_boost <= 1
                and 0 <= self.ingestion_boost <= 1 and 0 <= self.association_threshold <= 1):
            raise ValueError('Boosts and association threshold must be between 0 and 1')
        if isinstance(self.max_neighbors, bool) or not isinstance(self.max_neighbors, int) or self.max_neighbors < 0:
            raise ValueError('max_neighbors must be a nonnegative integer')

    def importance(self, salience: float, recalls: int) -> float:
        return min(1.0, max(0.0, self.importance_bias + self.salience_weight * salience
                            + self.recall_weight * math.log1p(recalls)))


class AdaptivePolicy:
    """Evict the weakest current strength, with deterministic tie breaks."""
    def __init__(self, config: AdaptiveConfig):
        self.config = config
        self.capacity = config.capacity

    def retention(self, created_at, now):
        return 1.0  # Only used by the base store; adaptive refresh is overridden.

    def victim(self, memories, now):
        return min(memories, key=lambda m: (m.retention, m.created_at, m.id)).id


class AdaptiveMemoryStore(PersistentMemoryStore):
    """A persistent graph and piecewise-decayed strengths on the shared store.

    Use a dedicated SQLite database. Policy parameters are recorded and must
    match on reopen; explicit recall events are separate from search calls.
    """
    def __init__(self, path, embedder, config: AdaptiveConfig, clock=None, *, embedding_space):
        self.config = config
        self._adaptive_ready = False
        super().__init__(path, embedder, AdaptivePolicy(config), clock, embedding_space=embedding_space)
        try:
            self.db.execute('CREATE TABLE IF NOT EXISTS adaptive_state (memory_id INTEGER PRIMARY KEY, updated_at TEXT NOT NULL, direct_recalls INTEGER NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS memory_events (id INTEGER PRIMARY KEY AUTOINCREMENT, event_time TEXT NOT NULL, event_type TEXT NOT NULL, memory_id INTEGER, payload TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS associations (left_id INTEGER NOT NULL, right_id INTEGER NOT NULL, weight REAL NOT NULL, PRIMARY KEY(left_id, right_id), CHECK(left_id < right_id))')
            encoded = json.dumps(asdict(config), sort_keys=True)
            existing = self.db.execute("SELECT value FROM metadata WHERE key='adaptive_config'").fetchone()
            if existing:
                saved = json.loads(existing[0])
                saved.setdefault('ingestion_boost', 0.0)
                if saved != asdict(config):
                    raise ValueError('Adaptive configuration does not match database')
            # Do not silently adopt baseline memories without adaptive state.
            if not existing and self.db.execute('SELECT COUNT(*) FROM memories').fetchone()[0]:
                raise ValueError('Adaptive memory requires a fresh database')
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('adaptive_config', ?)", (encoded,))
            self._adaptive_ready = True
            self._refresh_and_enforce()
        except Exception:
            self.db.close()
            raise

    def _event(self, event_type, memory_id, **payload):
        self.db.execute('INSERT INTO memory_events (event_time,event_type,memory_id,payload) VALUES (?,?,?,?)',
                        (self._now().isoformat(), event_type, memory_id, json.dumps(payload, sort_keys=True)))

    def events(self):
        """Return structured, chronological events for visualization."""
        return [dict(id=r['id'], time=r['event_time'], type=r['event_type'], memory_id=r['memory_id'],
                     payload=json.loads(r['payload'])) for r in self.db.execute('SELECT * FROM memory_events ORDER BY id')]

    def association_links(self):
        """Return the current graph for consumers such as a visualization."""
        return [dict(left_id=r['left_id'], right_id=r['right_id'], weight=r['weight'])
                for r in self.db.execute('SELECT * FROM associations ORDER BY left_id,right_id')]

    def _cleanup_graph(self):
        self.db.execute('DELETE FROM associations WHERE left_id NOT IN (SELECT id FROM memories) OR right_id NOT IN (SELECT id FROM memories)')
        self.db.execute('DELETE FROM adaptive_state WHERE memory_id NOT IN (SELECT id FROM memories)')

    def _refresh_and_enforce(self):
        if not self._adaptive_ready:
            return
        now = self._now()
        with self.db:
            self._cleanup_graph()
            rows = self.db.execute('SELECT m.id,m.salience,m.retention,s.updated_at,s.direct_recalls FROM memories m JOIN adaptive_state s ON s.memory_id=m.id').fetchall()
            if len(rows) != self.db.execute('SELECT count(*) FROM memories').fetchone()[0]:
                raise ValueError('Adaptive state is missing for a memory')
            for row in rows:
                elapsed = (now - datetime.fromisoformat(row['updated_at'])).total_seconds() / 86400
                if elapsed < 0:
                    raise ValueError('Clock cannot move backwards')
                importance = self.config.importance(row['salience'], row['direct_recalls'])
                rate = self.config.min_rate_per_day + (self.config.max_rate_per_day - self.config.min_rate_per_day) * (1 - importance)
                strength = row['retention'] * math.exp(-rate * elapsed)
                if elapsed > 0:
                    self._event('decay', row['id'], before=row['retention'], after=strength, elapsed_days=elapsed, importance=importance, rate=rate)
                self.db.execute('UPDATE memories SET retention=? WHERE id=?', (strength, row['id']))
                self.db.execute('UPDATE adaptive_state SET updated_at=? WHERE memory_id=?', (now.isoformat(), row['id']))
            memories = self._rows()
            while len(memories) > self.config.capacity:
                victim = self.policy.victim(memories, now)
                self._event('eviction', victim, reason='lowest_strength')
                self.db.execute('DELETE FROM memory_chunks WHERE memory_id=?', (victim,))
                self.db.execute('DELETE FROM memories WHERE id=?', (victim,))
                memories = [m for m in memories if m.id != victim]
            self._cleanup_graph()
            self._record_time(now)

    def add(self, text, *, salience=1.0, source_id=None):
        # Base add invokes refresh after insertion; initialize state inside the
        # insert transaction through a temporary trigger so refresh sees it.
        self._refresh_and_enforce()
        now = self._now().isoformat()
        if not isinstance(text, str) or not text.strip() or not math.isfinite(salience) or not 0 <= salience <= 1:
            raise ValueError('Invalid memory text or salience')
        if self.config.ingestion_boost:
            from .memory import _vector
            raw = self.embedder.embed_chunks(text.strip()) if hasattr(self.embedder, 'embed_chunks') else [self.embedder.embed(text.strip())]
            vectors = [_vector(v) for v in raw]
            if not vectors or any(len(v) != len(vectors[0]) for v in vectors):
                raise ValueError('Invalid chunk dimensions')
            incoming = _vector([sum(v[i] for v in vectors)/len(vectors) for i in range(len(vectors[0]))])
            matches = [(float(_cosine(incoming, m.embedding)), m) for m in self._rows()]
            matches = [(weight, m) for weight, m in matches if weight >= self.config.association_threshold]
            matches.sort(key=lambda x: (-x[0], x[1].id))
            with self.db:
                for weight, m in matches[:self.config.max_neighbors]:
                    after = m.retention + self.config.ingestion_boost * min(1.0, weight) * (1-m.retention)
                    self.db.execute('UPDATE memories SET retention=? WHERE id=?', (after, m.id))
                    self._event('ingestion_reinforcement', m.id, before=m.retention, after=after, similarity=weight)
        self.db.execute('DROP TRIGGER IF EXISTS adaptive_insert_state')
        self.db.execute("CREATE TEMP TRIGGER adaptive_insert_state AFTER INSERT ON memories BEGIN INSERT INTO adaptive_state VALUES (NEW.id, NEW.created_at, 0); END")
        before_ids = {m.id for m in self._rows()}
        try:
            memory = super().add(text, salience=salience, source_id=source_id)
        finally:
            self.db.execute('DROP TRIGGER IF EXISTS adaptive_insert_state')
        with self.db:
            self._cleanup_graph()
            after_ids = {m.id for m in self._rows()}
            self._event('creation', memory.id, source_id=source_id, status=memory.status)
            for victim in sorted(before_ids - after_ids):
                self._event('eviction', victim, reason='lowest_strength')
            if memory.status != 'active':
                self._event('eviction', memory.id, reason='lowest_strength')
            if memory.status == 'active':
                neighbors = []
                for other in self._rows():
                    if other.id == memory.id:
                        continue
                    similarity = _cosine(memory.embedding, other.embedding)
                    if similarity >= self.config.association_threshold:
                        neighbors.append((similarity, other.id))
                neighbors.sort(key=lambda item: (-item[0], item[1]))
                for weight, other_id in neighbors[:self.config.max_neighbors]:
                    left, right = sorted((memory.id, other_id))
                    self.db.execute('INSERT OR REPLACE INTO associations VALUES (?,?,?)', (left, right, min(1.0, weight)))
            self._record_time(datetime.fromisoformat(now))
        return memory

    def reinforce(self, memory_id: int):
        """Record one observed recall and boost at most max_neighbors neighbors."""
        self._refresh_and_enforce()
        now = self._now()
        with self.db:
            row = self.db.execute('SELECT retention FROM memories WHERE id=?', (memory_id,)).fetchone()
            if row is None:
                raise KeyError(f'Unknown active memory {memory_id}')
            strength = row['retention']
            self.db.execute('UPDATE memories SET retention=? WHERE id=?',
                            (strength + self.config.direct_boost * (1-strength), memory_id))
            self.db.execute('UPDATE adaptive_state SET direct_recalls=direct_recalls+1 WHERE memory_id=?', (memory_id,))
            self._event('recall_reinforcement', memory_id, before=strength, after=strength + self.config.direct_boost*(1-strength))
            edges = self.db.execute('SELECT CASE WHEN left_id=? THEN right_id ELSE left_id END AS neighbor, weight FROM associations WHERE left_id=? OR right_id=? ORDER BY weight DESC, neighbor ASC LIMIT ?', (memory_id, memory_id, memory_id, self.config.max_neighbors)).fetchall()
            for edge in edges:
                other = self.db.execute('SELECT retention FROM memories WHERE id=?', (edge['neighbor'],)).fetchone()
                boosted = other['retention'] + self.config.association_boost * edge['weight'] * (1-other['retention'])
                self.db.execute('UPDATE memories SET retention=? WHERE id=?', (boosted, edge['neighbor']))
                self._event('associative_activation', edge['neighbor'], source_id=memory_id, before=other['retention'], after=boosted, weight=edge['weight'])
            self._record_time(now)

    def importance(self, memory_id: int) -> float:
        self._refresh_and_enforce()
        row = self.db.execute('SELECT m.salience,s.direct_recalls FROM memories m JOIN adaptive_state s ON s.memory_id=m.id WHERE m.id=?', (memory_id,)).fetchone()
        if row is None:
            raise KeyError(memory_id)
        return self.config.importance(row['salience'], row['direct_recalls'])
