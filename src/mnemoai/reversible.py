"""Experimental reversible session memory with accountable SQLite storage.

Only explicitly confirmed useful retrievals reinforce memories. Source text and
embeddings remain in the compact store, including for dormant sessions.
"""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import time
from pathlib import Path
import numpy as np

from .operations import BudgetError
from .stage_a_compact import CompactStore
from .stage_a_correction import _prepare_windows, _rank_windows, _unit_scores, tokens


@dataclass(frozen=True)
class ReversibleConfig:
    active_bytes: int | None
    total_bytes: int | None
    mode: str = 'reversible'  # reversible, cache, permanent, full
    reinforcement: bool = True
    fallback_threshold: float = 0.35
    fallback_limit: int = 10
    association_boost: float = 0.1
    direct_boost: float = 0.3
    long_boost: float = 0.1

    def __post_init__(self):
        if self.mode not in ('reversible', 'cache', 'permanent', 'full'):
            raise ValueError('Unknown mode')
        for value in (self.active_bytes, self.total_bytes):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError('Budgets must be positive integers or None')
        if not 0 <= self.fallback_threshold <= 1 or self.fallback_limit < 1:
            raise ValueError('Invalid fallback configuration')
        if any(not 0 <= value <= 1 for value in (self.association_boost, self.direct_boost, self.long_boost)):
            raise ValueError('Boosts must be between zero and one')


class ReversibleMemory:
    """Owns a compact in-memory SQLite store; all durable state is in its image."""
    def __init__(self, config, *, page_size=None):
        self.config = config
        self.store = CompactStore(page_size=page_size)
        self.db = self.store.db
        self.db.executescript('''
        CREATE TABLE nodes (node_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES units(memory_id) ON DELETE CASCADE,
            start INTEGER, end INTEGER, importance REAL NOT NULL, storage_strength REAL NOT NULL,
            accessibility REAL NOT NULL, updated_at TEXT NOT NULL, last_activation TEXT,
            recalls INTEGER NOT NULL, status TEXT NOT NULL, is_session INTEGER NOT NULL);
        CREATE INDEX node_memory ON nodes(memory_id);
        CREATE INDEX node_status ON nodes(status,is_session);
        CREATE TABLE links (left_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
            right_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
            weight REAL NOT NULL, PRIMARY KEY(left_id,right_id));
        CREATE TABLE events (id INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL,
            node_id TEXT, detail TEXT NOT NULL);
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE VIRTUAL TABLE keyword_index USING fts5(body, content='');
        ''')
        self.db.execute('INSERT INTO settings VALUES (?,?)', ('config', json.dumps(asdict(config), sort_keys=True)))
        self.db.commit()
        self.now = None
        self.last_result_ids = set()
        if config.total_bytes is not None and self.store.physical_bytes() > config.total_bytes:
            self.store.close()
            raise BudgetError('Total budget cannot fit the empty schema')

    def close(self):
        self.store.close()

    def save(self, path):
        """Write the complete SQLite image, including indexes and event history."""
        self.db.commit()
        Path(path).write_bytes(self.db.serialize())

    @classmethod
    def restore(cls, path, config):
        """Restore an image with caller-supplied budgets and policy configuration."""
        result = cls(config)
        try:
            result.db.deserialize(Path(path).read_bytes())
            result.db.execute('PRAGMA foreign_keys=ON')
            stored = result.db.execute("SELECT value FROM settings WHERE key='config'").fetchone()
            if stored is None or json.loads(stored['value']) != asdict(config):
                raise ValueError('Snapshot configuration does not match')
            row = result.db.execute('SELECT MAX(time) AS time FROM events').fetchone()
            result.now = datetime.fromisoformat(row['time']) if row['time'] else None
            if config.total_bytes is not None and result.store.physical_bytes() > config.total_bytes:
                raise ValueError('Snapshot exceeds total budget')
            if config.active_bytes is not None and result.active_index_bytes() > config.active_bytes:
                raise ValueError('Snapshot exceeds active budget')
            return result
        except Exception:
            result.close()
            raise

    def _event(self, kind, node_id=None, **detail):
        self.db.execute('INSERT INTO events(time,kind,node_id,detail) VALUES (?,?,?,?)',
                        (self.now.isoformat(), kind, node_id, json.dumps(detail, sort_keys=True)))

    def events(self):
        return [{'time': r['time'], 'type': r['kind'], 'node_id': r['node_id'],
                 'detail': json.loads(r['detail'])}
                for r in self.db.execute('SELECT * FROM events ORDER BY id')]

    def refresh(self, now):
        if not isinstance(now, datetime):
            raise ValueError('Clock must be a datetime')
        if self.now is not None and now < self.now:
            raise ValueError('Clock cannot move backwards')
        self.now = now
        for row in self.db.execute('SELECT * FROM nodes').fetchall():
            days = (now - datetime.fromisoformat(row['updated_at'])).total_seconds() / 86400
            if days < 0:
                raise ValueError('Clock cannot move backwards')
            if days:
                access = row['accessibility'] * math.exp(-0.10 * days)
                strength = row['storage_strength'] * math.exp(-0.002 * (1 - 0.75 * row['importance']) * days)
                self.db.execute('UPDATE nodes SET accessibility=?,storage_strength=?,updated_at=? WHERE node_id=?',
                                (access, strength, now.isoformat(), row['node_id']))
                self._event('accessibility_decay', row['node_id'], before=row['accessibility'], after=access, days=days)
        self.db.commit()
        self._enforce_total()

    def active_index_bytes(self):
        return self.db.execute('''SELECT COALESCE(SUM(length(e.value)+length(CAST(u.memory_id AS BLOB))),0)
          FROM units u JOIN embeddings e ON e.digest=u.embedding_key
          JOIN nodes n ON n.memory_id=u.memory_id AND n.is_session=1 WHERE n.status='active' ''').fetchone()[0]

    def sizes(self):
        return {'active_index_bytes': self.active_index_bytes(),
                'total_sqlite_bytes': self.store.physical_bytes(),
                'active_sessions': self.db.execute("SELECT count(*) FROM nodes WHERE is_session=1 AND status='active'").fetchone()[0],
                'dormant_sessions': self.db.execute("SELECT count(*) FROM nodes WHERE is_session=1 AND status='dormant'").fetchone()[0],
                'embedding_bytes': self.db.execute('SELECT COALESCE(sum(length(value)),0) FROM embeddings').fetchone()[0],
                'event_count': self.db.execute('SELECT count(*) FROM events').fetchone()[0]}

    def add(self, seq, unit, vectors, source_turns, *, now, importance=0.5):
        if not 0 <= importance <= 1:
            raise ValueError('Importance must be between zero and one')
        self.refresh(now)
        self.store.add(seq, unit, vectors, source_turns)
        self.db.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                        (unit.memory_id, unit.memory_id, None, None, importance,
                         0.1 + 0.9 * importance, 1.0, now.isoformat(), None, 0, 'active', 1))
        self.db.execute('INSERT INTO keyword_index(rowid,body) VALUES (?,?)', (seq, unit.payload))
        self._event('memory_creation', unit.memory_id, source_id=unit.session_id)
        self.db.commit()
        self._enforce_active()
        self._enforce_total()

    def add_span_node(self, node_id, memory_id, start, end, *, importance=0.5):
        """Reference a range of retained payload characters without copying text."""
        payload, _ = self.store._render(memory_id)
        if not 0 <= start < end <= len(payload) or not 0 <= importance <= 1:
            raise ValueError('Invalid node span or importance')
        self.db.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                        (node_id, memory_id, start, end, importance, 0.1 + 0.9 * importance,
                         1.0, self.now.isoformat(), None, 0, 'active', 0))
        self._event('memory_creation', node_id, parent=memory_id, start=start, end=end)
        self.db.commit()
        self._enforce_total()

    def associate(self, first, second, weight):
        if first == second or not 0 < weight <= 1:
            raise ValueError('Invalid association')
        left, right = sorted((first, second))
        self.db.execute('INSERT OR REPLACE INTO links VALUES (?,?,?)', (left, right, weight))
        self.db.commit()
        self._enforce_total()

    def _delete(self, memory_id, reason):
        row = self.db.execute('SELECT seq FROM units WHERE memory_id=?', (memory_id,)).fetchone()
        if row is None:
            raise KeyError(memory_id)
        payload, _ = self.store._render(memory_id)
        self.db.execute("INSERT INTO keyword_index(keyword_index,rowid,body) VALUES ('delete',?,?)", (row['seq'], payload))
        self._event('permanent_deletion', memory_id, reason=reason)
        self.db.execute('DELETE FROM units WHERE memory_id=?', (memory_id,))
        self.store._cleanup()
        self.db.commit()

    def delete(self, memory_id):
        self._delete(memory_id, 'explicit')
        self._enforce_total()

    def _enforce_active(self, protected=None):
        cap = self.config.active_bytes
        while cap is not None and self.active_index_bytes() > cap:
            order = 'u.seq' if self.config.mode in ('cache', 'permanent') else 'n.accessibility,u.seq'
            row = self.db.execute('''SELECT n.node_id FROM nodes n JOIN units u ON u.memory_id=n.memory_id
                WHERE n.is_session=1 AND n.status='active' AND n.node_id!=? ORDER BY ''' + order + ' LIMIT 1',
                (protected or '',)).fetchone()
            if row is None and protected:
                row = self.db.execute('SELECT node_id FROM nodes WHERE node_id=? AND status=\'active\'', (protected,)).fetchone()
            if row is None:
                break
            victim = row['node_id']
            if self.config.mode == 'permanent':
                self._delete(victim, 'active_index_pressure')
            else:
                self.db.execute("UPDATE nodes SET status='dormant' WHERE node_id=?", (victim,))
                self._event('demotion', victim, reason='active_index_pressure')
                self._event('dormancy', victim, reason='active_index_pressure')
                self.db.commit()

    def _enforce_total(self):
        cap = self.config.total_bytes
        if cap is None or self.store.physical_bytes() <= cap:
            return
        self.db.commit()
        self.db.execute('VACUUM')
        while self.store.physical_bytes() > cap:
            order = 'u.seq' if self.config.mode in ('cache', 'permanent') else 'n.storage_strength,u.seq'
            row = self.db.execute('''SELECT n.node_id FROM nodes n JOIN units u ON u.memory_id=n.memory_id
                WHERE n.is_session=1 ORDER BY (n.status='active'), ''' + order + ' LIMIT 1').fetchone()
            if row is None:
                # Contentless FTS can retain deletion tombstones even after the
                # last source is gone; reset its index before declaring failure.
                self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('delete-all')")
                self.db.commit()
                self.db.execute('VACUUM')
                if self.store.physical_bytes() <= cap:
                    return
                raise BudgetError('Total budget cannot fit mandatory metadata and events')
            self._delete(row['node_id'], 'total_storage_pressure')
            self.db.execute('VACUUM')

    def _rows(self, status=None, ids=None):
        sql = '''SELECT u.*,s.source_id,s.occurrence,s.timestamp,e.value AS embedding
          FROM units u JOIN sessions s USING(session_key) JOIN embeddings e ON e.digest=u.embedding_key
          JOIN nodes n ON n.memory_id=u.memory_id AND n.is_session=1 WHERE 1=1'''
        args = []
        if status:
            sql += ' AND n.status=?'; args.append(status)
        if ids is not None:
            if not ids:
                return []
            sql += ' AND u.memory_id IN (' + ','.join('?' for _ in ids) + ')'; args.extend(ids)
        result = []
        for row in self.db.execute(sql + ' ORDER BY u.seq', args).fetchall():
            item = dict(row); item['payload'], spans = self.store._render(row['memory_id'])
            for span in spans:
                span.update(session_id=row['source_id'], occurrence=row['occurrence'], timestamp=row['timestamp'])
            item['spans'] = spans; result.append(item)
        return result

    def _dormant_candidates(self, query_terms, reasons, vector):
        if not reasons or not query_terms:
            return []
        expression = ' OR '.join('"' + term + '"' for term in sorted(query_terms))
        candidates = self.db.execute('''SELECT u.memory_id FROM keyword_index
          JOIN units u ON u.seq=keyword_index.rowid JOIN nodes n ON n.memory_id=u.memory_id AND n.is_session=1
          WHERE keyword_index MATCH ? AND n.status='dormant' ORDER BY bm25(keyword_index),u.seq LIMIT ?''',
          (expression, self.config.fallback_limit)).fetchall()
        return [row['memory_id'] for row in candidates]

    def search(self, query, vector):
        """Search active first; use at most fallback_limit indexed dormant hits."""
        if self.now is None:
            raise ValueError('No clock time')
        search_start = time.perf_counter()
        active = self._rows(status='active')
        q = np.asarray(vector)
        scores = _unit_scores(active, q)
        prepared_active = _prepare_windows(active)
        active_ranking = _rank_windows(active, query, scores, prepared=prepared_active)
        active_results = active_ranking[0]
        # Preserve the fallback gate's original float64 precision for custom vectors.
        threshold_scores = scores if q.dtype == np.float64 else _unit_scores(active, q.astype(float))
        best = max([-1.0, *threshold_scores])
        query_terms = set(tokens(query))
        overlap = any(query_terms.intersection(tokens(item['text'])) for item in active_results)
        reasons = []
        if not active: reasons.append('no_active_memories')
        if active and best < self.config.fallback_threshold: reasons.append('low_semantic_similarity')
        if active and not overlap: reasons.append('no_query_token_overlap')
        active_end = time.perf_counter()
        dormant_ids = []
        if self.config.mode not in ('permanent', 'full'):
            dormant_ids = self._dormant_candidates(query_terms, reasons, q)
        dormant = self._rows(ids=dormant_ids)
        fallback_end = time.perf_counter()
        if dormant:
            results, output_bytes, windows = _rank_windows(
                active + dormant, query, scores + _unit_scores(dormant, q),
                prepared=prepared_active + _prepare_windows(dormant))
        else:
            results, output_bytes, windows = active_ranking
        ranking_end = time.perf_counter()
        recovered = sorted({item['row']['memory_id'] for item in results}.intersection(dormant_ids))
        for memory_id in recovered:
            self._event('recovery', memory_id, reasons=reasons, candidate_count=len(dormant_ids))
        self.db.commit()
        self._enforce_total()
        self.last_result_ids = {item['row']['memory_id'] for item in results}
        return {'results': results, 'fallback': bool(reasons and self.config.mode not in ('permanent','full')),
                'fallback_reasons': reasons, 'dormant_candidates': len(dormant_ids),
                'recovered_ids': recovered, 'output_bytes': output_bytes, 'candidate_windows': windows,
                'best_active_similarity': best,
                'active_search_seconds': active_end-search_start,
                'fallback_lookup_seconds': fallback_end-active_end,
                'final_ranking_seconds': ranking_end-fallback_end,
                'event_budget_seconds': time.perf_counter()-ranking_end}

    def confirm_use(self, memory_id):
        if memory_id not in self.last_result_ids:
            raise ValueError('Confirm use only for a returned memory')
        row = self.db.execute('SELECT * FROM nodes WHERE node_id=? AND is_session=1', (memory_id,)).fetchone()
        if row is None:
            raise KeyError(memory_id)
        if not self.config.reinforcement:
            if row['status'] == 'dormant':
                self.db.execute("UPDATE nodes SET status='active' WHERE node_id=?", (memory_id,))
                self._enforce_active(protected=memory_id)
                status = self.db.execute('SELECT status FROM nodes WHERE node_id=?', (memory_id,)).fetchone()
                if status and status['status'] == 'active':
                    self._event('reactivation', memory_id, reason='confirmed_use_without_reinforcement')
                self.db.commit()
                self._enforce_total()
            return
        access = row['accessibility'] + self.config.direct_boost * (1 - row['accessibility'])
        strength = row['storage_strength'] + self.config.long_boost * (1 - row['storage_strength'])
        self.db.execute('''UPDATE nodes SET accessibility=?,storage_strength=?,last_activation=?,recalls=recalls+1
                           WHERE node_id=?''', (access, strength, self.now.isoformat(), memory_id))
        self._event('reinforcement', memory_id, accessibility_before=row['accessibility'], accessibility_after=access,
                    storage_before=row['storage_strength'], storage_after=strength, reason='confirmed_use')
        for edge in self.db.execute('SELECT * FROM links WHERE left_id=? OR right_id=?', (memory_id, memory_id)).fetchall():
            neighbor = edge['right_id'] if edge['left_id'] == memory_id else edge['left_id']
            other = self.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?', (neighbor,)).fetchone()
            after = other['storage_strength'] + self.config.association_boost * edge['weight'] * (1 - other['storage_strength'])
            self.db.execute('UPDATE nodes SET storage_strength=? WHERE node_id=?', (after, neighbor))
            self._event('associative_reinforcement', neighbor, source=memory_id, before=other['storage_strength'], after=after)
        if row['status'] == 'dormant':
            self.db.execute("UPDATE nodes SET status='active' WHERE node_id=?", (memory_id,))
            self._enforce_active(protected=memory_id)
            status = self.db.execute('SELECT status FROM nodes WHERE node_id=?', (memory_id,)).fetchone()
            if status and status['status'] == 'active':
                self._event('reactivation', memory_id, reason='confirmed_use')
        self.db.commit()
        self._enforce_total()
