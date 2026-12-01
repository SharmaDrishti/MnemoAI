"""Stage C experiment: compact dormant storage and bounded admission.

This module leaves the Stage B implementation intact. Regeneration receives
only a retained SQLite payload and must never consult a benchmark archive.
"""
from dataclasses import dataclass
import hashlib
import json
import struct
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np
from .importance import importance_features, semantic_importance
from .operations import BudgetError
from .reversible import ReversibleConfig, ReversibleMemory
from .temporal import TemporalFactStore


@dataclass(frozen=True)
class CognitiveConfig(ReversibleConfig):
    compact_dormant: bool = True
    admission: str = 'adaptive'
    probation_limit: int = 4
    temporal_enabled: bool = True
    associative_enabled: bool = True
    adaptive_decay: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.mode != 'reversible':
            raise ValueError('Stage C requires reversible storage mode')
        if self.admission not in ('fifo','lru','lfu','probation','adaptive'):
            raise ValueError('Unknown admission policy')
        if isinstance(self.probation_limit,bool) or not isinstance(self.probation_limit,int) or self.probation_limit < 1:
            raise ValueError('probation_limit must be positive')


class CognitiveMemory(ReversibleMemory):
    """Optional compact dormant vectors, probation and explicit temporal facts."""
    def __init__(self, config, encoder, *, page_size=None):
        self.encoder = encoder
        self._pending = None
        self.configure_regeneration_cache(0)
        self.regeneration_count = 0
        self.regeneration_seconds = 0.0
        self.regeneration_peak_bytes = 0
        self.regeneration_candidate_bytes = 0
        super().__init__(config, page_size=page_size)
        self.db.executescript('''
        CREATE TABLE admission_state (memory_id TEXT PRIMARY KEY REFERENCES units(memory_id) ON DELETE CASCADE,
            last_touch INTEGER NOT NULL, use_count INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE probation (memory_id TEXT PRIMARY KEY REFERENCES units(memory_id) ON DELETE CASCADE,
            entered_seq INTEGER NOT NULL);
        CREATE TRIGGER admission_new_node AFTER INSERT ON nodes WHEN NEW.is_session=1 BEGIN
          INSERT INTO admission_state(memory_id,last_touch,use_count)
          SELECT NEW.memory_id,seq,0 FROM units WHERE memory_id=NEW.memory_id;
        END;
        ''')
        self._empty_key = hashlib.sha256(b'').hexdigest()
        self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?)',(self._empty_key,b''))
        if config.temporal_enabled:
            template=TemporalFactStore(':memory:')
            statements=[r[0] for r in template.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name IN ('facts','fact_events') ORDER BY name").fetchall()]
            template.close()
            for statement in statements:self.db.execute(statement)
            self.temporal=TemporalFactStore.__new__(TemporalFactStore)
            self.temporal.db=self.db
        else:
            self.temporal=None
        self.db.commit()
        if config.total_bytes is not None and self.store.physical_bytes()>config.total_bytes:
            self.close();raise BudgetError('Total budget cannot fit Stage C schema')

    @classmethod
    def restore(cls,path,config,encoder):
        result=cls(config,encoder)
        try:
            result.db.deserialize(Path(path).read_bytes())
            result.db.execute('PRAGMA foreign_keys=ON')
            stored=result.db.execute("SELECT value FROM settings WHERE key='config'").fetchone()
            if stored is None or json.loads(stored['value'])!=asdict(config):raise ValueError('Snapshot configuration does not match')
            row=result.db.execute('SELECT MAX(time) AS time FROM events').fetchone()
            result.now=datetime.fromisoformat(row['time']) if row['time'] else None
            if config.total_bytes is not None and result.store.physical_bytes()>config.total_bytes:raise ValueError('Snapshot exceeds total budget')
            if config.active_bytes is not None and result.active_index_bytes()>config.active_bytes:raise ValueError('Snapshot exceeds active budget')
            return result
        except Exception:
            result.close();raise

    def refresh(self, now):
        if self.config.adaptive_decay:
            return super().refresh(now)
        # Keep the clock monotonic with no strength or accessibility decay.
        if self.now is not None and now < self.now:raise ValueError('Clock cannot move backwards')
        self.now=now
        self.db.execute('UPDATE nodes SET updated_at=?',(now.isoformat(),))
        self.db.commit();self._enforce_total()

    @staticmethod
    def _decode(blob):
        width=struct.unpack('<I',blob[:4])[0]
        return np.frombuffer(blob[4:],dtype='<f4').reshape(-1,width).astype(float)

    def _novelty(self, vectors):
        matrix=np.asarray(vectors,dtype=float)
        candidate=matrix.mean(axis=0)
        if not np.linalg.norm(candidate):return 0.0
        best=0.0
        for row in super()._rows(status='active'):
            existing=self._decode(row['embedding']).mean(axis=0)
            denom=np.linalg.norm(candidate)*np.linalg.norm(existing)
            if denom:best=max(best,float(candidate@existing/denom))
        return 1.0-min(1.0,max(0.0,best))

    def add(self,seq,unit,vectors,source_turns,*,now,importance=None):
        novelty=self._novelty(vectors)
        score=semantic_importance(unit.target_text,novelty) if importance is None else importance
        # Distinctiveness can increase the score, but cannot by itself serve as
        # an importance signal. An explicit importance is a caller observation.
        has_signal=any(importance_features(unit.target_text).values()) or (importance is not None and importance>=.35)
        self._pending={'id':unit.memory_id,'novelty':novelty,'has_signal':has_signal}
        try:super().add(seq,unit,vectors,source_turns,now=now,importance=score)
        finally:self._pending=None

    def _mark_probation(self,memory_id):
        seq=self.db.execute('SELECT seq FROM units WHERE memory_id=?',(memory_id,)).fetchone()[0]
        self.db.execute('INSERT OR REPLACE INTO probation VALUES (?,?)',(memory_id,seq))
        while self.db.execute('SELECT count(*) FROM probation').fetchone()[0]>self.config.probation_limit:
            self.db.execute('DELETE FROM probation WHERE memory_id=(SELECT memory_id FROM probation ORDER BY entered_seq LIMIT 1)')
        self._event('probation',memory_id,reason='active_admission_rejected')

    def _compact(self,memory_id):
        if not self.config.compact_dormant:return
        self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?)',(self._empty_key,b''))
        self.db.execute('UPDATE units SET embedding_key=? WHERE memory_id=?',(self._empty_key,memory_id))
        self.store._cleanup()

    def _demote(self,memory_id,reason):
        self.db.execute("UPDATE nodes SET status='dormant' WHERE node_id=?",(memory_id,))
        self._event('demotion',memory_id,reason=reason)
        self._event('dormancy',memory_id,reason=reason)
        self._compact(memory_id)
        self.db.commit()

    def _enforce_active(self, protected=None):
        cap=self.config.active_bytes
        while cap is not None and self.active_index_bytes()>cap:
            rows=self.db.execute('''SELECT n.*,u.seq,a.last_touch,a.use_count FROM nodes n
              JOIN units u ON u.memory_id=n.memory_id JOIN admission_state a ON a.memory_id=u.memory_id
              WHERE n.is_session=1 AND n.status='active' ORDER BY u.seq''').fetchall()
            candidates=[r for r in rows if r['node_id']!=protected] or rows
            if not candidates:break
            policy=self.config.admission
            newest=next((r for r in candidates if self._pending and r['node_id']==self._pending['id']),None)
            incumbents=[r for r in candidates if newest is None or r['node_id']!=newest['node_id']]
            if not protected and newest is not None and incumbents and policy in ('probation','adaptive'):
                victim=newest
                if policy=='adaptive':
                    def value(r):return .5*r['importance']+.25*r['storage_strength']+.25*r['accessibility']+.1*min(r['use_count'],3)/3
                    incumbent=min(incumbents,key=lambda r:(value(r),r['seq']))
                    candidate=.5*newest['importance']+.25*self._pending['novelty']+.25*newest['accessibility']
                    if self._pending['has_signal'] and newest['importance']>=.35 and candidate>=value(incumbent)+.05:victim=incumbent
                if victim['node_id']==newest['node_id']:self._mark_probation(victim['node_id'])
            elif policy=='lru':victim=min(candidates,key=lambda r:(r['last_touch'],r['seq']))
            elif policy=='lfu':victim=min(candidates,key=lambda r:(r['use_count'],r['last_touch'],r['seq']))
            elif policy=='adaptive':victim=min(candidates,key=lambda r:(r['accessibility'],r['seq']))
            else:victim=min(candidates,key=lambda r:r['seq'])
            self._demote(victim['node_id'],'active_index_pressure')

    def _encode(self,payload,memory_id):
        if self.encoder is None:raise RuntimeError('A local encoder is required to regenerate dormant embeddings')
        start=time.perf_counter();vectors=self.encoder(payload);elapsed=time.perf_counter()-start
        matrix=np.asarray(vectors,dtype='<f4')
        if matrix.ndim!=2 or not matrix.size or not np.isfinite(matrix).all():raise ValueError('Invalid regenerated embedding')
        blob=struct.pack('<I',matrix.shape[1])+matrix.tobytes(order='C')
        self.regeneration_count+=1;self.regeneration_seconds+=elapsed
        self.regeneration_peak_bytes=max(self.regeneration_peak_bytes,len(blob))
        self.regeneration_candidate_bytes+=len(blob)
        self._event('embedding_regeneration',memory_id,seconds=elapsed,temporary_bytes=len(blob))
        return blob

    def configure_regeneration_cache(self, limit):
        self.regeneration_cache_limit = limit
        self.clear_regeneration_cache()

    def clear_regeneration_cache(self):
        self._regeneration_cache = {}
        self._regeneration_cache_hits = 0

    @staticmethod
    def _cache_charge(identity, blob):
        return len(identity.encode('utf-8')) + len(blob) + 32 + 256

    def regeneration_cache_status(self):
        return {
            'byte_limit': self.regeneration_cache_limit,
            'bytes': sum(self._cache_charge(identity, blob)
                         for identity, (_, blob) in self._regeneration_cache.items()),
            'entries': len(self._regeneration_cache),
            'hits': self._regeneration_cache_hits,
        }

    def _recover_cached(self, missing):
        # Only the current bounded candidate set can retain vectors.
        cache = self._regeneration_cache
        candidates = {row['memory_id'] for row in missing}
        for identity in tuple(cache):
            if identity not in candidates:
                del cache[identity]
        used = self.regeneration_cache_status()['bytes']
        for row in missing:
            identity = row['memory_id']
            digest = hashlib.sha256(row['payload'].encode('utf-8')).digest()
            previous = cache.get(identity)
            if previous is not None and previous[0] == digest:
                row['embedding'] = previous[1]
                self._regeneration_cache_hits += 1
                continue
            if previous is not None:
                used -= self._cache_charge(identity, previous[1])
                del cache[identity]
            row['embedding'] = self._encode(row['payload'], identity)
            charge = self._cache_charge(identity, row['embedding'])
            if used + charge <= self.regeneration_cache_limit:
                cache[identity] = (digest, row['embedding'])
                used += charge

    def _rows(self, status=None, ids=None, *, regenerate=True):
        rows = super()._rows(status=status, ids=ids)
        if regenerate:
            missing = [row for row in rows if not row['embedding']]
            if ids is not None and self.regeneration_cache_limit:
                self._recover_cached(missing)
            else:
                for row in missing:
                    row['embedding'] = self._encode(row['payload'], row['memory_id'])
        return rows

    def search(self, query, vector):
        self.regeneration_count = 0
        self.regeneration_seconds = 0.0
        self.regeneration_peak_bytes = 0
        self.regeneration_candidate_bytes = 0
        self._regeneration_cache_hits = 0
        result = super().search(query, vector)
        if self._regeneration_cache:
            cache = self._regeneration_cache
            placeholders = ','.join('?' for _ in cache)
            retained = {row[0] for row in self.db.execute(
                f'SELECT memory_id FROM units WHERE memory_id IN ({placeholders})', tuple(cache))}
            for identity in tuple(cache):
                if identity not in retained:
                    del cache[identity]
        result.update(regeneration_count=self.regeneration_count, regeneration_seconds=self.regeneration_seconds,
                      regeneration_peak_bytes=self.regeneration_peak_bytes,
                      regeneration_candidate_bytes=self.regeneration_candidate_bytes)
        return result

    def confirm_use(self,memory_id):
        if memory_id not in self.last_result_ids:raise ValueError('Confirm use only for a returned memory')
        row=self.db.execute('SELECT status FROM nodes WHERE node_id=? AND is_session=1',(memory_id,)).fetchone()
        if row is None:raise KeyError(memory_id)
        if row['status']=='dormant' and self.config.compact_dormant:
            payload,_=self.store._render(memory_id)
            blob=self._encode(payload,memory_id);digest=hashlib.sha256(blob).hexdigest()
            self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?)',(digest,blob))
            self.db.execute('UPDATE units SET embedding_key=? WHERE memory_id=?',(digest,memory_id))
            self.db.commit()
        tick=self.db.execute('SELECT COALESCE(MAX(last_touch),0)+1 FROM admission_state').fetchone()[0]
        self.db.execute('UPDATE admission_state SET last_touch=?,use_count=use_count+1 WHERE memory_id=?',(tick,memory_id))
        self.db.execute('DELETE FROM probation WHERE memory_id=?',(memory_id,))
        if not self.config.associative_enabled:
            # Suppress associations for this call without destroying links.
            saved=self.db.execute('SELECT left_id,right_id,weight FROM links').fetchall()
            self.db.execute('DELETE FROM links')
            try:super().confirm_use(memory_id)
            finally:
                for edge in saved:
                    if self.db.execute('SELECT count(*) FROM nodes WHERE node_id IN (?,?)',(edge['left_id'],edge['right_id'])).fetchone()[0]==2:
                        self.db.execute('INSERT OR IGNORE INTO links VALUES (?,?,?)',tuple(edge))
                self.db.commit();self._enforce_total()
        else:super().confirm_use(memory_id)

    def add_fact(self,*args,**kwargs):
        if self.temporal is None:raise RuntimeError('Temporal knowledge is disabled')
        fact=self.temporal.add(*args,**kwargs)
        self._enforce_total()
        return fact

    def lookup_fact(self,*args,**kwargs):
        if self.temporal is None:raise RuntimeError('Temporal knowledge is disabled')
        return self.temporal.lookup(*args,**kwargs)
