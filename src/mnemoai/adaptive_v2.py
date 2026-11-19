"""Experimental dual-strength adaptive memory, separate from MnemoAI v1."""
from dataclasses import dataclass
from datetime import datetime
import math
from .adaptive import AdaptiveConfig, AdaptiveMemoryStore
from .memory import _cosine, _vector


@dataclass(frozen=True)
class V2Config(AdaptiveConfig):
    short_rate: float = 0.10
    long_rate: float = 0.002
    short_weight: float = 0.35
    initial_long_floor: float = 0.10
    recall_short_boost: float = 0.3
    recall_long_boost: float = 0.1
    experience_boost: float = 0.05
    use_adaptive_decay: bool = True
    use_consolidation: bool = True
    use_associations: bool = True

    def __post_init__(self):
        super().__post_init__()
        vals=(self.short_rate,self.long_rate,self.short_weight,self.initial_long_floor,self.recall_short_boost,self.recall_long_boost,self.experience_boost)
        if not all(math.isfinite(v) for v in vals) or self.short_rate < 0 or self.long_rate < 0:
            raise ValueError('Rates and parameters must be finite and nonnegative')
        if any(not 0 <= v <= 1 for v in vals[2:]):
            raise ValueError('Weights and boosts must be between 0 and 1')
        if self.ingestion_boost != 0:
            raise ValueError('V2 uses experience_boost rather than v1 ingestion_boost')
        if not all(isinstance(v,bool) for v in (self.use_adaptive_decay,self.use_consolidation,self.use_associations)):
            raise ValueError('Ablation switches must be boolean')


class DualStrengthMemoryStore(AdaptiveMemoryStore):
    """Short and long components are persisted; retention is their weighted sum."""
    def _score(self, short, long):
        return self.config.short_weight*short+(1-self.config.short_weight)*long

    def _refresh_and_enforce(self):
        if not self._adaptive_ready:
            return
        now=self._now()
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS v2_state (memory_id INTEGER PRIMARY KEY, short REAL NOT NULL, long REAL NOT NULL, updated_at TEXT NOT NULL)')
            self.db.execute('DELETE FROM v2_state WHERE memory_id NOT IN (SELECT id FROM memories)')
            self._cleanup_graph()
            rows=self.db.execute('SELECT m.id,m.salience,v.short,v.long,v.updated_at FROM memories m JOIN v2_state v ON v.memory_id=m.id').fetchall()
            if len(rows)!=self.db.execute('SELECT count(*) FROM memories').fetchone()[0]:
                raise ValueError('V2 state is missing for a memory')
            for r in rows:
                days=(now-datetime.fromisoformat(r['updated_at'])).total_seconds()/86400
                if days<0: raise ValueError('Clock cannot move backwards')
                importance=r['salience'] if self.config.use_adaptive_decay else 0.0
                short=r['short']*math.exp(-self.config.short_rate*days)
                long=r['long']*math.exp(-self.config.long_rate*(1-0.75*importance)*days)
                self.db.execute('UPDATE v2_state SET short=?,long=?,updated_at=? WHERE memory_id=?',(short,long,now.isoformat(),r['id']))
                self.db.execute('UPDATE memories SET retention=? WHERE id=?',(self._score(short,long),r['id']))
            self._record_time(now)

    def add(self,text,*,salience=1.0,source_id=None):
        self._refresh_and_enforce()
        if self.config.use_associations and self.config.use_consolidation and self.config.experience_boost:
            raw=self.embedder.embed_chunks(text.strip()) if hasattr(self.embedder,'embed_chunks') else [self.embedder.embed(text.strip())]
            vectors=[_vector(v) for v in raw]
            incoming=_vector([sum(v[i] for v in vectors)/len(vectors) for i in range(len(vectors[0]))])
            nearby=[(_cosine(incoming,m.embedding),m) for m in self._rows()]
            nearby=sorted((p for p in nearby if p[0]>=self.config.association_threshold),key=lambda p:(-p[0],p[1].id))
            with self.db:
                for similarity,memory in nearby[:self.config.max_neighbors]:
                    state=self.db.execute('SELECT short,long FROM v2_state WHERE memory_id=?',(memory.id,)).fetchone()
                    long=state['long']+self.config.experience_boost*min(1.,similarity)*(1-state['long'])
                    self.db.execute('UPDATE v2_state SET long=? WHERE memory_id=?',(long,memory.id))
                    self.db.execute('UPDATE memories SET retention=? WHERE id=?',(self._score(state['short'],long),memory.id))
                    self._event('experience_consolidation',memory.id,before=state['long'],after=long,similarity=similarity)
        # The trigger assigns a score before the base class makes eviction choices.
        self.db.execute('DROP TRIGGER IF EXISTS v2_insert_state')
        self.db.execute(f'''CREATE TEMP TRIGGER v2_insert_state AFTER INSERT ON memories BEGIN
          INSERT INTO v2_state VALUES (NEW.id,1.0,{self.config.initial_long_floor}+(1.0-{self.config.initial_long_floor})*NEW.salience,NEW.created_at);
          UPDATE memories SET retention={self.config.short_weight}+(1.0-{self.config.short_weight})*({self.config.initial_long_floor}+(1.0-{self.config.initial_long_floor})*NEW.salience) WHERE id=NEW.id;
        END''')
        try: result=super().add(text,salience=salience,source_id=source_id)
        finally:self.db.execute('DROP TRIGGER IF EXISTS v2_insert_state')
        self._refresh_and_enforce()
        return result

    def reinforce(self,memory_id):
        self._refresh_and_enforce()
        row=self.db.execute('SELECT short,long FROM v2_state WHERE memory_id=?',(memory_id,)).fetchone()
        if row is None:raise KeyError(memory_id)
        with self.db:
            short=row['short']+self.config.recall_short_boost*(1-row['short'])
            long=row['long']+(self.config.recall_long_boost*(1-row['long']) if self.config.use_consolidation else 0)
            self.db.execute('UPDATE v2_state SET short=?,long=? WHERE memory_id=?',(short,long,memory_id))
            self.db.execute('UPDATE adaptive_state SET direct_recalls=direct_recalls+1 WHERE memory_id=?',(memory_id,))
            self.db.execute('UPDATE memories SET retention=? WHERE id=?',(self._score(short,long),memory_id))
            self._event('v2_recall',memory_id,short_before=row['short'],short_after=short,long_before=row['long'],long_after=long)
            if self.config.use_associations and self.config.use_consolidation:
                edges=self.db.execute('SELECT CASE WHEN left_id=? THEN right_id ELSE left_id END AS neighbor,weight FROM associations WHERE left_id=? OR right_id=? ORDER BY weight DESC,neighbor LIMIT ?', (memory_id,memory_id,memory_id,self.config.max_neighbors)).fetchall()
                for edge in edges:
                    other=self.db.execute('SELECT short,long FROM v2_state WHERE memory_id=?',(edge['neighbor'],)).fetchone()
                    new=other['long']+self.config.association_boost*edge['weight']*(1-other['long'])
                    self.db.execute('UPDATE v2_state SET long=? WHERE memory_id=?',(new,edge['neighbor']))
                    self.db.execute('UPDATE memories SET retention=? WHERE id=?',(self._score(other['short'],new),edge['neighbor']))
                    self._event('v2_association',edge['neighbor'],source_id=memory_id,long_before=other['long'],long_after=new)

    def components(self,memory_id):
        self._refresh_and_enforce()
        row=self.db.execute('SELECT v.short,v.long,m.salience,m.retention FROM v2_state v JOIN memories m ON m.id=v.memory_id WHERE v.memory_id=?',(memory_id,)).fetchone()
        if row is None:raise KeyError(memory_id)
        return dict(row)
