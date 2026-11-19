"""Public local memory API. No network service or paid API is required."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import uuid

from .configuration import ConfigurableMemory, stable_config
from .embeddings import MODEL_REVISION, SentenceTransformerEmbedder
from .stage_a_units import make_units


class BudgetError(RuntimeError):
    """An operation could not fit its data and mandatory metadata in the budget."""


class LocalEncoder:
    """CPU Sentence Transformer with token-aware, non-overlapping chunking."""
    identity = 'sentence-transformers/all-MiniLM-L6-v2@' + MODEL_REVISION

    def __init__(self, *, local_files_only=False):
        self._embedder = SentenceTransformerEmbedder(local_files_only=local_files_only)
        self.model = self._embedder.model

    def embed(self, text):
        return self._embedder.embed(text)

    def embed_chunks(self, text):
        tokenizer = self.model.tokenizer
        maximum = self.model.max_seq_length
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        size = maximum - tokenizer.num_special_tokens_to_add(pair=False)
        if size <= 0:
            raise ValueError('Invalid embedding model token limit')
        def safe(ids):
            piece = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if len(tokenizer.encode(piece, add_special_tokens=True, truncation=False)) <= maximum:
                return [piece]
            if len(ids) < 2:
                raise ValueError('Cannot fit token window')
            mid = len(ids) // 2
            return safe(ids[:mid]) + safe(ids[mid:])
        pieces = [piece for i in range(0, len(tokens), size) for piece in safe(tokens[i:i + size])] or ['']
        return self.model.encode(pieces, batch_size=32, convert_to_numpy=True, show_progress_bar=False).tolist()


@dataclass(frozen=True)
class MemoryResult:
    id: str
    text: str
    metadata: dict
    source_spans: list


@dataclass(frozen=True)
class SearchResponse:
    results: list
    fallback: bool
    fallback_reasons: list
    regeneration_count: int
    regeneration_seconds: float


class MnemoCore:
    """Configurable local memory backed by a complete SQLite snapshot.

    Changes live in memory until save() is called. Methods are not thread-safe.
    Supply an embedder with ``embed(text)`` and optionally ``embed_chunks(text)``.
    """
    def __init__(self, *, active_bytes=250_000, total_bytes=1_600_000,
                 admission='fifo', compact_dormant=True, decay=False,
                 reinforcement=False, associations=False, temporal=True,
                 reversible=True, recovery=True, separate_strength=True,
                 archive_policy='fifo', embedder=None, encoder_id=None,
                 local_files_only=False):
        for name,value in (('active_bytes',active_bytes),('total_bytes',total_bytes)):
            if isinstance(value,bool) or not isinstance(value,int) or value<=0:
                raise ValueError(name+' must be a positive integer')
        if admission not in ('fifo','lru','lfu','probation','adaptive'):
            raise ValueError('Unknown admission policy')
        if archive_policy not in ('fifo','strength'):
            raise ValueError('Unknown archive policy')
        for name, value in [('compact_dormant', compact_dormant), ('decay', decay),
                            ('reinforcement', reinforcement), ('associations', associations),
                            ('temporal', temporal), ('reversible', reversible),
                            ('recovery', recovery), ('separate_strength', separate_strength)]:
            if not isinstance(value, bool):
                raise ValueError(name + ' must be boolean')
        if embedder is None:
            if encoder_id not in (None, LocalEncoder.identity):
                raise ValueError('Default encoder identity does not match')
            embedder = LocalEncoder(local_files_only=local_files_only)
            encoder_id = LocalEncoder.identity
        elif not isinstance(encoder_id, str) or not encoder_id.strip():
            raise ValueError('A stable encoder_id is required for a custom embedder')
        if not callable(getattr(embedder, 'embed', None)):
            raise ValueError('Embedder must provide embed(text)')
        self.embedder = embedder
        self.options = dict(active_bytes=active_bytes, total_bytes=total_bytes, admission=admission,
                            compact_dormant=compact_dormant, decay=decay, reinforcement=reinforcement,
                            associations=associations, temporal=temporal, reversible=reversible,
                            recovery=recovery, separate_strength=separate_strength,
                            archive_policy=archive_policy, encoder_id=encoder_id)
        config = stable_config(active_bytes=active_bytes, total_bytes=total_bytes, admission=admission,
            compact_dormant=compact_dormant, adaptive_decay=decay, reinforcement=reinforcement,
            associative_enabled=associations, temporal_enabled=temporal)
        self._engine = ConfigurableMemory.create(config, self._embed_chunks, reversible=reversible,
            recovery=recovery, separate_strength=separate_strength, archive_policy=archive_policy)
        self.db = self._engine.db
        self.db.execute('CREATE TABLE api_metadata (memory_id TEXT PRIMARY KEY REFERENCES units(memory_id) ON DELETE CASCADE, metadata TEXT NOT NULL)')
        self.db.execute("INSERT INTO settings VALUES ('public_config',?)", (json.dumps(self.options, sort_keys=True),))
        self.db.commit()
        if self._engine.sizes()['total_sqlite_bytes'] > total_bytes:
            self.close()
            raise BudgetError('Total budget is too small for the public memory schema')

    def _embed_chunks(self, text):
        chunks = getattr(self.embedder, 'embed_chunks', None)
        return chunks(text) if callable(chunks) else [self.embedder.embed(text)]

    @contextmanager
    def _atomic(self):
        self.db.commit()
        image = self.db.serialize()
        now = self._engine.now
        previous = set(self._engine.last_result_ids)
        try:
            yield
        except Exception as exc:
            self.db.deserialize(image)
            self.db.execute('PRAGMA foreign_keys=ON')
            self._engine.now = now
            self._engine.last_result_ids = previous
            if isinstance(exc, RuntimeError) and ('budget' in str(exc).lower() or 'storage' in str(exc).lower()):
                raise BudgetError(str(exc)) from exc
            raise

    def add(self, text, metadata=None, *, timestamp=None, importance=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Memory text must be a non-empty string')
        if metadata is None: metadata = {}
        if not isinstance(metadata, dict): raise ValueError('metadata must be a dictionary')
        try: encoded_metadata = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError) as exc: raise ValueError('metadata must be JSON-serializable') from exc
        now = timestamp or datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
            raise ValueError('timestamp must be a timezone-aware datetime')
        now = now.astimezone(timezone.utc)
        with self._atomic():
            seq = self.db.execute('SELECT COALESCE(MAX(seq),-1)+1 FROM units').fetchone()[0]
            source_id = uuid.uuid4().hex
            turns = [{'role':'user','content':text}]
            unit = make_units(source_id,source_id,seq,now.isoformat(),turns,'session')[0]
            self._engine.add(seq,unit,self._embed_chunks(unit.payload),turns,now=now,importance=importance)
            if not self.db.execute('SELECT 1 FROM units WHERE memory_id=?',(unit.memory_id,)).fetchone():
                raise BudgetError('The memory cannot fit within the configured budgets')
            self.db.execute('INSERT INTO api_metadata VALUES (?,?)',(unit.memory_id,encoded_metadata));self.db.commit()
            self._engine._enforce_total()
            if not self.db.execute('SELECT 1 FROM units WHERE memory_id=?',(unit.memory_id,)).fetchone():
                raise BudgetError('The memory cannot fit within the configured budgets')
        return unit.memory_id

    def search(self, query, *, limit=5):
        if not isinstance(query,str) or not query.strip(): raise ValueError('Query must be a non-empty string')
        if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=5: raise ValueError('limit must be between 1 and 5')
        with self._atomic():
            now=datetime.now(timezone.utc)
            if self._engine.now is not None and self._engine.now>now:now=self._engine.now
            self._engine.refresh(now)
            output=self._engine.search(query,self.embedder.embed(query))
            items=[]
            for item in output['results']:
                identity=item['row']['memory_id']
                row=self.db.execute('SELECT metadata FROM api_metadata WHERE memory_id=?',(identity,)).fetchone()
                if row is None:continue
                from .stage_a_correction import clipped_spans
                items.append(MemoryResult(identity,item['text'],json.loads(row['metadata']),clipped_spans(item)))
                if len(items)>=limit:break
            self._engine.last_result_ids={item.id for item in items}
            return SearchResponse(items,output['fallback'],output['fallback_reasons'],
                                  output.get('regeneration_count',0),output.get('regeneration_seconds',0.0))

    def confirm_use(self, memory_id):
        with self._atomic():self._engine.confirm_use(memory_id)

    def delete(self, memory_id):
        with self._atomic():
            self._engine.delete(memory_id)
            # Compact deleted rows and FTS tombstones out of the next snapshot.
            self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('optimize')")
            self.db.commit()
            self.db.execute('VACUUM')

    def inspect(self, memory_id):
        row=self.db.execute('''SELECT n.*,m.metadata FROM nodes n JOIN api_metadata m ON n.memory_id=m.memory_id
            WHERE n.node_id=? AND n.is_session=1''',(memory_id,)).fetchone()
        if row is None:raise KeyError(memory_id)
        spans=self.db.execute('''SELECT b.text FROM spans s JOIN blobs b ON b.digest=s.blob_key
            WHERE s.memory_id=? AND s.relation='target' ORDER BY s.position''',(memory_id,)).fetchall()
        return {'id':memory_id,'text':'\n'.join(r['text'] for r in spans),'metadata':json.loads(row['metadata']),
                'status':row['status'],'accessibility':row['accessibility'],'storage_strength':row['storage_strength'],
                'importance':row['importance'],'last_activation':row['last_activation'],'recalls':row['recalls']}

    def list_memories(self):
        ids=[r[0] for r in self.db.execute('SELECT memory_id FROM units ORDER BY seq')]
        return [self.inspect(identity) for identity in ids]

    def stats(self):return self._engine.sizes()
    def events(self):return self._engine.events()
    def close(self):self._engine.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def save(self,path):
        """Atomically replace a snapshot. This does not enable autosave."""
        target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
        self.db.commit();image=self.db.serialize()
        name=None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.mnemo-',delete=False) as f:
                name=f.name;f.write(image);f.flush();os.fsync(f.fileno())
            os.replace(name,target)
        finally:
            if name and os.path.exists(name):os.unlink(name)

    @classmethod
    def load(cls,path,*,embedder=None,encoder_id=None,local_files_only=False):
        image=Path(path).read_bytes();probe=sqlite3.connect(':memory:');probe.row_factory=sqlite3.Row
        try:
            probe.deserialize(image)
            row=probe.execute("SELECT value FROM settings WHERE key='public_config'").fetchone()
            if row is None:raise ValueError('Not a MnemoCore snapshot')
            options=json.loads(row['value'])
        except sqlite3.DatabaseError as exc:raise ValueError('Invalid MnemoCore snapshot') from exc
        finally:probe.close()
        expected=options.pop('encoder_id')
        if encoder_id is not None and encoder_id!=expected:raise ValueError('Encoder identity does not match snapshot')
        if embedder is not None and encoder_id!=expected:raise ValueError('Encoder identity does not match snapshot')
        result=cls(**options,embedder=embedder,encoder_id=expected,local_files_only=local_files_only)
        try:
            expected_internal=result.db.execute("SELECT value FROM settings WHERE key='config'").fetchone()['value']
            result.db.deserialize(image);result.db.execute('PRAGMA foreign_keys=ON')
            actual_internal=result.db.execute("SELECT value FROM settings WHERE key='config'").fetchone()
            if actual_internal is None or json.loads(actual_internal['value'])!=json.loads(expected_internal):
                raise ValueError('Snapshot internal configuration does not match public configuration')
            row=result.db.execute('SELECT MAX(time) AS time FROM events').fetchone()
            result._engine.now=datetime.fromisoformat(row['time']) if row['time'] else None
            if result.stats()['total_sqlite_bytes']>options['total_bytes'] or result.stats()['active_index_bytes']>options['active_bytes']:
                raise BudgetError('Snapshot exceeds configured budgets')
            return result
        except Exception:
            result.close();raise
