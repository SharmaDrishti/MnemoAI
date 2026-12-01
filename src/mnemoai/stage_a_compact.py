"""Source-linked compact Stage A store; not a dormant memory architecture."""
import hashlib,sqlite3,struct
import numpy as np


def key(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()


class CompactStore:
    """SQLite owns all retrievable text; shared blobs are exact, never semantic merges."""
    def __init__(self,policy='fifo',byte_budget=None,*,page_size=None):
        if policy not in ('fifo','length'):raise ValueError('Unknown policy')
        if byte_budget is not None and (isinstance(byte_budget,bool) or not isinstance(byte_budget,int) or byte_budget<1):raise ValueError('Invalid budget')
        self.policy=policy;self.byte_budget=byte_budget;self.db=sqlite3.connect(':memory:');self.db.row_factory=sqlite3.Row
        if page_size == 1024:
            self.db.execute('PRAGMA page_size=1024')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE sessions (session_key TEXT PRIMARY KEY, source_id TEXT NOT NULL, occurrence INTEGER NOT NULL, timestamp TEXT NOT NULL);
        CREATE TABLE blobs (digest TEXT PRIMARY KEY, text TEXT NOT NULL);
        CREATE TABLE embeddings (digest TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE units (seq INTEGER PRIMARY KEY, memory_id TEXT UNIQUE NOT NULL, session_key TEXT NOT NULL REFERENCES sessions(session_key),
          embedding_key TEXT NOT NULL REFERENCES embeddings(digest), priority INTEGER NOT NULL);
        CREATE TABLE spans (memory_id TEXT NOT NULL REFERENCES units(memory_id) ON DELETE CASCADE, position INTEGER NOT NULL,
          turn_index INTEGER NOT NULL, speaker TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
          relation TEXT NOT NULL, blob_key TEXT NOT NULL REFERENCES blobs(digest), PRIMARY KEY(memory_id,position));
        CREATE INDEX units_priority ON units(priority,seq);
        CREATE INDEX units_session ON units(session_key);
        CREATE INDEX units_embedding ON units(embedding_key);
        CREATE INDEX spans_blob ON spans(blob_key);
        ''')
        if byte_budget is not None and self.physical_bytes()>byte_budget:self.db.close();raise ValueError('Budget smaller than empty schema')

    def physical_bytes(self):return self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0]

    def _cleanup(self):
        self.db.execute('DELETE FROM blobs WHERE NOT EXISTS (SELECT 1 FROM spans WHERE spans.blob_key=blobs.digest)')
        self.db.execute('DELETE FROM embeddings WHERE NOT EXISTS (SELECT 1 FROM units WHERE units.embedding_key=embeddings.digest)')
        self.db.execute('DELETE FROM sessions WHERE NOT EXISTS (SELECT 1 FROM units WHERE units.session_key=sessions.session_key)')

    def add(self,seq,unit,vectors,source_turns):
        """Store only supplied source spans; verify reconstruction against the unit."""
        session_key=key(f'{unit.session_id}\0{unit.occurrence}\0{unit.timestamp}')
        matrix=np.asarray(vectors,dtype='<f4')
        if matrix.ndim!=2 or not matrix.size or not np.isfinite(matrix).all():raise ValueError('Invalid embedding matrix')
        encoded=struct.pack('<I',matrix.shape[1])+matrix.tobytes(order='C')
        emb_key=hashlib.sha256(encoded).hexdigest()
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)',(session_key,unit.session_id,unit.occurrence,unit.timestamp))
            self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?)',(emb_key,encoded))
            self.db.execute('INSERT INTO units VALUES (?,?,?,?,?)',(seq,unit.memory_id,session_key,emb_key,len(unit.target_text.encode())))
            for position,span in enumerate(unit.spans):
                text=source_turns[span.turn_index]['content'][span.start:span.end];digest=key(text)
                self.db.execute('INSERT OR IGNORE INTO blobs VALUES (?,?)',(digest,text))
                self.db.execute('INSERT INTO spans VALUES (?,?,?,?,?,?,?,?)',(unit.memory_id,position,span.turn_index,span.speaker,span.start,span.end,span.relation,digest))
            payload,_=self._render(unit.memory_id)
            if payload!=unit.payload:raise ValueError('Stored span reconstruction does not match payload')
        removed=[]
        while self.byte_budget is not None and self.physical_bytes()>self.byte_budget:
            order='seq' if self.policy=='fifo' else 'priority,seq'
            victim=self.db.execute('SELECT memory_id FROM units ORDER BY '+order+' LIMIT 1').fetchone()
            if victim is None:raise RuntimeError('Cannot meet storage budget')
            with self.db:self.db.execute('DELETE FROM units WHERE memory_id=?',(victim[0],));self._cleanup()
            removed.append(victim[0]);self.db.execute('VACUUM')
        return removed

    def _render(self,memory_id):
        rows=self.db.execute('''SELECT s.*,b.text FROM spans s JOIN blobs b ON b.digest=s.blob_key
                                WHERE s.memory_id=? ORDER BY s.position''',(memory_id,)).fetchall()
        pieces=[];locations=[];length=0;has_context=False
        for r in rows:
            if r['relation']=='target':
                prefix=('\n' if pieces else '')+r['speaker']+': '
            else:
                prefix=('\n[context]\n' if not has_context else '\n')+r['relation']+' '+r['speaker']+': ';has_context=True
            pieces.append(prefix);length+=len(prefix);start=length;pieces.append(r['text']);length+=len(r['text'])
            locations.append({'turn_index':r['turn_index'],'speaker':r['speaker'],'start':r['start'],'end':r['end'],
                              'relation':r['relation'],'payload_start':start,'payload_end':length})
        return ''.join(pieces),locations

    def rows(self):
        result=[]
        for r in self.db.execute('''SELECT u.*,s.source_id,s.occurrence,s.timestamp,e.value AS embedding
                 FROM units u JOIN sessions s USING(session_key) JOIN embeddings e ON e.digest=u.embedding_key ORDER BY u.seq''').fetchall():
            obj=dict(r);obj['payload'],spans=self._render(r['memory_id'])
            for span in spans:span.update(session_id=r['source_id'],occurrence=r['occurrence'],timestamp=r['timestamp'])
            obj['spans']=spans;result.append(obj)
        return result

    def sizes(self):
        sql='SELECT COALESCE(sum(length(CAST(text AS BLOB))),0) FROM blobs WHERE '
        target='EXISTS(SELECT 1 FROM spans WHERE spans.blob_key=blobs.digest AND relation="target")'
        context='EXISTS(SELECT 1 FROM spans WHERE spans.blob_key=blobs.digest AND relation!="target")'
        target_only=self.db.execute(sql+target+' AND NOT '+context).fetchone()[0]
        context_only=self.db.execute(sql+context+' AND NOT '+target).fetchone()[0]
        shared=self.db.execute(sql+target+' AND '+context).fetchone()[0]
        embedding=self.db.execute('SELECT COALESCE(sum(length(CAST(value AS BLOB))),0) FROM embeddings').fetchone()[0]
        # Estimate logical metadata bytes separately from SQLite record/page overhead.
        # Integers are conservatively represented as eight bytes here; SQLite's
        # actual variable-length representation can be smaller.
        def logical(table,columns,integers=0):
            expression='+'.join('length(CAST('+column+' AS BLOB))' for column in columns)
            return self.db.execute('SELECT COALESCE(sum('+expression+'+'+str(integers*8)+'),0) FROM '+table).fetchone()[0]
        metadata=(logical('sessions',['session_key','source_id','timestamp'],1)
                  +logical('units',['memory_id','session_key','embedding_key'],2)
                  +logical('spans',['memory_id','speaker','relation','blob_key'],4)
                  +logical('blobs',['digest'])+logical('embeddings',['digest']))
        try:
            pages={r['name']:r['bytes'] for r in self.db.execute('SELECT name,SUM(pgsize) AS bytes FROM dbstat GROUP BY name')}
            index_names=[r['name'] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='index'")]
            index_pages=sum(pages.get(name,0) for name in index_names)
            table_pages={k:v for k,v in pages.items() if k not in index_names}
        except sqlite3.OperationalError:
            index_pages=None;table_pages=None
        return {'unit_count':self.db.execute('SELECT count(*) FROM units').fetchone()[0],
                'unique_target_only_bytes':target_only,'unique_context_only_bytes':context_only,'unique_shared_text_bytes':shared,
                'embedding_bytes':embedding,'metadata_logical_estimate_bytes':metadata,'table_page_bytes':table_pages,
                'index_page_bytes':index_pages,'free_page_bytes':self.db.execute('PRAGMA freelist_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0],
                'sqlite_file_bytes':self.physical_bytes()}

    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
