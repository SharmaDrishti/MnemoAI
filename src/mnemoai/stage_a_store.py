"""SQLite byte-accounted experimental store for Stage A; independent of v1/v2."""
import json
import sqlite3


class StageAStore:
    """Physical in-memory SQLite page budget, including rows and indexes.

    Serialization is the actual SQLite file image. No external text archive or
    external index is consulted for retrieval. Experiments use a separate
    pretrained-model cache only to avoid recomputing inputs during ingestion.
    """
    def __init__(self, policy='fifo', byte_budget=None):
        if policy not in ('fifo','length'):
            raise ValueError('Unknown policy')
        if byte_budget is not None and (not isinstance(byte_budget,int) or isinstance(byte_budget,bool) or byte_budget<1):
            raise ValueError('byte_budget must be a positive integer')
        self.policy=policy;self.byte_budget=byte_budget;self.db=sqlite3.connect(':memory:');self.db.row_factory=sqlite3.Row
        self.db.executescript('''CREATE TABLE units (seq INTEGER PRIMARY KEY, memory_id TEXT UNIQUE NOT NULL,
          target TEXT NOT NULL, payload TEXT NOT NULL, metadata TEXT NOT NULL,
          embedding TEXT NOT NULL, priority INTEGER NOT NULL);
          CREATE INDEX units_priority ON units(priority,seq);''')
        if byte_budget is not None and self.physical_bytes()>byte_budget:
            self.db.close();raise ValueError('Budget cannot fit empty SQLite schema')

    def physical_bytes(self):
        return self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0]

    def add(self, seq, unit, vectors):
        metadata=json.dumps(unit.metadata(),ensure_ascii=False,sort_keys=True)
        embedding=json.dumps(vectors,allow_nan=False)
        with self.db:
            self.db.execute('INSERT INTO units VALUES (?,?,?,?,?,?,?)',
                            (seq,unit.memory_id,unit.target_text,unit.payload,metadata,embedding,len(unit.target_text.encode('utf-8'))))
        removed=[]
        while self.byte_budget is not None and self.physical_bytes()>self.byte_budget:
            order='seq' if self.policy=='fifo' else 'priority,seq'
            victim=self.db.execute('SELECT memory_id FROM units ORDER BY '+order+' LIMIT 1').fetchone()
            if victim is None:raise RuntimeError('Cannot meet physical-byte budget')
            with self.db:self.db.execute('DELETE FROM units WHERE memory_id=?',(victim[0],))
            removed.append(victim[0]);self.db.execute('VACUUM')
        return removed

    def rows(self):
        return [dict(row) for row in self.db.execute('SELECT * FROM units ORDER BY seq')]

    def sizes(self):
        row=self.db.execute('''SELECT count(*),COALESCE(sum(length(CAST(target AS BLOB))+length(CAST(payload AS BLOB))),0),
          COALESCE(sum(length(CAST(embedding AS BLOB))),0),COALESCE(sum(length(CAST(metadata AS BLOB))),0) FROM units''').fetchone()
        return {'unit_count':row[0],'stored_text_bytes':row[1],'embedding_json_bytes':row[2],
                'metadata_json_bytes':row[3],'sqlite_file_bytes':self.physical_bytes()}

    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
