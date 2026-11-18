import os,tempfile,unittest
from datetime import datetime,timezone
from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO

class Embedder:
    def embed_chunks(self,text):
        return {'one':[[1,0],[0,1]],'two':[[-1,0]]}[text]
    def embed(self,text): return [0,1]

class ChunkedStoreTest(unittest.TestCase):
    def test_chunk_ranking_source_persistence_and_cascade(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=os.path.join(tmp,'test.db');clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc))
            with PersistentMemoryStore(path,Embedder(),FIFO(1),clock,embedding_space='test') as store:
                store.add('one',source_id='session-1')
                r=store.search('query',limit=1)[0]
                self.assertEqual(r.memory.source_id,'session-1')
                self.assertAlmostEqual(r.similarity,1)
            with PersistentMemoryStore(path,Embedder(),FIFO(1),clock,embedding_space='test') as store:
                self.assertEqual(store.list_memories()[0].source_id,'session-1')
                store.add('two',source_id='session-2')
                self.assertEqual(store.db.execute('SELECT count(*) FROM memory_chunks').fetchone()[0],1)
                self.assertEqual(store.list_memories()[0].source_id,'session-2')
