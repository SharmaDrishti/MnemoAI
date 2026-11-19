import unittest
import numpy as np
from mnemoai.stage_a_correction import retrieve
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_compact import CompactStore

class CompactStoreTests(unittest.TestCase):
 def setUp(self):
  self.turns=[{'role':'user','content':'I moved to Málaga in 2024. Not Boston.'},{'role':'assistant','content':'You moved in 2024.'}]
 def test_exact_reconstruction_context_and_dedup(self):
  units=make_units('q','s',0,'2024',self.turns,'passage')
  with CompactStore() as store:
   for i,u in enumerate(units):store.add(i,u,[[1.0,0.0]],self.turns)
   rows=store.rows();self.assertEqual([r['payload'] for r in rows],[u.payload for u in units])
   for row in rows:
    for span in row['spans']:
     source=self.turns[span['turn_index']]['content'][span['start']:span['end']]
     self.assertEqual(row['payload'][span['payload_start']:span['payload_end']],source)
   self.assertLess(store.db.execute('SELECT count(*) FROM blobs').fetchone()[0],store.db.execute('SELECT count(*) FROM spans').fetchone()[0])
   pages=store.sizes();self.assertGreater(pages['sqlite_file_bytes'],0)
   if pages['table_page_bytes'] is not None:
    self.assertEqual(pages['sqlite_file_bytes'],sum(pages['table_page_bytes'].values())+pages['index_page_bytes']+pages['free_page_bytes'])
 def test_eviction_removes_unreferenced_text(self):
  with CompactStore('fifo',65536) as store:
   for i in range(8):
    turns=[{'role':'user','content':str(i)*12000}];u=make_units(str(i),'s',i,'t',turns,'turn')[0];store.add(i,u,[[1,0]],turns)
    self.assertLessEqual(store.physical_bytes(),65536)
   returned=' '.join(r['payload'] for r in store.rows())
   self.assertNotIn('0'*100,returned)
   self.assertEqual(store.db.execute('SELECT count(*) FROM blobs WHERE text LIKE ?',('0'*100+'%',)).fetchone()[0],0)
 def test_float32_embedding_is_compact_and_retrievable(self):
  vector=np.array([[0.12345679,-0.33333334]],dtype=np.float32)
  with CompactStore() as store:
   unit=make_units('q','s',0,'t',self.turns,'turn')[0]
   store.add(0,unit,vector.tolist(),self.turns)
   encoded=store.rows()[0]['embedding']
   self.assertEqual(encoded[4:],vector.astype('<f4').tobytes())
   self.assertEqual(store.sizes()['embedding_bytes'],12)
   self.assertTrue(retrieve(store.rows(),'moved',vector[0])[0])
