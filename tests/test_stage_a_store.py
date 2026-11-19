import os,tempfile,unittest
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_store import StageAStore

class StageAStoreTest(unittest.TestCase):
 def test_sqlite_physical_budget_and_no_hidden_archive(self):
  with StageAStore('fifo',32768) as store:
   for i in range(8):
    unit=make_units(str(i),'s',0,'t',[{'role':'user','content':'a'*4000+str(i)}],'turn')[0]
    store.add(i,unit,[[1.0,0.0]])
    self.assertLessEqual(store.physical_bytes(),32768)
   rows=store.rows();self.assertLess(len(rows),8)
   with tempfile.NamedTemporaryFile() as file:
    file.write(store.db.serialize());file.flush();self.assertEqual(os.path.getsize(file.name),store.sizes()['sqlite_file_bytes'])
   self.assertTrue(all('target' in r and 'metadata' in r for r in rows))
 def test_length_policy_evicts_shortest(self):
  with StageAStore('length',32768) as store:
   for i,n in enumerate((9000,100,9000,9000)):
    unit=make_units(str(i),'s',0,'t',[{'role':'user','content':'a'*n}],'turn')[0];store.add(i,unit,[[1,0]])
   self.assertFalse(any(len(r['target'])<200 for r in store.rows()))
