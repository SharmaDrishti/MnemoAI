import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timedelta, timezone
from mnemoai.reversible import ReversibleConfig, ReversibleMemory
from mnemoai.stage_a_units import make_units

class ReversibleTests(unittest.TestCase):
 def setUp(self):
  self.t=datetime(2024,1,1,tzinfo=timezone.utc)
 def add(self,store,index,text,vector,day=0):
  turns=[{'role':'user','content':text}]
  unit=make_units(str(index),str(index),index,'2024',turns,'session')[0]
  store.add(index,unit,[vector],turns,now=self.t+timedelta(days=day))
  return unit.memory_id
 def test_demotion_recovery_and_confirmed_reactivation(self):
  s=ReversibleMemory(ReversibleConfig(80,300000,fallback_threshold=.9))
  first=self.add(s,1,'My favorite animal is a narwhal.',[1,0])
  self.add(s,2,'The office has a coffee machine.',[0,1],1)
  self.assertEqual(s.sizes()['dormant_sessions'],1)
  out=s.search('narwhal',[1,0])
  self.assertIn(first,out['recovered_ids'])
  before=s.db.execute('SELECT recalls FROM nodes WHERE node_id=?',(first,)).fetchone()[0]
  self.assertEqual(before,0)
  s.confirm_use(first)
  row=s.db.execute('SELECT * FROM nodes WHERE node_id=?',(first,)).fetchone()
  self.assertEqual(row['status'],'active');self.assertEqual(row['recalls'],1)
  self.assertIn('reactivation',[e['type'] for e in s.events()])
  self.assertLessEqual(s.active_index_bytes(),80)
  self.assertLessEqual(s.sizes()['total_sqlite_bytes'],300000)
  s.close()
 def test_span_nodes_share_text_and_association_requires_confirmation(self):
  s=ReversibleMemory(ReversibleConfig(1000,300000))
  first=self.add(s,1,'Favorite color blue.',[1,0])
  second=self.add(s,2,'The ocean is blue.',[1,0])
  before=s.db.execute('SELECT count(*) FROM blobs').fetchone()[0]
  s.add_span_node('span',first,0,5);self.assertEqual(before,s.db.execute('SELECT count(*) FROM blobs').fetchone()[0])
  s.associate(first,second,.8)
  strength=s.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?',(second,)).fetchone()[0]
  s.search('Favorite color',[1,0]);s.confirm_use(first)
  self.assertGreater(s.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?',(second,)).fetchone()[0],strength)
  self.assertIn('associative_reinforcement',[e['type'] for e in s.events()])
  with self.assertRaises(ValueError):s.confirm_use('not-returned')
  s.close()
 def test_total_budget_deletes_only_under_pressure_and_cleans_fts(self):
  s=ReversibleMemory(ReversibleConfig(500,160000))
  for i in range(12):self.add(s,i,'unique'+str(i)+' '+('filler '*2200),[1,0],i)
  self.assertLessEqual(s.sizes()['total_sqlite_bytes'],160000)
  self.assertIn('permanent_deletion',[e['type'] for e in s.events()])
  s.close()
 def test_snapshot_preserves_dormant_recovery(self):
  config=ReversibleConfig(80,300000,fallback_threshold=.9)
  s=ReversibleMemory(config)
  first=self.add(s,1,'Favorite fruit is mango.',[1,0])
  self.add(s,2,'Office printer is quiet.',[0,1],1)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'memory.sqlite';s.save(path);s.close()
   with self.assertRaises(ValueError):
    ReversibleMemory.restore(path,ReversibleConfig(160,300000,fallback_threshold=.9))
   restored=ReversibleMemory.restore(path,config)
   self.assertIn(first,restored.search('mango',[1,0])['recovered_ids'])
   restored.close()
 def test_reactivation_without_strength_reinforcement(self):
  s=ReversibleMemory(ReversibleConfig(80,300000,reinforcement=False,fallback_threshold=.9))
  first=self.add(s,1,'Favorite fruit is mango.',[1,0])
  self.add(s,2,'Office printer is quiet.',[0,1],1)
  before=s.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?',(first,)).fetchone()[0]
  s.search('mango',[1,0]);s.confirm_use(first)
  row=s.db.execute('SELECT * FROM nodes WHERE node_id=?',(first,)).fetchone()
  self.assertEqual(row['status'],'active');self.assertEqual(row['storage_strength'],before)
  self.assertEqual(row['recalls'],0)
  s.close()
 def test_deleted_text_cannot_be_recovered_from_keyword_index(self):
  s=ReversibleMemory(ReversibleConfig(1000,300000))
  first=self.add(s,1,'Rare keyword narwhal.',[1,0])
  s.delete(first)
  indexed=s.db.execute("SELECT rowid FROM keyword_index WHERE keyword_index MATCH 'narwhal'").fetchall()
  self.assertEqual(indexed,[])
  self.assertNotIn('narwhal',' '.join(r['payload'] for r in s._rows()))
  s.close()
