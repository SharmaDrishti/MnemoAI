import unittest
import tempfile
from pathlib import Path
from datetime import datetime,timedelta,timezone
from mnemoai.cognitive import CognitiveConfig,CognitiveMemory
from mnemoai.stage_a_units import make_units

T=datetime(2024,1,1,tzinfo=timezone.utc)
def encoder(text):
 return [[1.0,0.0] if 'mango' in text else [0.0,1.0]]
def add(store,seq,text,vector=None,importance=.5):
 turns=[{'role':'user','content':text}];unit=make_units(str(seq),str(seq),seq,T.isoformat(),turns,'session')[0]
 store.add(seq,unit,vector or encoder(text),turns,now=T+timedelta(days=seq),importance=importance)
 return unit.memory_id

class CognitiveTests(unittest.TestCase):
 def config(self,**kwargs):return CognitiveConfig(80,500000,mode='reversible',fallback_threshold=.9,**kwargs)
 def test_compaction_recovery_and_promotion(self):
  calls=[]
  def recording(text):calls.append(text);return encoder(text)
  s=CognitiveMemory(self.config(admission='fifo'),recording)
  old=add(s,0,'My favorite fruit is mango.')
  add(s,1,'Office printer is quiet.')
  self.assertEqual(s.db.execute('SELECT length(e.value) FROM units u JOIN embeddings e ON e.digest=u.embedding_key WHERE u.memory_id=?',(old,)).fetchone()[0],0)
  out=s.search('mango',[1,0]);self.assertIn(old,out['recovered_ids']);self.assertEqual(out['regeneration_count'],1)
  s.confirm_use(old)
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(old,)).fetchone()[0],'active')
  self.assertGreater(s.db.execute('SELECT length(e.value) FROM units u JOIN embeddings e ON e.digest=u.embedding_key WHERE u.memory_id=?',(old,)).fetchone()[0],0)
  self.assertTrue(calls);s.close()
 def test_deleted_source_is_not_regenerated(self):
  calls=[];s=CognitiveMemory(self.config(admission='fifo'),lambda text:(calls.append(text) or encoder(text)))
  old=add(s,0,'My favorite fruit is mango.');add(s,1,'Office printer is quiet.')
  s.delete(old);s.search('mango',[1,0]);self.assertEqual(calls,[]);s.close()
 def test_bounded_probation_protects_incumbent(self):
  s=CognitiveMemory(self.config(admission='probation',probation_limit=2),encoder)
  old=add(s,0,'My favorite fruit is mango.')
  for i in range(1,5):add(s,i,'Office printer number '+str(i))
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(old,)).fetchone()[0],'active')
  self.assertEqual(s.db.execute('SELECT count(*) FROM probation').fetchone()[0],2)
  self.assertLessEqual(s.sizes()['total_sqlite_bytes'],500000);s.close()
 def test_temporal_facts_are_in_same_database(self):
  s=CognitiveMemory(self.config(),encoder);add(s,0,'I live in Miami.')
  s.add_fact('person','city','Miami',valid_from=T,recorded_at=T,provenance='source',confirmed_update=True)
  later=T+timedelta(days=1)
  s.add_fact('person','city','Boston',valid_from=later,recorded_at=later,provenance='source2',confirmed_update=True)
  self.assertEqual([x.value for x in s.lookup_fact('person','city')],['Boston'])
  self.assertEqual([x.value for x in s.lookup_fact('person','city',as_of=T)],['Miami'])
  self.assertLessEqual(s.sizes()['total_sqlite_bytes'],500000);s.close()
 def test_novelty_alone_does_not_displace_incumbent(self):
  s=CognitiveMemory(self.config(admission='adaptive'),encoder)
  first=add(s,0,'My favorite fruit is mango.',importance=.5)
  second=add(s,1,'Unimportant printer notice.',importance=.1)
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(first,)).fetchone()[0],'active')
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(second,)).fetchone()[0],'dormant')
  s.close()
 def test_automatically_scored_novelty_alone_cannot_pass_admission(self):
  s=CognitiveMemory(self.config(admission='adaptive'),encoder)
  first=add(s,0,'My favorite fruit is mango.',importance=.5)
  turns=[{'role':'user','content':'Unimportant printer notice.'}]
  unit=make_units('next','next',1,T.isoformat(),turns,'session')[0]
  s.add(1,unit,[[0,1]],turns,now=T+timedelta(days=1))
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(first,)).fetchone()[0],'active')
  self.assertEqual(s.db.execute('SELECT status FROM nodes WHERE node_id=?',(unit.memory_id,)).fetchone()[0],'dormant')
  s.close()
 def test_snapshot_restores_compact_recovery(self):
  cfg=self.config(admission='fifo');s=CognitiveMemory(cfg,encoder)
  first=add(s,0,'My favorite fruit is mango.');add(s,1,'Office printer is quiet.')
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'memory.sqlite';s.save(path);s.close()
   restored=CognitiveMemory.restore(path,cfg,encoder)
   self.assertIn(first,restored.search('mango',[1,0])['recovered_ids'])
   restored.close()
