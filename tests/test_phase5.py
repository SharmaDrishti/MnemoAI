import unittest,tempfile,os
from datetime import datetime,timedelta,timezone
from mnemoai.adaptive_v2 import V2Config,DualStrengthMemoryStore
from mnemoai.clock import SimulationClock
from mnemoai.importance import semantic_importance,importance_features

class Embedder:
 def embed(self,text):return {'a':[1,0],'b':[.99,.1],'c':[0,1]}[text]

class Phase5Tests(unittest.TestCase):
 def test_importance_is_bounded_and_not_length_only(self):
  self.assertTrue(importance_features('I prefer tea')['preference'])
  self.assertGreater(semantic_importance('I prefer tea'),semantic_importance('ordinary text'))
  self.assertEqual(semantic_importance('ordinary text'),semantic_importance('ordinary text '*100))
 def test_initial_score_eviction_and_persistence(self):
  clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc));config=V2Config(1,experience_boost=0)
  with tempfile.TemporaryDirectory() as d:
   path=os.path.join(d,'db')
   with DualStrengthMemoryStore(path,Embedder(),config,clock,embedding_space='x') as s:
    a=s.add('a',salience=1);b=s.add('b',salience=0)
    self.assertEqual(b.status,'evicted');self.assertEqual(s.list_memories()[0].id,a.id)
    self.assertAlmostEqual(s.components(a.id)['long'],1)
   with DualStrengthMemoryStore(path,Embedder(),config,clock,embedding_space='x') as s:self.assertEqual(s.list_memories()[0].id,a.id)
 def test_ablations_disable_experience_and_consolidation(self):
  clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc));config=V2Config(3,use_associations=False,use_consolidation=False)
  with tempfile.TemporaryDirectory() as d:
   with DualStrengthMemoryStore(os.path.join(d,'db'),Embedder(),config,clock,embedding_space='x') as s:
    a=s.add('a',salience=.2);clock.advance(timedelta(days=10));before=s.components(a.id);s.add('b',salience=.2)
    self.assertAlmostEqual(s.components(a.id)['long'],before['long'])
    s.reinforce(a.id);after=s.components(a.id)
    self.assertAlmostEqual(after['long'],before['long']);self.assertGreater(after['short'],before['short'])
 def test_decay_recall_and_association(self):
  clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc));config=V2Config(3,experience_boost=.2)
  with tempfile.TemporaryDirectory() as d:
   with DualStrengthMemoryStore(os.path.join(d,'db'),Embedder(),config,clock,embedding_space='x') as s:
    a=s.add('a',salience=.2);clock.advance(timedelta(days=10));before=s.components(a.id);s.add('b',salience=.2)
    after=s.components(a.id);self.assertGreater(after['long'],before['long']);self.assertLess(after['short'],1)
    clock.advance(timedelta(days=5));before=s.components(a.id);s.reinforce(a.id);after=s.components(a.id)
    self.assertGreater(after['short'],before['short']);self.assertGreater(after['long'],before['long'])
    self.assertTrue(all(0<=after[k]<=1 for k in ('short','long','retention')))
