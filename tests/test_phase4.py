import tempfile,os,unittest
from datetime import datetime,timedelta,timezone
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.clock import SimulationClock
from mnemoai.temporal import TemporalFactStore,parse_structured_fact

class Embedder:
 def embed(self,t): return {'a':[1,0],'b':[.99,.1],'c':[0,1]}[t]

class Phase4Tests(unittest.TestCase):
 def test_ingestion_reinforcement_and_events(self):
  clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc))
  with tempfile.TemporaryDirectory() as d:
   with AdaptiveMemoryStore(os.path.join(d,'a'),Embedder(),AdaptiveConfig(3,ingestion_boost=.5),clock,embedding_space='x') as s:
    a=s.add('a');clock.advance(timedelta(days=10));before=s.list_memories()[0].retention;s.add('b');after=s.list_memories()[0].retention
    self.assertGreater(after,before);self.assertEqual(s.importance(a.id),.5)
    s.reinforce(a.id);types=[e['type'] for e in s.events()];self.assertIn('ingestion_reinforcement',types);self.assertIn('recall_reinforcement',types)
 def test_unrelated_ingestion_does_not_reinforce(self):
  clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc))
  with tempfile.TemporaryDirectory() as d:
   with AdaptiveMemoryStore(os.path.join(d,'a'),Embedder(),AdaptiveConfig(3,ingestion_boost=.5),clock,embedding_space='x') as s:
    s.add('a');clock.advance(timedelta(days=10));before=s.list_memories()[0].retention;s.add('c')
    self.assertAlmostEqual(s.list_memories()[0].retention,before)
    self.assertFalse(any(e['type']=='ingestion_reinforcement' for e in s.events()))
 def test_structured_extraction(self):
  self.assertEqual(parse_structured_fact(' Alex | address | Miami '),('Alex','address','Miami'))
  with self.assertRaises(ValueError):parse_structured_fact('Alex moved to Miami')
 def test_temporal_facts_and_provenance(self):
  t=datetime(2025,1,1,tzinfo=timezone.utc)
  with TemporalFactStore(':memory:') as s:
   for field in ['address','preference','employment','goal']:
    first=s.add('Alex',field,'old',valid_from=t,recorded_at=t,provenance='original',confirmed_update=True)
    maybe=s.add('Alex',field,'new',valid_from=t+timedelta(days=1),recorded_at=t+timedelta(days=1),provenance='claim')
    self.assertEqual(maybe.status,'potentially_contradictory');self.assertEqual(s.lookup('Alex',field)[0].value,'old')
    s.add('Alex',field,'new',valid_from=t+timedelta(days=2),recorded_at=t+timedelta(days=2),provenance='confirmed',confirmed_update=True)
    self.assertEqual(s.lookup('Alex',field)[0].value,'new');self.assertEqual(s.lookup('Alex',field,as_of=t)[0].provenance,'original')
   self.assertTrue(any(e['type']=='historical_update' for e in s.events()))
 def test_uncertain_and_knowledge_time(self):
  t=datetime(2025,1,1,tzinfo=timezone.utc)
  with TemporalFactStore(':memory:') as s:
   uncertain=s.add('A','goal','learn Python',valid_from=t,recorded_at=t,provenance='unconfirmed')
   self.assertEqual(uncertain.status,'uncertain');self.assertEqual(s.lookup('A','goal'),[])
   self.assertEqual(len(s.lookup('A','goal',include_uncertain=True)),1)
   s.add('A','job','engineer',valid_from=t,recorded_at=t+timedelta(days=3),provenance='later report',confirmed_update=True)
   self.assertEqual(s.lookup('A','job',as_of=t+timedelta(days=1)),[])
 def test_temporal_rejects_invalid_order(self):
  t=datetime(2025,1,2,tzinfo=timezone.utc)
  with TemporalFactStore(':memory:') as s:
   s.add('A','job','engineer',valid_from=t,recorded_at=t,provenance='user',confirmed_update=True)
   with self.assertRaises(ValueError):s.add('A','job','teacher',valid_from=t-timedelta(days=1),recorded_at=t,provenance='user',confirmed_update=True)
