import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from final_validation import make_stream,SEEDS,PROFILES

class FinalValidationTests(unittest.TestCase):
 def test_streams_are_reproducible_and_cover_required_cues(self):
  for seed in SEEDS:
   for profile in PROFILES:
    stream=make_stream(seed,profile)
    self.assertEqual(stream,make_stream(seed,profile))
    queries=[e for e in stream['events'] if e['kind']=='query']
    adds=[e for e in stream['events'] if e['kind']=='add']
    self.assertEqual(len(adds),12)
    self.assertEqual(len(queries),9)
    self.assertTrue(any(e['item']==0 for e in queries))
    self.assertGreaterEqual(max(e['day'] for e in queries),60)
    if profile=='adversarial':
     self.assertGreaterEqual(sum(e['item']==8 for e in queries),3)
     self.assertTrue(any(e['cue'].startswith('synonym') for e in queries))
 def test_stream_does_not_depend_on_policy(self):
  stream=make_stream(41,'random')
  self.assertTrue(all('policy' not in e for e in stream['events']))
if __name__=='__main__':unittest.main()

class StableProfileTests(unittest.TestCase):
 def test_defaults_and_explicit_ablations(self):
  from mnemoai.configuration import stable_config
  config=stable_config(active_bytes=1000,total_bytes=300000)
  self.assertEqual(config.admission,'fifo')
  self.assertTrue(config.compact_dormant)
  self.assertFalse(config.reinforcement)
  variant=stable_config(active_bytes=1000,total_bytes=300000,reinforcement=True,admission='lru')
  self.assertTrue(variant.reinforcement)
  self.assertEqual(variant.admission,'lru')
 def test_recovery_and_reversible_are_switchable(self):
  from datetime import datetime,timezone
  from mnemoai.configuration import stable_config,ConfigurableMemory
  from mnemoai.stage_a_units import make_units
  config=stable_config(active_bytes=80,total_bytes=300000,fallback_threshold=.9)
  mem=ConfigurableMemory.create(config,lambda text:[[1,0]],reversible=False,recovery=False,separate_strength=False)
  now=datetime(2024,1,1,tzinfo=timezone.utc)
  ids=[]
  for index,vector in enumerate(([1,0],[0,1])):
   turns=[{'role':'user','content':f'source {index}'}]
   unit=make_units(str(index),str(index),index,now.isoformat(),turns,'session')[0]
   mem.add(index,unit,[vector],turns,now=now);ids.append(unit.memory_id)
  self.assertIsNone(mem.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(ids[0],)).fetchone())
  self.assertFalse(mem.search('source',[1,0])['fallback'])
  row=mem.db.execute('SELECT storage_strength,accessibility FROM nodes').fetchone()
  self.assertEqual(row['storage_strength'],row['accessibility'])
  mem.close()
