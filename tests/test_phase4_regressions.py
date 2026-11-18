import os,tempfile,unittest,json
from datetime import datetime,timezone
from mnemoai.adaptive import AdaptiveMemoryStore,AdaptiveConfig
from mnemoai.clock import SimulationClock
class E:
 def embed(self,t):return [1,0]
class RegressionTest(unittest.TestCase):
 def test_legacy_configuration_opens_with_ingestion_disabled(self):
  with tempfile.TemporaryDirectory() as d:
   path=os.path.join(d,'x');clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc));cfg=AdaptiveConfig(2)
   with AdaptiveMemoryStore(path,E(),cfg,clock,embedding_space='x') as s:
    s.add('a'); x=json.loads(s.db.execute("select value from metadata where key='adaptive_config'").fetchone()[0]);x.pop('ingestion_boost')
    with s.db:s.db.execute("update metadata set value=? where key='adaptive_config'",(json.dumps(x),))
   with AdaptiveMemoryStore(path,E(),cfg,clock,embedding_space='x') as s:self.assertEqual(len(s.list_memories()),1)
