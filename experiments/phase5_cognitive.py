"""Controlled fictional event sequences for v1 and v2; not benchmark data."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import json,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.adaptive_v2 import V2Config,DualStrengthMemoryStore
from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO,SalienceOnly

class E:
 def embed(self,text):return {'important':[1,0],'related':[.99,.1],'irrelevant':[0,1],'other':[-1,0]}[text]

def case(name,condition):
 clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc));v2=condition.startswith('v2');v1=condition=='v1'
 cfg=(V2Config(2,experience_boost=0 if condition=='v2_no_association' else .2,use_consolidation=condition!='v2_no_consolidation') if v2 else AdaptiveConfig(2,ingestion_boost=.2) if v1 else FIFO(2) if condition=='fifo' else SalienceOnly(2))
 cls=DualStrengthMemoryStore if v2 else AdaptiveMemoryStore if v1 else PersistentMemoryStore
 with tempfile.TemporaryDirectory() as d:
  with cls(d+'/db',E(),cfg,clock,embedding_space='fictional') as store:
   a=store.add('important',salience=.9);before=None
   def day(n):clock.advance(timedelta(days=n))
   if name=='repeated_recall':
    for _ in range(3):
     day(10)
     if v1 or v2:store.reinforce(a.id)
    before=store.list_memories()[0].retention;store.add('irrelevant',salience=.1);day(10);store.add('other',salience=.1)
   elif name=='older_important':store.add('irrelevant',salience=.1);day(100);store.add('other',salience=.1)
   elif name=='irrelevant_repetition':
    for _ in range(3):day(10);store.add('irrelevant',salience=.1)
   elif name=='associative_reinforcement':day(30);store.add('related',salience=.1);day(5);store.add('other',salience=.1)
   else:day(30);store.add('related',salience=.1);day(30);store.add('related',salience=.1)
   mem=store.list_memories()
   return {'retained':[m.text for m in mem], 'target_retained':any(m.id==a.id for m in mem),'target_strength_before_competition':before}

def main():
 names=['repeated_recall','older_important','irrelevant_repetition','associative_reinforcement','interference'];conditions=['v1','v2','v2_no_consolidation','v2_no_association','fifo','salience']
 out={'note':'Fictional vectors and assigned salience; controlled behavior, not benchmark results.', 'scenarios':{name:{p:case(name,p) for p in conditions} for name in names}}
 Path('reports/phase5_cognitive.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
