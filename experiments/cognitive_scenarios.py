"""Deterministic fictional stress tests, not LongMemEval or scientific estimates."""
import json,sys,tempfile
from datetime import datetime,timedelta,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO,SalienceOnly,Unlimited
from mnemoai.clock import SimulationClock

class Vectors:
 def embed(self,text):
  return {'important':[1,0], 'related':[.99,.1], 'irrelevant':[0,1], 'other':[-1,0], 'query':[1,0]}[text]

def run_case(name,policy):
 clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc)); temp=tempfile.TemporaryDirectory()
 cls=AdaptiveMemoryStore if policy.startswith('adaptive') else PersistentMemoryStore
 config=AdaptiveConfig(2,ingestion_boost=(0 if policy=='adaptive_no_ingestion' else .3),association_threshold=.7) if policy.startswith('adaptive') else {'fifo':FIFO(2),'salience':SalienceOnly(2),'unlimited':Unlimited()}[policy]
 with cls(temp.name+'/memory.sqlite',Vectors(),config,clock,embedding_space='controlled-vector-v1') as store:
  a=store.add('important',salience=1)
  before_competition=None
  def advance(days):clock.advance(timedelta(days=days))
  if name=='repeated_recall':
   for _ in range(3):
    advance(10)
    if policy.startswith('adaptive') and policy!='adaptive_no_recall':store.reinforce(a.id)
    else:store.search('query',limit=1)
   before_competition=next(m.retention for m in store.list_memories() if m.id==a.id)
   store.add('irrelevant',salience=.1);advance(10);store.add('other',salience=.1)
  elif name=='selective_forgetting':
   store.add('irrelevant',salience=.1);advance(30);store.add('other',salience=.1)
  elif name=='associative_activation':
   advance(30);store.add('related',salience=.1);advance(5);store.add('other',salience=.1)
  elif name=='long_term_importance':
   store.add('irrelevant',salience=0);advance(100);store.add('other',salience=.1)
  elif name=='repeated_irrelevant':
   for _ in range(3):advance(10);store.add('irrelevant',salience=.1)
  elif name=='related_interference':
   advance(30);store.add('related',salience=.1);advance(30);store.add('related',salience=.1)
  result={'target_strength_before_competition':before_competition, 'retained':[m.text for m in store.list_memories()], 'important_retained':any(m.text=='important' for m in store.list_memories()),
          'strengths':{str(m.id):round(m.retention,5) for m in store.list_memories()}}
 temp.cleanup();return result

def main():
 names=['repeated_recall','selective_forgetting','associative_activation','long_term_importance','repeated_irrelevant','related_interference']
 out={'description':'Controlled fictional vectors and salience; illustrative behavior only, not benchmark evidence.',
      'configuration':{'capacity':2,'adaptive_ingestion_boost':.3,'threshold':.7},
      'scenarios':{name:{p:run_case(name,p) for p in ('adaptive','adaptive_no_recall','adaptive_no_ingestion','fifo','salience','unlimited')} for name in names}}
 path=Path('reports/cognitive_scenarios.json');path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
