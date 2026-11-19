"""Fixed fictional inputs and access requests shared across all policies."""
from datetime import datetime,timedelta,timezone
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mnemoai.cognitive import CognitiveConfig,CognitiveMemory
from mnemoai.stage_a_units import make_units
T=datetime(2024,1,1,tzinfo=timezone.utc)
# (time, operation, identifier, payload, vector). This stream does not depend on a policy.
STREAM=[(0,'add','health','My medical appointment is in June.',[1,0,0]),
 (0,'fact','city','Miami',None),
 (1,'add','interest','I enjoy astronomy and telescopes.',[0,1,0]),
 (2,'add','ad1','Sale advertisement coupon one.',[0,0,1]),
 (3,'add','ad2','Sale advertisement coupon two.',[0,0,1]),
 (4,'ask','health','medical appointment',[1,0,0]),
 (10,'fact','city','Boston',None),
 (10,'add','related','I bought a telescope for astronomy.',[0,1,0]),
 (10,'link','interest','related',None),
 (20,'add','interest2','I now prefer photography over astronomy.',[0,1,0]),
 (21,'ask','interest2','prefer photography',[0,1,0]),
 (70,'add','ad3','Sale advertisement coupon three.',[0,0,1]),
 (100,'ask','health','medical appointment',[1,0,0]),
 (101,'ask','related','bought telescope',[0,1,0])]

def embedding(text):
 t=text.lower()
 if 'medical' in t:return [[1,0,0]]
 if 'astronomy' in t or 'telescope' in t or 'photography' in t:return [[0,1,0]]
 return [[0,0,1]]

def run(policy):
 cfg=CognitiveConfig(96,350000,mode='reversible',admission=policy,reinforcement=policy=='adaptive',fallback_threshold=.9)
 mem=CognitiveMemory(cfg,embedding);ids={};results=[];regens=0;regen_time=0.0
 for day,kind,name,text,vector in STREAM:
  now=T+timedelta(days=day)
  if kind=='add':
   turns=[{'role':'user','content':text}];unit=make_units(name,name,len(ids),now.isoformat(),turns,'session')[0]
   mem.add(len(ids),unit,[vector],turns,now=now);ids[name]=unit.memory_id
  elif kind=='fact':
   mem.refresh(now)
   mem.add_fact('person',name,text,valid_from=now,recorded_at=now,provenance='fictional '+text,confirmed_update=True)
  elif kind=='link':
   if name in ids and text in ids and all(mem.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(ids[x],)).fetchone() for x in (name,text)):
    mem.associate(ids[name],ids[text],.8)
  else:
   mem.refresh(now);out=mem.search(text,vector);regens+=out['regeneration_count'];regen_time+=out['regeneration_seconds']
   retrieved=ids[name] in {f['row']['memory_id'] for f in out['results']}
   results.append({'day':day,'target':name,'retrieved':retrieved,'fallback':out['fallback'],'recovered':ids[name] in out['recovered_ids']})
   if retrieved:mem.confirm_use(ids[name])
 # Explicit, chronological temporal updates are included in the fixed stream.
 temporal={'historical':[f.value for f in mem.lookup_fact('person','city',as_of=T+timedelta(days=1))],
           'current':[f.value for f in mem.lookup_fact('person','city')]}
 info={'retrievals':results,'correct':sum(x['retrieved'] for x in results),'requests':len(results),
       'regeneration_count_search_only':regens,'regeneration_seconds_search_only':regen_time,
       'temporal':temporal,'sizes':mem.sizes(),'events':{kind:sum(e['type']==kind for e in mem.events()) for kind in ('demotion','recovery','reinforcement','associative_reinforcement','probation','permanent_deletion')}}
 mem.close();return info

def main():
 result={'kind':'controlled fictional predetermined access stream; not benchmark results','stream':STREAM,
         'policies':{p:run(p) for p in ('fifo','lru','lfu','probation','adaptive')}}
 path=ROOT/'reports/stage_c_controlled.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
