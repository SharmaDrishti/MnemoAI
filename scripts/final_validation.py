"""Predeclared fictional access-stream comparison; no benchmark data is read."""
import hashlib,json,random,re,sys,time
from collections import Counter
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mnemoai.cognitive import CognitiveConfig,CognitiveMemory
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_correction import clipped_spans,coverage

T=datetime(2024,1,1,tzinfo=timezone.utc)
SEEDS=(41,73,109);PROFILES=('spaced','interests','random','adversarial');BUDGETS=(220000,300000)
POLICIES=('fifo','lru','lfu','probation','cognitive','no_direct','no_association','no_decay','adaptive_admission','full')

def vec(number):
 values=[0.0]*12;values[number]=1.0;return values

def encode(text):
 match=re.search(r'item(\d+)',text)
 if not match:raise ValueError('Retained source lacks its synthetic topic marker')
 return [vec(int(match.group(1)))]

def source(number):
 if number==0:head='My important medical appointment is item0.'
 elif number in (1,2):head=f'I enjoy my favorite topic item{number}.'
 elif number>=8:head=f'Advertisement item{number} coupon offer.'
 else:head=f'I plan to remember item{number} for a project.'
 return head+' '+('background detail '*55)

def make_stream(seed,profile):
 rng=random.Random(seed*101+PROFILES.index(profile))
 order=list(range(12));rng.shuffle(order)
 # Ensure the adversarial repetition is an advertisement, not an arbitrary item.
 if profile=='adversarial' and order.index(8)>=7:
  index=order.index(8);order[6],order[index]=order[index],order[6]
 # The order, future requests, time gaps and associations are all fixed in advance.
 first=order[:7];later=order[7:]
 if profile=='spaced':pre=[first[0],first[0],first[1]];post=[first[0],first[1],first[0],first[2],first[1],first[0]]
 elif profile=='interests':pre=[first[0],first[1],first[0]];post=[later[-1],later[-2],later[-1],first[0],later[-3],first[1]]
 elif profile=='random':pre=[rng.choice(first) for _ in range(3)];post=[rng.choice(order) for _ in range(6)]
 else:pre=[8,8,8];post=[later[-1],later[-1],first[0],first[1],first[0],first[2]]
 # Every profile asks about the rare appointment at least once after the gap.
 post[-1]=0
 events=[];day=0
 for number in first:
  events.append({'day':day,'kind':'add','item':number,'text':source(number)});day+=1
 events.append({'day':day,'kind':'link','left':first[0],'right':first[1]})
 for number in pre:
  events.append({'day':day,'kind':'query','item':number,'cue':'item'+str(number)});day+=2
 for number in later:
  events.append({'day':day,'kind':'add','item':number,'text':source(number)});day+=1
 for index,number in enumerate(post):
  day+=30 if index in (0,3) else 3
  cue=('synonym'+str(number)) if profile=='adversarial' and index>=2 else 'item'+str(number)
  events.append({'day':day,'kind':'query','item':number,'cue':cue})
 return {'seed':seed,'profile':profile,'events':events}

class ConventionalMemory(CognitiveMemory):
 """Conventional active policy plus FIFO deletion in the shared archive."""
 def _enforce_total(self):
  cap=self.config.total_bytes
  if cap is None or self.store.physical_bytes()<=cap:return
  self.db.commit();self.db.execute('VACUUM')
  while self.store.physical_bytes()>cap:
   row=self.db.execute('''SELECT n.node_id FROM nodes n JOIN units u ON u.memory_id=n.memory_id
      WHERE n.is_session=1 ORDER BY (n.status='active'),u.seq LIMIT 1''').fetchone()
   if row is None:
    self.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('delete-all')")
    self.db.commit();self.db.execute('VACUUM')
    if self.store.physical_bytes()<=cap:return
    raise RuntimeError('Total budget cannot fit mandatory metadata and events')
   self._delete(row['node_id'],'total_storage_pressure');self.db.execute('VACUUM')

def make_store(policy,budget):
 conventional=policy in ('fifo','lru','lfu','probation')
 admission=policy if conventional else ('adaptive' if policy=='adaptive_admission' else 'fifo')
 kwargs={'mode':'reversible','admission':admission,'compact_dormant':True,'fallback_limit':3,'fallback_threshold':.35,
         'reinforcement':not conventional and policy!='full','adaptive_decay':not conventional and policy not in ('no_decay','full'),
         'associative_enabled':policy!='no_association','direct_boost':0.0 if policy=='no_direct' else .3,
         'long_boost':0.0 if policy=='no_direct' else .1}
 cfg=CognitiveConfig(None if policy=='full' else 240,None if policy=='full' else budget,**kwargs)
 return (ConventionalMemory if conventional else CognitiveMemory)(cfg,encode)

def run(stream,policy,budget):
 mem=make_store(policy,budget);ids={};questions=[];peak_total=mem.sizes()['total_sqlite_bytes'];peak_active=0;start=time.perf_counter()
 for event in stream['events']:
  now=T+timedelta(days=event['day']);kind=event['kind']
  if kind=='add':
   number=event['item'];turns=[{'role':'user','content':event['text']}];seq=len(ids)
   unit=make_units(f"{stream['seed']}-{stream['profile']}",f'item{number}',seq,now.isoformat(),turns,'session')[0]
   mem.add(seq,unit,[vec(number)],turns,now=now);ids[number]=unit.memory_id
  elif kind=='link':
   left,right=ids[event['left']],ids[event['right']]
   if all(mem.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(identity,)).fetchone() for identity in (left,right)):
    mem.associate(left,right,.8)
  else:
   mem.refresh(now);identity=ids[event['item']]
   prior=mem.db.execute('SELECT status FROM nodes WHERE node_id=?',(identity,)).fetchone()
   begin=time.perf_counter();out=mem.search(event['cue'],vec(event['item']));search_seconds=time.perf_counter()-begin
   returned=identity in {r['row']['memory_id'] for r in out['results']}
   spans=[span for result in out['results'] for span in clipped_spans(result) if span['session_id']==f"item{event['item']}"]
   cov=coverage(source(event['item']),[(s['start'],s['end']) for s in spans])
   questions.append({'day':event['day'],'item':event['item'],'cue':event['cue'],'prior_status':prior['status'] if prior else 'deleted',
    'retrieved':returned,'partial_source':cov['partial'],'complete_source':cov['normalized'],'fallback':out['fallback'],
    'recovered':identity in out['recovered_ids'],'search_seconds':search_seconds,'regeneration_seconds':out['regeneration_seconds'],
    'regeneration_count':out['regeneration_count'],'regeneration_candidate_bytes':out['regeneration_candidate_bytes']})
   if returned and mem.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(identity,)).fetchone():mem.confirm_use(identity)
  sizes=mem.sizes();peak_total=max(peak_total,sizes['total_sqlite_bytes']);peak_active=max(peak_active,sizes['active_index_bytes'])
  if policy!='full' and (sizes['total_sqlite_bytes']>budget or sizes['active_index_bytes']>240):raise AssertionError('Budget violation')
 elapsed=time.perf_counter()-start
 remaining=sum(bool(mem.db.execute('SELECT 1 FROM nodes WHERE node_id=?',(identity,)).fetchone()) for identity in ids.values())
 events=Counter(x['type'] for x in mem.events());sizes=mem.sizes()
 result={'seed':stream['seed'],'profile':stream['profile'],'policy':policy,'budget':None if policy=='full' else budget,
  'retained_fraction':remaining/len(ids),'permanent_loss':1-remaining/len(ids),'questions':questions,'sizes':sizes,
  'peak_total_bytes':peak_total,'peak_active_index_bytes':peak_active,'total_seconds':elapsed,'event_counts':dict(events)}
 mem.close();return result

def main():
 streams=[make_stream(seed,p) for seed in SEEDS for p in PROFILES]
 out=ROOT/'data/results/final_validation.jsonl';out.write_text('')
 all_results=[]
 for stream in streams:
  for budget in BUDGETS:
   for policy in POLICIES:
    result=run(stream,policy,budget);all_results.append(result)
    with out.open('a') as file:file.write(json.dumps(result,sort_keys=True)+'\n')
   print(stream['seed'],stream['profile'],budget,'complete',flush=True)
 path=ROOT/'data/results/final_validation.json'
 path.write_text(json.dumps({'config':{'seeds':SEEDS,'profiles':PROFILES,'budgets':BUDGETS,'active_index_bytes':240,
  'fallback_limit':3,'policies':POLICIES,'simulation':'fictional deterministic one-hot','full_store':'unconstrained'},
  'streams':streams,'results':all_results},indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
