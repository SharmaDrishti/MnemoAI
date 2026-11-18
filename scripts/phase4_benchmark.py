"""Pilot/development chunked baseline comparison; no held-out evaluation."""
import argparse, hashlib, json, os, sqlite3, sys, tempfile, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.embeddings import SentenceTransformerEmbedder, MODEL_REVISION
from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import Unlimited,FIFO,UniformDecay,RandomEviction,SalienceOnly,SemanticRedundancy
from mnemoai.evaluation import retrieval_metrics
from mnemoai.adaptive import AdaptiveConfig, AdaptiveMemoryStore
from run_pilot import content,parse_date,MODEL
from chunking_study import chunks

CONFIG={'model':MODEL,'revision':MODEL_REVISION,'preprocessing':'role-colon-space-content-newline-v1',
        'chunking':'nonoverlap-token-254-decode-verified-v1','aggregation':'max-cosine','limit':256}
SPACE=json.dumps(CONFIG,sort_keys=True)

def hashkey(text): return hashlib.sha256((SPACE+'\0'+text).encode()).hexdigest()
class Cache:
 def __init__(self,model):
  self.model=model; path=ROOT/'data/cache/chunked-v1.sqlite';path.parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path)
  self.db.execute('CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vectors TEXT NOT NULL)')
 def prepare(self,texts,session=True):
  todo={hashkey(t):t for t in texts if not self.db.execute('SELECT 1 FROM vectors WHERE key=?',(hashkey(t),)).fetchone()}
  items=list(todo.items()); flat=[]; offsets=[]
  for _,text in items:
   part=chunks(text,self.model.model.tokenizer,CONFIG['limit']) if session else [text]
   offsets.append(len(part)); flat.extend(part)
  vectors=[]
  for i in range(0,len(flat),32):
   vectors.extend(self.model.model.encode(flat[i:i+32],batch_size=32,convert_to_numpy=True,show_progress_bar=False).tolist())
   if i%320==0: print(f'Encoded {min(i+32,len(flat))}/{len(flat)} chunks',flush=True)
  position=0
  with self.db:
   for (key,_),count in zip(items,offsets):
    self.db.execute('INSERT OR REPLACE INTO vectors VALUES (?,?)',(key,json.dumps(vectors[position:position+count])));position+=count
  return len(items),len(flat)
 def embed_chunks(self,text):
  row=self.db.execute('SELECT vectors FROM vectors WHERE key=?',(hashkey(text),)).fetchone()
  if row is None: raise ValueError('Missing cached session')
  return json.loads(row[0])
 def embed(self,text):
  result=self.embed_chunks(text)
  if len(result)!=1: raise ValueError('Query must have one embedding')
  return result[0]

def main():
 p=argparse.ArgumentParser();p.add_argument('--development-count',type=int,default=50);p.add_argument('--capacity',type=int,default=20);p.add_argument('--output',default='data/results/phase4_c20.json');args=p.parse_args()
 data_path=ROOT/'data/raw/longmemeval_s_cleaned.json'; raw=data_path.read_bytes(); split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']: raise ValueError('Dataset checksum mismatch')
 ids=split['pilot']+split['development'][:args.development_count]; part={i:('pilot' if i in split['pilot'] else 'development') for i in ids}
 data={r['question_id']:r for r in json.loads(raw) if r['question_id'] in set(ids)};del raw
 inputs=[];gold={}
 for qid in ids:
  r=data[qid]; cutoff=parse_date(r['question_date']);rows=sorted(((parse_date(d),sid,content(s)) for d,sid,s in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']) if parse_date(d)<=cutoff),key=lambda x:x[0]);
  if not rows: raise ValueError('No sessions before cutoff')
  inputs.append({'id':qid,'split':part[qid],'question':r['question'],'sessions':rows});gold[qid]=set(r['answer_session_ids'])
 del data
 model=SentenceTransformerEmbedder(local_files_only=True); cache=Cache(model)
 t=time.perf_counter(); sessions=[text.strip() for x in inputs for _,_,text in x['sessions']]; qs=[x['question'].strip() for x in inputs]
 ns,nc=cache.prepare(sessions); cache.prepare(qs,session=False); cache_seconds=time.perf_counter()-t
 policies=[('unlimited',lambda:Unlimited(),None),('fifo',lambda:FIFO(args.capacity),None),('uniform_decay',lambda:UniformDecay(args.capacity,.01),None),('salience_length',lambda:SalienceOnly(args.capacity),None),('semantic_redundancy',lambda:SemanticRedundancy(args.capacity),None)]
 policies += [('adaptive', lambda: AdaptiveConfig(args.capacity), None),
              ('adaptive_ingestion', lambda: AdaptiveConfig(args.capacity, ingestion_boost=.1), None),
              ('ablation_uniform_decay', lambda: AdaptiveConfig(args.capacity, min_rate_per_day=.01, max_rate_per_day=.01, ingestion_boost=.1), None),
              ('ablation_no_importance', lambda: AdaptiveConfig(args.capacity, salience_weight=0, recall_weight=0, ingestion_boost=.1), None)]
 policies += [(f'random_seed_{seed}',lambda seed=seed:RandomEviction(args.capacity,seed),seed) for seed in [17,42,2027]]
 checkpoint=ROOT/(args.output+'.jsonl')
 checkpoint.parent.mkdir(parents=True,exist_ok=True)
 checkpoint.write_text('')
 result={'dataset_sha256':sha,'representation':CONFIG,'config':{'seed_split':split['seed'],'capacity_sessions':args.capacity,'random_seeds':[17,42,2027],'development_count':args.development_count,'cutoff':'session timestamp <= question timestamp','salience':'min(session words/2000,1)','unit':'one session with variable chunk embeddings','adaptive_config': __import__('dataclasses').asdict(AdaptiveConfig(args.capacity)),'reinforcement':'ingestion only for configured variants; no explicit recall events; no gold or questions used'},'cache':{'new_sessions':ns,'new_chunks':nc,'prepare_seconds':cache_seconds,'cache_bytes':os.path.getsize(ROOT/'data/cache/chunked-v1.sqlite')},'results':[]}
 for name,factory,seed in policies:
  for x in inputs:
   with tempfile.TemporaryDirectory() as tmp:
    clock=SimulationClock(x['sessions'][0][0]);path=os.path.join(tmp,'store.sqlite');start=time.perf_counter()
    policy = factory()
    memory_store = (AdaptiveMemoryStore(path,cache,policy,clock,embedding_space=SPACE)
                    if isinstance(policy, AdaptiveConfig) else PersistentMemoryStore(path,cache,policy,clock,embedding_space=SPACE))
    with memory_store as store:
     for date,sid,text in x['sessions']:
      clock.advance(date-clock.now());store.add(text,source_id=sid,salience=min(len(text.split())/2000,1))
     ing=time.perf_counter()-start; retained=store.list_memories();ret_ids={m.source_id for m in retained};
     count,bytes_vectors=store.db.execute('SELECT COUNT(*), COALESCE(SUM(length(embedding)),0) FROM memory_chunks').fetchone()
     start=time.perf_counter(); found=store.search(x['question'],limit=5); latency=time.perf_counter()-start
     ranked=[m.memory.source_id for m in found]; evidence=gold[x['id']];eligible=bool(evidence) and not x['id'].endswith('_abs')
     result['results'].append({'policy':name,'seed':seed,'policy_config':__import__('dataclasses').asdict(policy) if isinstance(policy, AdaptiveConfig) else None,'split':x['split'],'question_id':x['id'],'eligible':eligible,'metrics':retrieval_metrics(ranked,evidence) if eligible else None,
      'evidence_retention_recall':len(evidence & ret_ids)/len(evidence) if eligible else None,'total_evidence':len(evidence) if eligible else 0,
      'retained_sessions':len(retained),'input_sessions':len(x['sessions']),'retained_chunks':count,'embedding_json_bytes':bytes_vectors,
      'sqlite_bytes':os.path.getsize(path),'ingestion_seconds':ing,'retrieval_seconds':latency})
   with checkpoint.open('a') as stream:
    stream.write(json.dumps(result['results'][-1],sort_keys=True)+'\n')
   print(name,x['split'],x['id'],flush=True)
 out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');cache.db.close();print('Saved',out)
if __name__=='__main__':main()
