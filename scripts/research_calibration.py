"""Fit supervised weights offline, then evaluate on separate development IDs."""
import argparse,hashlib,json,random,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.learned_importance import FEATURES,LearnedImportance,feature_vector
from mnemoai.adaptive import AdaptiveMemoryStore,AdaptiveConfig
from mnemoai.adaptive_v2 import DualStrengthMemoryStore,V2Config
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO,SalienceOnly
from mnemoai.clock import SimulationClock
from mnemoai.evaluation import retrieval_metrics
from mnemoai.embeddings import SentenceTransformerEmbedder
from phase4_benchmark import Cache,SPACE
from run_pilot import content,parse_date


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--embedding-bytes',type=int,default=None)
 parser.add_argument('--output',default='data/results/research_calibration.json')
 args=parser.parse_args()
 if args.embedding_bytes is not None and args.embedding_bytes<1: raise ValueError('Budget must be positive')
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 if hashlib.sha256(raw).hexdigest()!=split['source_sha256']:raise ValueError('Data hash mismatch')
 fit=split['development'][:25];selection=split['development'][25:35];evaluate=split['development'][35:50]
 ids=set(fit+selection+evaluate);data={r['question_id']:r for r in json.loads(raw) if r['question_id'] in ids};del raw
 def historic(r):
  cutoff=parse_date(r['question_date'])
  return sorted(((parse_date(d),sid,content(s).strip()) for d,sid,s in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']) if parse_date(d)<=cutoff),key=lambda x:x[0])
 # Gold appears only in this offline training objective; it is never a feature.
 def cases(ids):
  out=[]
  for qid in ids:
   r=data[qid];gold=set(r['answer_session_ids'])
   if not gold or qid.endswith('_abs'):continue
   rows=historic(r);out.append(([(feature_vector(text),sid) for _,sid,text in rows],gold))
  return out
 training=cases(fit);select=cases(selection)
 def evaluate_weights(weights,examples):
  results=[]
  for rows,gold in examples:
   ranked=sorted(enumerate(rows),key=lambda x:(sum(a*b for a,b in zip(weights,x[1][0])),x[0]),reverse=True)[:20]
   results.append(len({row[1][1] for row in ranked}&gold)/len(gold))
  return sum(results)/len(results)
 rng=random.Random(2027);best=None
 for i in range(2000):
  w=[rng.random() for _ in FEATURES];total=sum(w);w=tuple(x/total for x in w)
  score=evaluate_weights(w,training)
  if best is None or score>best[0]:best=(score,w)
 model=LearnedImportance(best[1]); val=evaluate_weights(model.weights,select)
 model_data={'features':FEATURES,'weights':model.weights,'seed':2027,'candidates':2000,'fit_question_ids':fit,'selection_question_ids':selection,'comparison_question_ids':evaluate,'fit_eligible':len(training),'selection_eligible':len(select),'fit_evidence_retention':best[0],'selection_evidence_retention':val,'dataset_sha256':split['source_sha256'],'supervision':'Offline gold session evidence only; input features use history text and are query/label-free. Fit objective top-20 retained evidence; not answer accuracy.'}
 path=ROOT/'data/results/research_learned_weights.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(model_data,indent=2)+'\n')
 cache=Cache(SentenceTransformerEmbedder(local_files_only=True));results=[]
 for qid in evaluate:
  r=data[qid]; rows=historic(r)
  # Ingestion inputs are separated from evaluation labels and question.
  q=r['question'];gold=set(r['answer_session_ids']);answer=str(r['answer']);eligible=bool(gold) and not qid.endswith('_abs')
  for condition in ('fifo','uniform','length','learned','v1','v2'):
   clock=SimulationClock(rows[0][0]);start=time.perf_counter()
   with tempfile.TemporaryDirectory() as tmp:
    p=tmp+'/mem.sqlite'
    if condition=='v1':store=AdaptiveMemoryStore(p,cache,AdaptiveConfig(20,ingestion_boost=.1),clock,embedding_space=SPACE)
    elif condition=='v2':store=DualStrengthMemoryStore(p,cache,V2Config(20),clock,embedding_space=SPACE)
    else:store=PersistentMemoryStore(p,cache,FIFO(20) if condition=='fifo' else SalienceOnly(20),clock,embedding_space=SPACE)
    with store:
     for date,sid,text in rows:
      clock.advance(date-clock.now())
      score=model.score(text) if condition=='learned' else .5 if condition=='uniform' else min(len(text.split())/2000,1)
      store.add(text,source_id=sid,salience=score)
      if args.embedding_bytes is not None:
       while store.db.execute('SELECT COALESCE(SUM(length(embedding)),0) FROM memory_chunks').fetchone()[0] > args.embedding_bytes:
        memories=store.list_memories();victim=store.policy.victim(memories,clock.now())
        with store.db:
         store.db.execute('DELETE FROM memory_chunks WHERE memory_id=?',(victim,))
         store.db.execute('DELETE FROM memories WHERE id=?',(victim,))
        store.list_memories()
     ingestion=time.perf_counter()-start;mem=store.list_memories();retained={m.source_id for m in mem};t=time.perf_counter();found=store.search(q,limit=5);latency=time.perf_counter()-t
     ranking=[x.memory.source_id for x in found];joined=' '.join(x.memory.text for x in found).casefold()
     results.append({'question_id':qid,'condition':condition,'eligible':eligible,'metrics':retrieval_metrics(ranking,gold) if eligible else None,'evidence_retained':len(retained&gold)/len(gold) if eligible else None,'literal_answer_covered':answer.casefold() in joined if eligible and answer else None,'embedding_bytes':store.db.execute('SELECT COALESCE(SUM(length(embedding)),0) FROM memory_chunks').fetchone()[0],'ingestion_seconds':ingestion,'retrieval_seconds':latency})
  print(qid,flush=True)
 out={'weights':model_data,'embedding_byte_budget':args.embedding_bytes,'per_question':results,'notes':'Development comparison, dependent histories; literal answer substring is a noisy coverage proxy, not QA accuracy. V2 and v1 use length salience, each with original dynamics.'}
 (ROOT/args.output).write_text(json.dumps(out,indent=2)+'\n')
 cache.db.close()
if __name__=='__main__':main()
