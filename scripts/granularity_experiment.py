"""Fixed-budget development study; evidence only scored after ingestion."""
import hashlib,json,os,sqlite3,sys,tempfile,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.granularity import units
from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.adaptive_v2 import V2Config,DualStrengthMemoryStore
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import SalienceOnly
from mnemoai.clock import SimulationClock
from mnemoai.sleep import SleepSource,propose
from phase4_benchmark import Cache,SPACE
from research_turn_retrieval import bm25
from run_pilot import parse_date

TEXT_LIMIT=400000; VECTOR_LIMIT=1500000; CONTEXT_LIMIT=8000

def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']:raise ValueError('Dataset hash mismatch')
 ids=split['development'][50:60];lookup={x['question_id']:x for x in json.loads(raw) if x['question_id'] in ids};del raw
 cases=[];labels={}
 for qid in ids:
  r=lookup[qid];cutoff=parse_date(r['question_date']);hist=sorted(zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']),key=lambda x:parse_date(x[0]));collection={m:[] for m in ('session','turn','extractive')};gold=set()
  for date,sid,turns in hist:
   for i,t in enumerate(turns):
    if t.get('has_answer',False):gold.add((sid,i))
   if parse_date(date)<=cutoff:
    for mode in collection:collection[mode].extend(units(sid,date,turns,mode))
  cases.append({'id':qid,'type':r['question_type'],'query':r['question'],'units':collection});labels[qid]={'gold':gold,'answer':str(r['answer']),'abs':qid.endswith('_abs')}
 del lookup
 cache=Cache(SentenceTransformerEmbedder(local_files_only=True));start=time.perf_counter()
 texts=[u.text.strip() for c in cases for mode in c['units'].values() for u in mode];new,chunks=cache.prepare(texts);cache.prepare([c['query'].strip() for c in cases],session=False);prepare=time.perf_counter()-start
 out={'dataset_sha256':sha,'config':{'development_indices':'50:60','model_space':json.loads(SPACE),'text_byte_cap':TEXT_LIMIT,'embedding_json_byte_cap':VECTOR_LIMIT,'output_context_byte_cap':CONTEXT_LIMIT,'sleep_similarity_threshold':.95,'top_k':5,'retention':'query-blind','unit_limit_guardrail':10000},'cache':{'new_texts':new,'new_chunks':chunks,'preparation_seconds':prepare},'results':[],'unit_provenance':{},'sleep_dry_run':None}
 conditions=[('v1_session','session'),('v2_session','session'),('length_session','session'),('fifo_turn','turn'),('fifo_extractive','extractive')]
 for case in cases:
  truth=labels[case['id']]
  for name,mode in conditions:
   us=case['units'][mode];clock=SimulationClock(parse_date(us[0].timestamp));start=time.perf_counter();byid={u.unit_id:u for u in us}
   with tempfile.TemporaryDirectory() as tmp:
    path=tmp+'/memory.sqlite'
    if mode=='session':
     if name=='v1_session':store=AdaptiveMemoryStore(path,cache,AdaptiveConfig(10000,ingestion_boost=.1),clock,embedding_space=SPACE)
     elif name=='v2_session':store=DualStrengthMemoryStore(path,cache,V2Config(10000),clock,embedding_space=SPACE)
     else:store=PersistentMemoryStore(path,cache,SalienceOnly(10000),clock,embedding_space=SPACE)
     with store:
      for u in us:
       clock.advance(parse_date(u.timestamp)-clock.now());store.add(u.text,source_id=u.unit_id,salience=min(len(u.text.split())/2000,1))
       while True:
        used=store.db.execute('SELECT COALESCE(SUM(length(CAST(text AS BLOB))),0) FROM memories').fetchone()[0];vector=store.db.execute('SELECT COALESCE(SUM(length(embedding)),0) FROM memory_chunks').fetchone()[0]
        if used<=TEXT_LIMIT and vector<=VECTOR_LIMIT:break
        victim=store.policy.victim(store.list_memories(),clock.now())
        with store.db:
         store.db.execute('DELETE FROM memory_chunks WHERE memory_id=?',(victim,));store.db.execute('DELETE FROM memories WHERE id=?',(victim,))
        store.list_memories()
      mem=store.list_memories();active=[byid[m.source_id] for m in mem];dbbytes=os.path.getsize(path)
    else:
     db=sqlite3.connect(path);db.execute('CREATE TABLE units (id TEXT PRIMARY KEY, seq INTEGER, text TEXT, vectors TEXT, text_bytes INTEGER, vector_bytes INTEGER)');total_t=total_v=0
     for seq,u in enumerate(us):
      text=u.text.strip();vectors=json.dumps(cache.embed_chunks(text));tb=len(text.encode());vb=len(vectors.encode())
      # Count only individual vector JSON to match memory_chunks storage.
      vb=sum(len(json.dumps(v).encode()) for v in json.loads(vectors))
      with db:
       db.execute('INSERT INTO units VALUES (?,?,?,?,?,?)',(u.unit_id,seq,text,vectors,tb,vb));total_t+=tb;total_v+=vb
       while total_t>TEXT_LIMIT or total_v>VECTOR_LIMIT:
        v=db.execute('SELECT id,text_bytes,vector_bytes FROM units ORDER BY seq LIMIT 1').fetchone();db.execute('DELETE FROM units WHERE id=?',(v[0],));total_t-=v[1];total_v-=v[2]
     active=[byid[r[0]] for r in db.execute('SELECT id FROM units ORDER BY seq')];dbbytes=os.path.getsize(path);db.close()
    ingestion=time.perf_counter()-start
    out['unit_provenance'][case['id']+'|'+name]=[{'unit_id':u.unit_id,'spans':[vars(span) for span in u.spans]} for u in active]
    texts=[u.text.strip() for u in active];vectors=[cache.embed_chunks(t) for t in texts];raw_bytes=sum(len(t.encode()) for t in texts);vector_bytes=sum(len(json.dumps(v).encode()) for vs in vectors for v in vs)
    eligible=bool(truth['gold']) and not truth['abs'];gold=truth['gold'];covered={(sp.session_id,sp.turn_index) for u in active for sp in u.spans};answer=truth['answer'].casefold();rettext=' '.join(texts).casefold()
    question=case['query'].strip();t=time.perf_counter();q=np.asarray(cache.embed(question));dense=[]
    for vs in vectors:
     matrix=np.asarray(vs);dense.append(float(np.max((matrix@q)/np.maximum(np.linalg.norm(matrix,axis=1)*np.linalg.norm(q),1e-12))))
    dense_rank=np.argsort(-np.asarray(dense),kind='stable');dense_time=time.perf_counter()-t
    t=time.perf_counter();sparse=bm25(question,texts);sparse_rank=np.argsort(-sparse,kind='stable');sparse_time=time.perf_counter()-t
    t=time.perf_counter();fused=np.zeros(len(active))
    for rank,i in enumerate(dense_rank,1):fused[i]+=1/(60+rank)
    for rank,i in enumerate(sparse_rank,1):fused[i]+=1/(60+rank)
    hybrid=np.argsort(-fused,kind='stable');hybrid_time=time.perf_counter()-t
    rankings=[('dense',dense_rank,dense_time),('bm25',sparse_rank,sparse_time),('hybrid',hybrid,dense_time+sparse_time+hybrid_time)]
    for method,rank,timing in rankings:
     chosen=[];used=skipped=0
     for i in rank:
      size=len(texts[i].encode())
      if used+size<=CONTEXT_LIMIT:chosen.append(active[i]);used+=size
      else:skipped+=1
      if len(chosen)==5:break
     retrieved={(s.session_id,s.turn_index) for u in chosen for s in u.spans};joined=' '.join(u.text for u in chosen).casefold()
     out['results'].append({'question_id':case['id'],'question_type':case['type'],'condition':name,'granularity':mode,'retrieval':method,'eligible':eligible,'evidence_turn_retention_overlap':len(gold&covered)/len(gold) if eligible else None,'evidence_turn_retrieval_overlap':len(gold&retrieved)/len(gold) if eligible else None,'literal_answer_retained':answer in rettext if eligible and answer else None,'literal_answer_retrieved':answer in joined if eligible and answer else None,'active_units':len(active),'created_units':len(us),'active_text_bytes':raw_bytes,'embedding_json_bytes':vector_bytes,'sqlite_file_bytes':dbbytes,'output_bytes':used,'retrieved_unit_ids':[u.unit_id for u in chosen],'skipped_too_large':skipped,'ingestion_seconds':ingestion,'ranking_seconds':timing})
    if case is cases[0] and mode=='turn':
     inputs=[]
     for u,vs in zip(active,vectors):
      a=np.asarray(vs);mean=a.mean(axis=0);inputs.append(SleepSource(u.unit_id,u.text,tuple(mean.tolist()),{'spans':[vars(s) for s in u.spans]}))
     proposals=propose(inputs,.95);before=sum(p['source_text_bytes'] for p in proposals);after=sum(p['proposal_text_bytes'] for p in proposals);exact=sum(len(p['exactly_preserved_source_ids']) for p in proposals)
     out['sleep_dry_run']={'question_id':case['id'],'sources':len(inputs),'proposals':len(proposals),'exactly_preserved_sources':exact,'original_text_bytes':before,'proposed_text_bytes':after,'estimated_text_bytes_saved':before-after,'source_answer_present':answer in ' '.join(x.text for x in inputs).casefold() if eligible else None,'proposal_answer_present':answer in ' '.join(p['text'] for p in proposals).casefold() if eligible else None,'note':'Non-mutating; exact-source identity only, not complete factual fidelity. Archive excluded from proposal retrieval.'}
   print(case['id'],name,flush=True)
 cache.db.close();path=ROOT/'data/results/granularity_experiment.json';path.write_text(json.dumps(out,indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
