"""Frozen 13-history paired compact-vector validation; checkpoints complete pairs."""
import hashlib,json,os,signal,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.cognitive import CognitiveConfig,CognitiveMemory
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_correction import clipped_spans
from mnemoai.embeddings import SentenceTransformerEmbedder,MODEL_REVISION
from stage_a_embedding_cache import EmbeddingCache
from stage_a_correction_experiment import coverage_metrics
from chunking_study import chunks
from run_pilot import parse_date,MODEL

LIMIT_SECONDS=600

def main():
 started=time.monotonic();raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes()
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']:raise ValueError('Dataset checksum mismatch')
 ids=split['development'][65:78];records={r['question_id']:r for r in json.loads(raw) if r['question_id'] in set(ids)};del raw
 model=SentenceTransformerEmbedder(local_files_only=True);cache=EmbeddingCache(ROOT/'data/cache/stage_a_correction_embeddings.sqlite',model)
 def encode_retained(text):
  parts=chunks(text,model.model.tokenizer,model.model.max_seq_length)
  return model.model.encode(parts,batch_size=32,convert_to_numpy=True,show_progress_bar=False).tolist()
 checkpoint=ROOT/'data/results/release_validation_pairs.jsonl'
 if checkpoint.exists():raise FileExistsError('Preserve or move previous release_validation_pairs.jsonl first')
 for qid in ids:
  if time.monotonic()-started>=LIMIT_SECONDS:print('Time limit reached before next pair',flush=True);break
  rec=records[qid];cutoff=parse_date(rec['question_date']);inputs=[];goldturns=[]
  groups=sorted(enumerate(zip(rec['haystack_dates'],rec['haystack_session_ids'],rec['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]))
  for occurrence,(_,(date,sid,turns)) in enumerate(groups):
   for i,turn in enumerate(turns):
    if turn.get('has_answer') is True:goldturns.append((sid,occurrence,i,turn['content']))
   if parse_date(date)<=cutoff:
    unit=make_units(qid,sid,occurrence,date,turns,'session')[0]
    cached=cache.db.execute('SELECT value FROM vectors WHERE key=?',(cache._key(unit.payload),)).fetchone()
    if cached is None:raise RuntimeError('Missing cached ingestion vector for '+qid+'; stopped without recomputing')
    inputs.append((unit,turns,np.frombuffer(cached[0],dtype='<f4').reshape(-1,cache.width).tolist(),parse_date(date)))
  t=time.perf_counter();qvec=model.embed(rec['question'].strip());query_time=time.perf_counter()-t;pair=[]
  for compact in (False,True):
   cfg=CognitiveConfig(250000,1600000,mode='reversible',admission='fifo',compact_dormant=compact,reinforcement=False,fallback_limit=3)
   store=CognitiveMemory(cfg,encode_retained);t=time.perf_counter()
   for seq,(unit,turns,vectors,when) in enumerate(inputs):store.add(seq,unit,vectors,turns,now=when)
   store.refresh(cutoff);ingestion=time.perf_counter()-t
   kept=store._rows(regenerate=False);before=store.sizes();statuses={r['memory_id']:r['status'] for r in store.db.execute('SELECT memory_id,status FROM nodes WHERE is_session=1')}
   t=time.perf_counter();out=store.search(rec['question'].strip(),qvec);search=time.perf_counter()-t
   gold=set(rec['answer_session_ids']);eligible=bool(gold) and not qid.endswith('_abs');answer=str(rec['answer']).casefold()
   kept_ids={r['source_id'] for r in kept};found={f['row']['source_id'] for f in out['results']}
   spans=[s for r in kept for s in r['spans']];retrieved=[s for f in out['results'] for s in clipped_spans(f)]
   dormant_gold={r['source_id'] for r in kept if statuses[r['memory_id']]=='dormant'}&gold
   recovered={f['row']['source_id'] for f in out['results'] if f['row']['memory_id'] in out['recovered_ids']} & dormant_gold
   row={'question_id':qid,'compact':compact,'eligible':eligible,'session_retention':len(gold&kept_ids)/len(gold) if eligible else None,
        'session_retrieval':len(gold&found)/len(gold) if eligible else None,
        'retained_turn_coverage':coverage_metrics(spans,goldturns) if eligible and goldturns else None,
        'retrieved_turn_coverage':coverage_metrics(retrieved,goldturns) if eligible and goldturns else None,
        'literal_answer_retrieved':any(answer in f['text'].casefold() for f in out['results']) if eligible and answer else None,
        'dormant_evidence':len(dormant_gold) if eligible else None,'dormant_evidence_recovered':len(recovered) if eligible else None,
        'fallback':out['fallback'],'dormant_candidates':out['dormant_candidates'],'regeneration_count':out['regeneration_count'],
        'regeneration_seconds':out['regeneration_seconds'],'regeneration_candidate_bytes':out['regeneration_candidate_bytes'],
        'ingestion_seconds':ingestion,'query_embedding_seconds':query_time,'search_seconds':search,
        'query_and_search_seconds':query_time+search,'before_search':before,'after_search':store.sizes(),
        'events':dict(Counter(e['type'] for e in store.events())),'retained_session_ids':[r['source_id'] for r in kept],
        'returned_windows':[{'memory_id':f['row']['memory_id'],'source_id':f['row']['source_id'],'spans':clipped_spans(f)} for f in out['results']]}
   assert row['after_search']['active_index_bytes']<=250000 and row['after_search']['total_sqlite_bytes']<=1600000 and out['output_bytes']<=8000
   pair.append(row);store.close()
  # A single line contains both conditions. fsync ensures completed pairs survive interruption.
  with checkpoint.open('a') as f:
   f.write(json.dumps({'question_id':qid,'pair':pair},sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
  print(qid,'paired',len(pair),flush=True)
 cache.close();print('Finished; elapsed seconds',round(time.monotonic()-started,2),flush=True)
if __name__=='__main__':
 def timed_out(_signum,_frame):raise TimeoutError('Wall-time limit reached; completed pairs remain on disk')
 if hasattr(signal,'SIGALRM'):
  signal.signal(signal.SIGALRM,timed_out);signal.alarm(LIMIT_SECONDS)
 try:main()
 finally:
  if hasattr(signal,'SIGALRM'):signal.alarm(0)
