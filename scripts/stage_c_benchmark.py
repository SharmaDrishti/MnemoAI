"""Small fixed development comparison; existing ingestion vectors only."""
import hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.cognitive import CognitiveConfig,CognitiveMemory
from mnemoai.reversible import ReversibleConfig,ReversibleMemory
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_correction import clipped_spans
from mnemoai.embeddings import SentenceTransformerEmbedder,MODEL_REVISION
from stage_a_embedding_cache import EmbeddingCache
from stage_a_correction_experiment import coverage_metrics
from chunking_study import chunks
from run_pilot import parse_date,MODEL


def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes()
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']:raise ValueError('Dataset checksum mismatch')
 ids=split['development'][65:68];records={r['question_id']:r for r in json.loads(raw) if r['question_id'] in set(ids)};del raw
 model=SentenceTransformerEmbedder(local_files_only=True)
 cache=EmbeddingCache(ROOT/'data/cache/stage_a_correction_embeddings.sqlite',model)
 def encode_retained(text):
  parts=chunks(text,model.model.tokenizer,model.model.max_seq_length)
  return model.model.encode(parts,batch_size=32,convert_to_numpy=True,show_progress_bar=False).tolist()
 def make(name):
  if name=='stage_b':return ReversibleMemory(ReversibleConfig(250000,1600000,mode='reversible',reinforcement=False,fallback_limit=3))
  policy='fifo' if name=='stage_c_uncompacted' else name
  config=CognitiveConfig(250000,1600000,mode='reversible',admission=policy,
                        compact_dormant=name!='stage_c_uncompacted',reinforcement=name=='adaptive',fallback_limit=3)
  return CognitiveMemory(config,encode_retained)
 names=('stage_b','stage_c_uncompacted','fifo','lru','lfu','probation','adaptive')
 results=[];checkpoint=ROOT/'data/results/stage_c_per_question.jsonl';checkpoint.write_text('')
 for qid in ids:
  record=records[qid];cutoff=parse_date(record['question_date'])
  groups=sorted(enumerate(zip(record['haystack_dates'],record['haystack_session_ids'],record['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]))
  inputs=[];goldturns=[]
  for occurrence,(_,(date,sid,turns)) in enumerate(groups):
   for i,turn in enumerate(turns):
    if turn.get('has_answer') is True:goldturns.append((sid,occurrence,i,turn['content']))
   if parse_date(date)<=cutoff:
    unit=make_units(qid,sid,occurrence,date,turns,'session')[0]
    cached=cache.db.execute('SELECT value FROM vectors WHERE key=?',(cache._key(unit.payload),)).fetchone()
    if cached is None:raise RuntimeError('Session embedding not already cached; no re-encoding performed')
    vectors=np.frombuffer(cached[0],dtype='<f4').reshape(-1,cache.width).tolist()
    inputs.append((unit,turns,vectors,parse_date(date)))
  start=time.perf_counter();qvec=model.embed(record['question'].strip());query_seconds=time.perf_counter()-start
  for name in names:
   store=make(name);start=time.perf_counter()
   for seq,(unit,turns,vectors,when) in enumerate(inputs):store.add(seq,unit,vectors,turns,now=when)
   store.refresh(cutoff);ingestion=time.perf_counter()-start
   kept=store._rows(regenerate=False) if isinstance(store,CognitiveMemory) else store._rows()
   before=store.sizes();start=time.perf_counter();output=store.search(record['question'].strip(),qvec);search=time.perf_counter()-start
   # Evidence and answer are evaluation-only, after memory selection and search.
   gold=set(record['answer_session_ids']);eligible=bool(gold) and not qid.endswith('_abs')
   found={f['row']['source_id'] for f in output['results']};kept_ids={r['source_id'] for r in kept}
   spans=[s for r in kept for s in r['spans']];retrieved_spans=[s for f in output['results'] for s in clipped_spans(f)]
   events=Counter(e['type'] for e in store.events());answer=str(record['answer']).casefold()
   row={'question_id':qid,'policy':name,'eligible':eligible,'session_retention':len(gold&kept_ids)/len(gold) if eligible else None,
        'session_retrieval':len(gold&found)/len(gold) if eligible else None,
        'retained_turn_coverage':coverage_metrics(spans,goldturns) if eligible and goldturns else None,
        'retrieved_turn_coverage':coverage_metrics(retrieved_spans,goldturns) if eligible and goldturns else None,
        'literal_answer_retrieved':any(answer in f['text'].casefold() for f in output['results']) if eligible and answer else None,
        'fallback':output['fallback'],'dormant_candidates':output['dormant_candidates'],'recovered_count':len(output['recovered_ids']),
        'recovered_evidence':len({f['row']['source_id'] for f in output['results'] if f['row']['memory_id'] in output['recovered_ids']}&gold) if eligible else None,
        'regeneration_count':output.get('regeneration_count',0),'regeneration_seconds':output.get('regeneration_seconds',0),
        'regeneration_candidate_bytes':output.get('regeneration_candidate_bytes',0),'output_bytes':output['output_bytes'],
        'ingestion_seconds':ingestion,'query_embedding_seconds':query_seconds,'search_seconds':search,'query_and_search_seconds':query_seconds+search,
        'before_search':before,'after_search':store.sizes(),'events':dict(events),'retained_session_ids':[r['source_id'] for r in kept],
        'returned_windows':[{'memory_id':f['row']['memory_id'],'source_id':f['row']['source_id'],'spans':clipped_spans(f)} for f in output['results']]}
   if row['after_search']['active_index_bytes']>250000 or row['after_search']['total_sqlite_bytes']>1600000 or row['output_bytes']>8000:raise AssertionError('Budget violation')
   results.append(row)
   with checkpoint.open('a') as file:file.write(json.dumps(row,sort_keys=True)+'\n')
   store.close();print(qid,name,'done',flush=True)
 cache.close()
 path=ROOT/'data/results/stage_c_benchmark.json'
 path.write_text(json.dumps({'config':{'ids':ids,'development_indices':'65:68','model':MODEL,'revision':MODEL_REVISION,
   'active_index_bytes':250000,'total_sqlite_bytes':1600000,'fallback_limit':3,'output_bytes':8000,
   'ingestion_vectors':'existing cache only','retrieval_regeneration':'retained SQLite text only','confirmed_recalls':0},
   'dataset_sha256':sha,'results':results},indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
