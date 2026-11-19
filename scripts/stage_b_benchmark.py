"""Three fixed development histories; reads existing session vectors only."""
import hashlib,json,sqlite3,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.reversible import ReversibleConfig,ReversibleMemory
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_correction import clipped_spans
from mnemoai.embeddings import SentenceTransformerEmbedder,MODEL_REVISION
from stage_a_embedding_cache import EmbeddingCache
from stage_a_correction_experiment import coverage_metrics
from run_pilot import parse_date,MODEL


def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes()
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']:raise ValueError('Dataset checksum mismatch')
 ids=split['development'][65:68]
 records={r['question_id']:r for r in json.loads(raw) if r['question_id'] in set(ids)};del raw
 model=SentenceTransformerEmbedder(local_files_only=True)
 cache=EmbeddingCache(ROOT/'data/cache/stage_a_correction_embeddings.sqlite',model)
 configs=[('permanent',ReversibleConfig(250000,1000000,mode='permanent',reinforcement=False)),
          ('cache',ReversibleConfig(250000,1000000,mode='cache',reinforcement=False)),
          ('reversible',ReversibleConfig(250000,1000000,mode='reversible',reinforcement=False)),
          ('reversible_reinforced',ReversibleConfig(250000,1000000,mode='reversible',reinforcement=True)),
          ('full',ReversibleConfig(None,None,mode='full',reinforcement=False))]
 results=[];checkpoint=ROOT/'data/results/stage_b_per_question.jsonl';checkpoint.write_text('')
 for qid in ids:
  rec=records[qid];cutoff=parse_date(rec['question_date'])
  groups=sorted(enumerate(zip(rec['haystack_dates'],rec['haystack_session_ids'],rec['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]))
  inputs=[];goldturns=[]
  for occurrence,(_,(date,sid,turns)) in enumerate(groups):
   for i,turn in enumerate(turns):
    if turn.get('has_answer') is True:goldturns.append((sid,occurrence,i,turn['content']))
   if parse_date(date)<=cutoff:
    unit=make_units(qid,sid,occurrence,date,turns,'session')[0]
    cached=cache.db.execute('SELECT value FROM vectors WHERE key=?',(cache._key(unit.payload),)).fetchone()
    if cached is None:raise RuntimeError('Missing cached session embedding; no re-encoding performed')
    vector=np.frombuffer(cached[0],dtype='<f4').reshape(-1,cache.width).tolist()
    inputs.append((unit,turns,vector,parse_date(date)))
  t=time.perf_counter();qvector=model.embed(rec['question'].strip());query_time=time.perf_counter()-t
  for name,config in configs:
   store=ReversibleMemory(config);start=time.perf_counter()
   for seq,(unit,turns,vector,when) in enumerate(inputs):store.add(seq,unit,vector,turns,now=when)
   store.refresh(cutoff);ingestion=time.perf_counter()-start
   kept=store._rows();size_before=store.sizes()
   start=time.perf_counter();out=store.search(rec['question'].strip(),qvector);search_time=time.perf_counter()-start
   # Evaluation labels and answers are not passed to storage or search.
   gold=set(rec['answer_session_ids']);eligible=bool(gold) and not qid.endswith('_abs')
   found={r['row']['source_id'] for r in out['results']}
   kept_ids={r['source_id'] for r in kept};spans=[s for r in kept for s in r['spans']]
   retrieved_spans=[s for r in out['results'] for s in clipped_spans(r)]
   turn_ok=bool(goldturns) and eligible
   events=Counter(e['type'] for e in store.events());answer=str(rec['answer']).casefold()
   row={'question_id':qid,'policy':name,'eligible':eligible,'turn_eligible':turn_ok,'session_retention':len(gold&kept_ids)/len(gold) if eligible else None,
        'session_retrieval':len(gold&found)/len(gold) if eligible else None,
        'retained_turn_coverage':coverage_metrics(spans,goldturns) if turn_ok else None,
        'retrieved_turn_coverage':coverage_metrics(retrieved_spans,goldturns) if turn_ok else None,
        'literal_answer_retrieved':any(answer in f['text'].casefold() for f in out['results']) if eligible and answer else None,
        'fallback':out['fallback'],'fallback_reasons':out['fallback_reasons'],'dormant_candidates':out['dormant_candidates'],'recovered_count':len(out['recovered_ids']),
        'recovered_evidence_sessions':len({f['row']['source_id'] for f in out['results'] if f['row']['memory_id'] in out['recovered_ids']}&gold) if eligible else None,
        'output_bytes':out['output_bytes'],'ingestion_seconds':ingestion,'query_embedding_seconds':query_time,'end_to_end_search_seconds':search_time,
        'query_and_search_seconds':query_time+search_time,
        'active_search_seconds':out['active_search_seconds'],'fallback_lookup_seconds':out['fallback_lookup_seconds'],
        'final_ranking_seconds':out['final_ranking_seconds'],'event_budget_seconds':out['event_budget_seconds'],
        'before_search':size_before,'after_search':store.sizes(),'event_counts':dict(events),
        'retained_session_ids':[r['source_id'] for r in kept],
        'returned_windows':[{'memory_id':r['row']['memory_id'],'source_id':r['row']['source_id'],'spans':clipped_spans(r)} for r in out['results']]}
   if config.active_bytes is not None and store.active_index_bytes()>config.active_bytes:raise AssertionError('active cap')
   if config.total_bytes is not None and store.sizes()['total_sqlite_bytes']>config.total_bytes:raise AssertionError('total cap')
   results.append(row)
   with checkpoint.open('a') as f:f.write(json.dumps(row,sort_keys=True)+'\n')
   store.close();print(qid,name,'done',flush=True)
 cache.close()
 output={'dataset_sha256':sha,'config':{'ids':ids,'development_indices':'65:68','active_index_bytes':250000,'total_sqlite_bytes':1000000,
         'fallback_limit':10,'fallback_threshold':.35,'output_bytes':8000,'embedding_model':MODEL,'model_revision':MODEL_REVISION,
         'cache':'existing hash/vector only; no new session embeddings','no_prior_confirmed_recalls':True},'results':results}
 path=ROOT/'data/results/stage_b_benchmark.json';path.write_text(json.dumps(output,indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
