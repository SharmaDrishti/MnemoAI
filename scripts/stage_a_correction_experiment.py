"""Frozen Stage A correction. Retrieval sees only retained SQLite rows."""
import argparse,hashlib,json,math,os,resource,re,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_store import StageAStore
from mnemoai.stage_a_compact import CompactStore
from mnemoai.stage_a_correction import coverage,clipped_spans,retrieve
from mnemoai.embeddings import SentenceTransformerEmbedder,MODEL_REVISION
from stage_a_experiment import prepare
from run_pilot import parse_date,MODEL
from stage_a_embedding_cache import EmbeddingCache

BUDGETS=(1000000,2000000)


def coverage_metrics(spans,goldturns):
    if not goldturns:return None
    result=[]
    for sid,occurrence,turn_index,text in goldturns:
        intervals=[(s['start'],s['end']) for s in spans if s['session_id']==sid and s['occurrence']==occurrence and s['turn_index']==turn_index]
        result.append(coverage(text,intervals))
    return {key:sum(float(x[key]) for x in result)/len(result) for key in ('strict','normalized','partial')}


def analyzer(db):
    executable=shutil.which('sqlite3_analyzer')
    if not executable:return {'available':False}
    with tempfile.NamedTemporaryFile() as file:
        file.write(db.serialize());file.flush()
        run=subprocess.run([executable,file.name],capture_output=True,text=True,timeout=120)
    if run.returncode:return {'available':False,'error':run.stderr[-300:]}
    text=run.stdout
    def find(section):
        match=re.search(r'\*\*\* '+section+r' \*+(.+?)(?=\n\*\*\*|\Z)',text,flags=re.DOTALL)
        if not match:return None
        value=re.search(r'Bytes of storage consumed\.+\s+(\d+)',match.group(1))
        return int(value.group(1)) if value else None
    return {'available':True,'all_indexes_physical_bytes':find('All indices'),
            'all_tables_physical_bytes':find('All tables'),'all_objects_physical_bytes':find('All tables and indices')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sample',choices=('original','extension'),default='original');args=parser.parse_args()
    source=ROOT/'data/raw/longmemeval_s_cleaned.json';raw=source.read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
    if sha!=split['source_sha256']:raise ValueError('Dataset checksum mismatch')
    ids=split['development'][60:65] if args.sample=='original' else split['development'][65:85]
    data={r['question_id']:r for r in json.loads(raw) if r['question_id'] in set(ids)};del raw
    model=SentenceTransformerEmbedder(local_files_only=True)
    cache=EmbeddingCache(ROOT/'data/cache/stage_a_correction_embeddings.sqlite',model) if args.sample=='extension' else None
    out={'dataset_sha256':sha,'config':{'sample':args.sample,'question_ids':ids,'development_indices':'60:65' if args.sample=='original' else '65:85','modes':['session','turn','pair','passage'],'policies':['fifo','length'],'budgets':[1000000,2000000],'full_store':'unconstrained',
          'window_bytes':1500,'output_bytes':8000,'top_windows':5,'ranking':'RRF k=60 of parent max-chunk cosine rank and window BM25 rank','cutoff':'session timestamp <= question timestamp','model':MODEL,'model_revision':MODEL_REVISION,'embedding_storage':'exact little-endian float32 with dimension header','preprocessing_cache':'hash/vector only, outside retained store' if cache else 'none','source_access':'ingestion/evaluation only; ranking gets retained database rows and query'},
          'preprocessing':[],'results':[],'analyzer_comparison':None}
    checkpoint=ROOT/f'data/results/stage_a_correction_binary_{args.sample}.jsonl';checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_text('')
    for number,qid in enumerate(ids):
        record=data[qid];cutoff=parse_date(record['question_date']);groups=sorted(enumerate(zip(record['haystack_dates'],record['haystack_session_ids'],record['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]));cases={m:[] for m in out['config']['modes']};source_turns={};goldturns=[]
        for occurrence,(_, (date,sid,turns)) in enumerate(groups):
            for i,turn in enumerate(turns):
                if turn.get('has_answer') is True:goldturns.append((sid,occurrence,i,turn['content']))
            if parse_date(date)<=cutoff:
                source_turns[occurrence]=turns
                for mode in cases:cases[mode].extend(make_units(qid,sid,occurrence,date,turns,mode))
        start=time.perf_counter();payloads=[u.payload for group in cases.values() for u in group]
        if cache is None:
            vectors,chunk_count=prepare(model,payloads);cache_info=None
        else:
            vectors,chunk_count,cache_info=cache.prepare(payloads)
        prep=time.perf_counter()-start
        scratch=sum(len(k.encode())+len(json.dumps(v).encode()) for k,v in vectors.items())
        start=time.perf_counter();query_vector=model.embed(record['question'].strip());query_seconds=time.perf_counter()-start
        out['preprocessing'].append({'question_id':qid,'unique_payloads':len(vectors),'chunks':chunk_count,'embedding_seconds':prep,'scratch_text_vector_json_bytes':scratch,'query_embedding_seconds':query_seconds,'preprocessing_cache':cache_info})
        # Gold labels and source text are not passed to selection or retrieval.
        goldsessions=set(record['answer_session_ids']);answer=str(record['answer']).casefold();eligible=bool(goldsessions) and not qid.endswith('_abs');turn_eligible=bool(goldturns) and not qid.endswith('_abs')
        for mode,units in cases.items():
            for policy,cap in [(p,b) for p in ('fifo','length') for b in BUDGETS]+[('fifo',None)]:
                start=time.perf_counter();store=CompactStore(policy,cap);evicted=0
                for seq,unit in enumerate(units):evicted+=len(store.add(seq,unit,vectors[unit.payload],source_turns[unit.occurrence]))
                ingestion=time.perf_counter()-start;rows=store.rows();sizes=store.sizes()
                if cap is not None and sizes['sqlite_file_bytes']>cap:raise AssertionError('SQLite budget exceeded')
                with tempfile.NamedTemporaryFile() as file:
                    file.write(store.db.serialize());file.flush()
                    if os.path.getsize(file.name)!=sizes['sqlite_file_bytes']:raise AssertionError('Physical-byte mismatch')
                start=time.perf_counter();returned,output_bytes,candidate_count=retrieve(rows,record['question'].strip(),query_vector);ranktime=time.perf_counter()-start
                if output_bytes>8000:raise AssertionError('Context budget exceeded')
                # Only evaluator reads labels/reference and original text after retrieval.
                kept={r['source_id'] for r in rows};found={f['row']['source_id'] for f in returned}
                spans=[s for r in rows for s in r['spans']];output_spans=[s for f in returned for s in clipped_spans(f)]
                retained_cov=coverage_metrics(spans,goldturns) if turn_eligible else None;retrieved_cov=coverage_metrics(output_spans,goldturns) if turn_eligible else None
                ranking=[]
                for f in returned:
                    sid=f['row']['source_id']
                    if sid not in ranking:ranking.append(sid)
                rel=[int(sid in goldsessions) for sid in ranking];mrr=next((1/(i+1) for i,x in enumerate(rel) if x),0.0)
                dcg=sum(x/math.log2(i+2) for i,x in enumerate(rel));ideal=sum(1/math.log2(i+2) for i in range(min(len(goldsessions),5)))
                info={'question_id':qid,'question_type':record['question_type'],'mode':mode,'policy':policy,'budget':cap,'eligible_session':eligible,'eligible_turn':turn_eligible,
                      'session_evidence_count':len(goldsessions),'marked_turn_count':len(goldturns),'session_retention':len(kept&goldsessions)/len(goldsessions) if eligible else None,'session_retrieval':len(found&goldsessions)/len(goldsessions) if eligible else None,
                      'retained_turn_coverage':retained_cov,'retrieved_turn_coverage':retrieved_cov,
                      'literal_answer_retained':any(answer in r['payload'].casefold() for r in rows) if eligible and answer else None,'literal_answer_retrieved':any(answer in f['text'].casefold() for f in returned) if eligible and answer else None,
                      'session_mrr5':mrr if eligible else None,'session_ndcg5':dcg/ideal if eligible and ideal else None,
                      'input_units':len(units),'evictions':evicted,**sizes,'ingestion_seconds':ingestion,'query_embedding_seconds':query_seconds,'retrieval_seconds':ranktime,'output_bytes':output_bytes,'candidate_windows':candidate_count,
                      'retained_ids':[r['memory_id'] for r in rows],'retrieved_windows':[{'memory_id':f['row']['memory_id'],'start':f['start'],'end':f['end'],'spans':clipped_spans(f)} for f in returned]}
                if number==0 and mode=='passage' and cap is None and args.sample=='original':
                    corrected=analyzer(store.db)
                    legacy=StageAStore('fifo',None)
                    for seq,unit in enumerate(units):legacy.add(seq,unit,vectors[unit.payload])
                    out['analyzer_comparison']={'case':qid,'original_stage_a':{'sizes':legacy.sizes(),'pages':analyzer(legacy.db)},'corrected':{'sizes':sizes,'pages':corrected}}
                    (ROOT/'data/results/stage_a_correction_binary_storage.json').write_text(json.dumps(out['analyzer_comparison'],indent=2)+'\n')
                    legacy.close()
                out['results'].append(info)
                with checkpoint.open('a') as file:file.write(json.dumps(info,sort_keys=True)+'\n')
                store.close();print(args.sample,number+1,'/',len(ids),qid,mode,policy,cap,flush=True)
        del vectors
    out['peak_process_rss_platform_units']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if cache is not None:cache.close()
    path=ROOT/f'data/results/stage_a_correction_binary_{args.sample}.json';path.write_text(json.dumps(out,indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
