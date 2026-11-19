"""Predeclared Stage A comparison; development only; no archive retrieval."""
import hashlib,json,math,os,resource,sys,tempfile,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.stage_a_units import make_units,fully_covered
from mnemoai.stage_a_store import StageAStore
from mnemoai.embeddings import SentenceTransformerEmbedder,MODEL_REVISION
from chunking_study import chunks
from run_pilot import parse_date,MODEL

BUDGETS=(1000000,2000000);CONTEXT_BUDGET=8000

def prepare(model,texts):
    """Compute shared vectors once; scratch data is never accessed by ranking."""
    unique=list(dict.fromkeys(texts));flat=[];sizes=[]
    for t in unique:
        pieces=chunks(t,model.model.tokenizer,model.model.max_seq_length)
        sizes.append(len(pieces));flat.extend(pieces)
    vectors=[]
    for start in range(0,len(flat),32):
        result=model.model.encode(flat[start:start+32],batch_size=32,convert_to_numpy=True,show_progress_bar=False)
        vectors.extend(result.tolist())
        if start%320==0:print('encoded',min(start+32,len(flat)),'/',len(flat),flush=True)
    result={};offset=0
    for text,n in zip(unique,sizes):result[text]=vectors[offset:offset+n];offset+=n
    return result,len(flat)


def retrieval(rows, query_vector):
    """Only database rows and query vector enter the ranker."""
    start=time.perf_counter(); q=np.asarray(query_vector);scored=[]
    for row in rows:
        matrix=np.asarray(json.loads(row['embedding']))
        similarity=(matrix@q)/np.maximum(np.linalg.norm(matrix,axis=1)*np.linalg.norm(q),1e-12)
        scored.append((float(np.max(similarity)),row))
    scored.sort(key=lambda pair:(-pair[0],pair[1]['seq']))
    chosen=[];used=skipped=0
    for _,row in scored:
        size=len(row['payload'].encode('utf-8'))
        if used+size<=CONTEXT_BUDGET:chosen.append(row);used+=size
        else:skipped+=1
        if len(chosen)==5:break
    return chosen,used,skipped,time.perf_counter()-start


def marked_turn_fraction(rows,gold_turns):
    if not gold_turns:return None
    spans=[span for row in rows for span in json.loads(row['metadata'])['spans']]
    return sum(fully_covered(spans,*turn) for turn in gold_turns)/len(gold_turns)


def main():
    source=ROOT/'data/raw/longmemeval_s_cleaned.json';raw=source.read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
    if sha!=split['source_sha256']:raise ValueError('Dataset checksum mismatch')
    ids=split['development'][60:65];wanted=set(ids);dataset={r['question_id']:r for r in json.loads(raw) if r['question_id'] in wanted};del raw
    model=SentenceTransformerEmbedder(local_files_only=True)
    out={'dataset_sha256':sha,'config':{'development_indices':'60:65','question_ids':ids,'representation':['session','turn','pair','passage'],'retention':['fifo','length'],'sqlite_physical_byte_budgets':BUDGETS,'full_store':'unconstrained reference','context_neighbor_characters':160,'retrieval':'max chunk cosine; top five whole units','output_context_bytes':CONTEXT_BUDGET,'cutoff':'session_date <= question_date','model':MODEL,'model_revision':MODEL_REVISION,'evidence_labels':'evaluator only after ingestion'},'results':[],'preprocessing':[]}
    checkpoint=ROOT/'data/results/stage_a_per_question.jsonl';checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_text('')
    for qid in ids:
        record=dataset[qid];cutoff=parse_date(record['question_date']);groups=sorted(enumerate(zip(record['haystack_dates'],record['haystack_session_ids'],record['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]))
        cases={mode:[] for mode in ('session','turn','pair','passage')};goldturns=[]
        for occurrence,(_, (date,sid,turns)) in enumerate(groups):
            for i,turn in enumerate(turns):
                if turn.get('has_answer') is True:goldturns.append((sid,occurrence,i,len(turn['content'])))
            if parse_date(date)<=cutoff:
                for mode in cases:cases[mode].extend(make_units(qid,sid,occurrence,date,turns,mode))
        alltexts=[u.payload for mode in cases.values() for u in mode]
        start=time.perf_counter();vectors,chunk_count=prepare(model,alltexts);pretime=time.perf_counter()-start
        scratch_bytes=sum(len(json.dumps(v).encode())+len(k.encode()) for k,v in vectors.items())
        start=time.perf_counter();qvec=model.embed(record['question'].strip());qtime=time.perf_counter()-start
        out['preprocessing'].append({'question_id':qid,'unique_payloads':len(vectors),'chunks':chunk_count,'embedding_seconds':pretime,'query_embedding_seconds':qtime,'scratch_payload_vector_json_bytes':scratch_bytes})
        # This separate object is never passed to retention or ranking.
        goldsessions=set(record['answer_session_ids']);answer=str(record['answer']).casefold();eligible=bool(goldsessions) and not qid.endswith('_abs');turn_eligible=bool(goldturns) and not qid.endswith('_abs')
        for mode,unit_list in cases.items():
            for policy,cap in [(p,b) for p in ('fifo','length') for b in BUDGETS]+[('fifo',None)]:
                store=StageAStore(policy,cap);start=time.perf_counter();evicted=0
                for seq,unit in enumerate(unit_list):evicted+=len(store.add(seq,unit,vectors[unit.payload]))
                ingestion=time.perf_counter()-start;rows=store.rows();sizes=store.sizes()
                # Verify actual serialized file image and budget, including indexes.
                with tempfile.NamedTemporaryFile() as file:
                    file.write(store.db.serialize());file.flush();actual=os.path.getsize(file.name)
                if actual!=sizes['sqlite_file_bytes'] or (cap is not None and actual>cap):raise AssertionError('Physical SQLite accounting failed')
                chosen,context_bytes,skipped,ranktime=retrieval(rows,qvec)
                # Gold IDs/flags and answer are first used only after storage and ranking.
                def session_ids(rlist):return {json.loads(r['metadata'])['session_id'] for r in rlist}
                kept=session_ids(rows);retrieved=session_ids(chosen)
                rank_sids=[]
                for row in chosen:
                    sid=json.loads(row['metadata'])['session_id']
                    if sid not in rank_sids:rank_sids.append(sid)
                rel=[int(sid in goldsessions) for sid in rank_sids]
                mrr=next((1/(i+1) for i,x in enumerate(rel) if x),0.0)
                dcg=sum(v/math.log2(i+2) for i,v in enumerate(rel));ideal=sum(1/math.log2(i+2) for i in range(min(len(goldsessions),5)))
                info={'question_id':qid,'question_type':record['question_type'],'eligible_session':eligible,'eligible_turn':turn_eligible,'mode':mode,'policy':policy,'budget':cap,'full_store':cap is None,'input_units':len(unit_list),'evictions':evicted,**sizes,
                      'session_evidence_count':len(goldsessions),'session_retention':len(kept&goldsessions)/len(goldsessions) if eligible else None,'session_retrieval':len(retrieved&goldsessions)/len(goldsessions) if eligible else None,
                      'marked_turn_count':len(goldturns),'marked_turn_retention':marked_turn_fraction(rows,goldturns) if turn_eligible else None,'marked_turn_retrieval':marked_turn_fraction(chosen,goldturns) if turn_eligible else None,
                      'literal_answer_retained':any(answer in r['payload'].casefold() for r in rows) if eligible and answer else None,'literal_answer_retrieved':any(answer in r['payload'].casefold() for r in chosen) if eligible and answer else None,
                      'session_mrr5':mrr if eligible else None,'session_ndcg5':dcg/ideal if eligible and ideal else None,
                      'ingestion_seconds':ingestion,'query_embedding_seconds':qtime,'retrieval_ranking_seconds':ranktime,'output_bytes':context_bytes,'oversized_units_skipped':skipped,
                      'retained_ids':[r['memory_id'] for r in rows],'retrieved_ids':[r['memory_id'] for r in chosen],
                      'retained_provenance':[json.loads(r['metadata']) for r in rows]}
                out['results'].append(info)
                with checkpoint.open('a') as file:file.write(json.dumps(info,sort_keys=True)+'\n')
                store.close();print(qid,mode,policy,cap,flush=True)
        del vectors
    out['peak_process_rss_platform_units']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path=ROOT/'data/results/stage_a_experiment.json';path.write_text(json.dumps(out,indent=2)+'\n');print('Saved',path,flush=True)
if __name__=='__main__':main()
