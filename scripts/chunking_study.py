"""Compare unchunked and token-windowed unlimited retrieval on pilot/development only."""
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts'))
from run_pilot import content, parse_date

def chunks(text, tokenizer, max_length):
    """Non-overlapping content-token windows; each encoded window fits the model."""
    ids=tokenizer.encode(text,add_special_tokens=False,truncation=False)
    size=max_length-tokenizer.num_special_tokens_to_add(pair=False)
    if size <= 0: raise ValueError('Invalid token budget')
    def safe(window):
        text = tokenizer.decode(window, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) <= max_length:
            return [text]
        if len(window) < 2:
            raise ValueError('Cannot safely reconstruct token window')
        mid = len(window) // 2
        return safe(window[:mid]) + safe(window[mid:])
    return [chunk for i in range(0, len(ids), size) for chunk in safe(ids[i:i+size])] or ['']

def rank(vectors, q):
    norms=np.linalg.norm(vectors,axis=1)*np.linalg.norm(q)
    return vectors@q / np.maximum(norms,1e-12)

def main():
    data=json.loads((root/'data/raw/longmemeval_s_cleaned.json').read_text()); split=json.loads((root/'data/splits/longmemeval_s_seed2027.json').read_text()); lookup={x['question_id']:x for x in data}
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True); tok=model.tokenizer
    result=[];start=time.perf_counter()
    for part,ids in [('pilot',split['pilot']),('development_sample',split['development'][:10])]:
        for n,qid in enumerate(ids):
            r=lookup[qid]; qdate=parse_date(r['question_date']); rows=[(sid,content(s)) for sid,d,s in zip(r['haystack_session_ids'],r['haystack_dates'],r['haystack_sessions']) if parse_date(d)<=qdate]
            gold=set(r['answer_session_ids']); eligible=bool(gold) and not qid.endswith('_abs')
            texts=[text for _,text in rows]; windows=[chunks(text,tok,model.max_seq_length) for text in texts]; flat=[c for cs in windows for c in cs]
            # Decoding and retokenizing can expand some subwords. Confirm no silent truncation.
            lengths=tok(flat,add_special_tokens=True,truncation=False,return_length=True,verbose=False)['length']
            if max(lengths,default=0)>model.max_seq_length: raise ValueError('Decoded chunk exceeds token limit')
            q=model.encode(r['question'],convert_to_numpy=True); orig=model.encode(texts,batch_size=32,convert_to_numpy=True,show_progress_bar=False); vec=model.encode(flat,batch_size=32,convert_to_numpy=True,show_progress_bar=False)
            origscores=rank(orig,q); chunkscores=rank(vec,q); scores=[]; pos=0
            for cs in windows: scores.append(float(max(chunkscores[pos:pos+len(cs)])));pos+=len(cs)
            entry={'split':part,'question_id':qid,'eligible':eligible,'sessions':len(rows),'chunks':len(flat),'evidence_count':len(gold)}
            for mode,values in [('original',origscores),('chunked',scores)]:
                order=np.argsort(-np.array(values),kind='stable')[:5]; retrieved={rows[i][0] for i in order}
                entry[mode+'_recall5']=len(gold&retrieved)/len(gold) if eligible else None
            result.append(entry); print(part,n+1,'/',len(ids),'chunks',len(flat),flush=True)
    out={'note':'unlimited policy only; sessions after question timestamp excluded; max chunk cosine aggregated by original session ID; not directly comparable to earlier pilot','seconds':time.perf_counter()-start,'results':result}
    (root/'reports/chunking_study.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
