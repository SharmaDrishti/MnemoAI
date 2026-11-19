"""Verbatim-turn retrieval under fixed context bytes, development cases only."""
import argparse,hashlib,json,math,re,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.evaluation import retrieval_metrics
from phase4_benchmark import Cache
from run_pilot import parse_date


def tokens(text):return re.findall(r"[a-z0-9]+",text.casefold())

def bm25(query,documents):
 docs=[Counter(tokens(text)) for text in documents];df=Counter()
 for doc in docs:df.update(doc.keys())
 n=len(docs);avg=sum(sum(d.values()) for d in docs)/max(n,1);scores=[]
 for doc in docs:
  length=sum(doc.values());score=0.
  for term in set(tokens(query)):
   count=doc[term]
   if count:score+=math.log(1+(n-df[term]+.5)/(df[term]+.5))*count*2.2/(count+1.2*(.25+.75*length/max(avg,1)))
  scores.append(score)
 return np.array(scores)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='data/results/research_turn_retrieval.json');args=parser.parse_args()
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();splits=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 if hashlib.sha256(raw).hexdigest()!=splits['source_sha256']:raise ValueError('Dataset hash mismatch')
 ids=splits['development'][35:50];data={r['question_id']:r for r in json.loads(raw) if r['question_id'] in ids};del raw
 inputs=[];labels={}
 for qid in ids:
  r=data[qid];cutoff=parse_date(r['question_date']);groups=sorted(zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']),key=lambda p:parse_date(p[0]));items=[];gold=set()
  for date,sid,turns in groups:
   for index,turn in enumerate(turns):
    ident=f'{sid}:{index}'
    if turn.get('has_answer',False):gold.add(ident)
    if parse_date(date)<=cutoff:
     items.append({'id':ident,'session_id':sid,'turn_index':index,'timestamp':date,'role':turn['role'],'text':f"{turn['role']}: {turn['content']}".strip()})
  inputs.append({'id':qid,'items':items,'query':r['question']});labels[qid]={'gold':gold,'answer':str(r['answer']),'abstention':qid.endswith('_abs')}
 del data
 model=SentenceTransformerEmbedder(local_files_only=True);cache=Cache(model);start=time.perf_counter()
 cache.prepare([row['text'] for case in inputs for row in case['items']]);cache.prepare([case['query'].strip() for case in inputs],session=False);encode_time=time.perf_counter()-start
 output={'dataset_sha256':splits['source_sha256'],'config':{'split':'development[35:50]','context_budget_utf8_bytes':8000,'top_k':5,'ranking':['dense_max_chunk','bm25','rrf_k60'],'cutoff':'session timestamp <= question timestamp','unit':'verbatim turn','note':'Full turn must fit; if it does not fit, skip it. This is a context byte budget, not a total index/disk budget.'},'embedding_cache_seconds':encode_time,'results':[]}
 for case in inputs:
  rows=case['items'];query=case['query'].strip();start=time.perf_counter();q=np.array(cache.embed(query));vectors=[];owner=[]
  for i,row in enumerate(rows):
   for vector in cache.embed_chunks(row['text']):vectors.append(vector);owner.append(i)
  mat=np.asarray(vectors); norms=np.linalg.norm(mat,axis=1)*np.linalg.norm(q);sims=mat@q/np.maximum(norms,1e-12);dense=np.full(len(rows),-1.0)
  for i,score in zip(owner,sims):dense[i]=max(dense[i],score)
  rank_dense=np.argsort(-dense,kind='stable');dense_seconds=time.perf_counter()-start
  start=time.perf_counter();sparse=bm25(query,[r['text'] for r in rows]);rank_sparse=np.argsort(-sparse,kind='stable');sparse_seconds=time.perf_counter()-start
  start=time.perf_counter();hybrid=np.zeros(len(rows))
  for rank,idx in enumerate(rank_dense,1):hybrid[idx]+=1/(60+rank)
  for rank,idx in enumerate(rank_sparse,1):hybrid[idx]+=1/(60+rank)
  hybrid_order=np.argsort(-hybrid,kind='stable');hybrid_seconds=time.perf_counter()-start
  for method,order in [('dense',rank_dense),('bm25',rank_sparse),('hybrid',hybrid_order)]:
   chosen=[];used=0
   for i in order:
    size=len(rows[i]['text'].encode('utf-8'))
    if used+size<=8000:chosen.append(rows[i]);used+=size
    if len(chosen)==5:break
   # Only the evaluator touches reference answers and evidence flags, after ranking.
   truth=labels[case['id']];gold=truth['gold'];eligible=bool(gold) and not truth['abstention'];ranked=[x['id'] for x in chosen]
   joined=' '.join(x['text'] for x in chosen).casefold(); answer=truth['answer']
   output['results'].append({'question_id':case['id'],'method':method,'eligible':eligible,'metrics':retrieval_metrics(ranked,gold) if eligible else None,'literal_answer_covered':answer.casefold() in joined if eligible and answer else None,'context_bytes':used,'indexed_turns':len(rows),'indexed_chunks':len(vectors),'raw_index_text_bytes':sum(len(r['text'].encode('utf-8')) for r in rows),'dense_vector_float_bytes':mat.nbytes,'ranking_seconds':{'dense':dense_seconds,'bm25':sparse_seconds,'hybrid':dense_seconds+sparse_seconds+hybrid_seconds}[method],'turn_ids':ranked})
  print(case['id'],flush=True)
 (ROOT/args.output).write_text(json.dumps(output,indent=2)+'\n');cache.db.close()
if __name__=='__main__':main()
