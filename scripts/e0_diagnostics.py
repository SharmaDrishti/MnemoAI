"""Frozen E0: development-only diagnostics, not an inference architecture."""
import hashlib,json,math,random,statistics,sys,tempfile,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.adaptive_v2 import V2Config,DualStrengthMemoryStore
from mnemoai.clock import SimulationClock
from phase4_benchmark import Cache,SPACE
from run_pilot import content,parse_date

SEEDS=(17,42,77,101,2027);BOOTSTRAPS=2000;BUDGET=20

def auc(labels,values):
 positive=[x for x,y in zip(values,labels) if y];negative=[x for x,y in zip(values,labels) if not y]
 if not positive or not negative:return None
 ordered=sorted(zip(values,labels));rank_sum=0.;i=0
 while i<len(ordered):
  j=i+1
  while j<len(ordered) and ordered[j][0]==ordered[i][0]:j+=1
  rank_sum+=sum(y for _,y in ordered[i:j])*(i+1+j)/2;i=j
 return (rank_sum-len(positive)*(len(positive)+1)/2)/(len(positive)*len(negative))

def grouped_bootstrap(pairs,components,seed=2027):
 grouped=defaultdict(list)
 for qid,difference in pairs:grouped[components[qid]].append(difference)
 groups=list(grouped.values());rng=random.Random(seed);samples=[]
 if len(groups)<2:return {'components':len(groups),'interval':None}
 for _ in range(BOOTSTRAPS):
  draws=[rng.choice(groups) for _ in groups];values=[x for g in draws for x in g];samples.append(statistics.mean(values))
 samples.sort();return {'components':len(groups),'questions':sum(map(len,groups)),'mean':statistics.mean(x for _,x in pairs),'interval':[samples[int(.025*(BOOTSTRAPS-1))],samples[int(.975*(BOOTSTRAPS-1))]],'bootstrap_replicates':BOOTSTRAPS,'note':'Component bootstrap assumes independence across evidence components; shared background violates that assumption.'}

def rank_metrics(selected, gold, q, cache, scores_mode='max'):
 scores=[]
 for x in selected:
  vec=np.asarray(cache.embed_chunks(x['text']));sim=vec@q/np.maximum(np.linalg.norm(vec,axis=1)*np.linalg.norm(q),1e-12)
  score=float(np.max(sim) if scores_mode=='max' else np.mean(sim) if scores_mode=='mean' else np.mean(np.sort(sim)[-3:]))
  scores.append((x,score,len(sim)))
 ordered=sorted(scores,key=lambda a:-a[1]);top={x['sid'] for x,_,_ in ordered[:5]}
 first=next((1/(i+1) for i,(x,_,_) in enumerate(ordered[:5]) if x['sid'] in gold),0.0)
 return {'retrieved':len(top&gold),'mrr5':first,'ranking':[x['sid'] for x,_,_ in ordered], 'scores':[{'sid':x['sid'],'score':s,'chunks':n} for x,s,n in scores]}

def main():
 started=time.perf_counter();raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());sha=hashlib.sha256(raw).hexdigest()
 if sha!=split['source_sha256']:raise ValueError('Dataset hash mismatch')
 dev_ids=split['development'];allowed=set(dev_ids);records={r['question_id']:r for r in json.loads(raw) if r['question_id'] in allowed};del raw
 # Evidence-only components use development labels, never held-out labels.
 parents={q:q for q in dev_ids}
 def find(x):
  if parents[x]!=x:parents[x]=find(parents[x])
  return parents[x]
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parents[b]=a
 evidence_owners=defaultdict(list)
 for q in dev_ids:
  for sid in records[q]['answer_session_ids']:evidence_owners[sid].append(q)
 for owners in evidence_owners.values():
  for q in owners[1:]:union(owners[0],q)
 components={q:find(q) for q in dev_ids};groups=Counter(components.values());background_owners=defaultdict(set)
 for q in dev_ids:
  r=records[q];gold=set(r['answer_session_ids'])
  for sid in r['haystack_session_ids']:
   if sid not in gold:background_owners[sid].add(components[q])
 component_report={'development_questions':len(dev_ids),'components':len(groups),'largest_component':max(groups.values()),'component_size_counts':dict(sorted(Counter(groups.values()).items())),'shared_background_session_ids_across_components':sum(len(x)>1 for x in background_owners.values()),'note':'No held-out evidence or histories inspected; shared background and semantic/fact overlap remain.'}
 model=SentenceTransformerEmbedder(local_files_only=True);cache=Cache(model);tokenizer=model.model.tokenizer
 # Session occurrence analysis; separate from policy input.
 occurrences=[];paired_lengths=[];matched=[]
 for qid in dev_ids:
  r=records[qid]
  if qid.endswith('_abs'):continue
  gold=set(r['answer_session_ids']);sessions=[]
  for date,sid,turns in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']):
   text=content(turns).strip();sessions.append({'sid':sid,'date':date,'text':text,'words':len(text.split()),'evidence':sid in gold})
  positives=[s for s in sessions if s['evidence']];negatives=[s for s in sessions if not s['evidence']]
  if positives and negatives:
   paired_lengths.append((qid,statistics.median(s['words'] for s in positives)-statistics.median(s['words'] for s in negatives)))
   available=negatives[:];matches=[]
   for e in sorted(positives,key=lambda z:z['words'],reverse=True):
    if not available:break
    best=min(available,key=lambda z:(abs(z['words']-e['words']),z['sid']));available.remove(best);matches.extend([e,best])
   if len(matches)>=2:
    k=len(matches)//2;length_keep=sorted(matches,key=lambda s:(s['words'],s['date'],s['sid']),reverse=True)[:k];fifo_keep=sorted(matches,key=lambda s:(s['date'],s['sid']),reverse=True)[:k]
    def recall(chosen):return sum(s['evidence'] for s in chosen)/k
    rand=[]
    for seed in SEEDS:rand.append(recall(random.Random(f'{seed}:{qid}').sample(matches,k)))
    matched.append({'qid':qid,'gold_sessions':k,'length':recall(length_keep),'fifo':recall(fifo_keep),'random_mean':statistics.mean(rand),'mean_pair_absolute_word_gap':statistics.mean(abs(matches[i]['words']-matches[i+1]['words']) for i in range(0,len(matches),2))})
  occurrences.extend(sessions)
 print('Tokenizing',len(occurrences),'development session occurrences',flush=True)
 for start in range(0,len(occurrences),128):
  batch=occurrences[start:start+128];lengths=tokenizer([s['text'] for s in batch],truncation=False,add_special_tokens=False,return_length=True,verbose=False)['length']
  for s,n in zip(batch,lengths):s['tokens']=n;s['theoretical_chunks']=max(1,math.ceil(n/254))
 length_info={}
 for label in (True,False):
  group=[s for s in occurrences if s['evidence']==label];length_info['evidence' if label else 'background']={'n':len(group),**{key:{'mean':statistics.mean(s[key] for s in group),'median':statistics.median(s[key] for s in group)} for key in ('words','tokens','theoretical_chunks')}}
 length_info['pooled_word_auc']=auc([s['evidence'] for s in occurrences],[s['words'] for s in occurrences]);length_info['paired_median_word_difference']=grouped_bootstrap(paired_lengths,components)
 length_info['matched_control']={'questions':len(matched),'mean_pair_absolute_word_gap':statistics.mean(x['mean_pair_absolute_word_gap'] for x in matched),'length_recall':statistics.mean(x['length'] for x in matched),'fifo_recall':statistics.mean(x['fifo'] for x in matched),'random_recall':statistics.mean(x['random_mean'] for x in matched),'length_minus_random_ci':grouped_bootstrap([(x['qid'],x['length']-x['random_mean']) for x in matched],components),'warning':'Gold labels used only to create diagnostic balanced matched pools; not a deployable policy.'}
 # Frozen policy replay on first 50 development questions.
 results=[];rng_ids=dev_ids[:50]
 for index,qid in enumerate(rng_ids):
  r=records[qid];cutoff=parse_date(r['question_date']);allrows=sorted([{'date':parse_date(d),'sid':sid,'text':content(s).strip()} for d,sid,s in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions'])],key=lambda x:x['date']);rows=[x for x in allrows if x['date']<=cutoff]
  if not rows:continue
  # Labels are separated; only oracle and the final scoring code can see them.
  gold=set(r['answer_session_ids']);eligible=bool(gold) and not qid.endswith('_abs');query=np.asarray(cache.embed(r['question'].strip()))
  selected={'fifo':rows[-BUDGET:],'length':sorted(enumerate(rows),key=lambda t:(min(len(t[1]['text'].split())/2000,1),t[0]),reverse=True)[:BUDGET]}
  selected['length']=[x for _,x in selected['length']]
  for seed in SEEDS:
   sampled=random.Random(f'{seed}:{qid}').sample(rows,min(BUDGET,len(rows)));selected[f'random_{seed}']=sorted(sampled,key=lambda x:x['date'])
  for name,cls,cfg in [('v1',AdaptiveMemoryStore,AdaptiveConfig(BUDGET,ingestion_boost=.1)),('v2',DualStrengthMemoryStore,V2Config(BUDGET))]:
   clock=SimulationClock(rows[0]['date'])
   with tempfile.TemporaryDirectory() as tmp:
    with cls(tmp+'/db',cache,cfg,clock,embedding_space=SPACE) as store:
     occurrence_by_id={}
     for row in rows:
      clock.advance(row['date']-clock.now())
      memory=store.add(row['text'],source_id=row['sid'],salience=min(len(row['text'].split())/2000,1))
      occurrence_by_id[memory.id]=row
     selected[name]=[occurrence_by_id[m.id] for m in store.list_memories()]
  # Explicitly labeled diagnostic only; never used by other conditions.
  pre_gold=[x for x in rows if x['sid'] in gold];rest=[x for x in rows if x['sid'] not in gold]
  selected['oracle']=pre_gold[-BUDGET:]+rest[-max(0,BUDGET-len(pre_gold)): ] if len(pre_gold)<BUDGET else pre_gold[-BUDGET:]
  seen={x['sid'] for x in rows};future=gold-seen
  original_position={id(row):i for i,row in enumerate(rows)}
  for condition,keep in selected.items():
   if len(keep)>BUDGET:raise AssertionError('Retention budget exceeded')
   keep=sorted(keep,key=lambda row:original_position[id(row)])
   retained={x['sid'] for x in keep};retgold=gold&retained
   agg={mode:rank_metrics(keep,gold,query,cache,mode) for mode in ('max','mean','top3')}
   for mode,a in agg.items():
    found=a['retrieved']; total=len(gold)
    loss={'cutoff':len(future)/total,'evicted':len((gold&seen)-retained)/total,'retained_not_top5':(len(retgold)-found)/total,'retrieved':found/total} if eligible else None
    results.append({'question_id':qid,'condition':condition,'aggregation':mode,'eligible':eligible,'gold_count':total,'cutoff_gold':len(future),'retained_gold':len(retgold),'retrieved_gold':found,'recall5':found/total if eligible else None,'mrr5':a['mrr5'] if eligible else None,'loss':loss,'retained_session_ids':[x['sid'] for x in keep],'ranked_session_ids':a['ranking'],'chunk_scores':a['scores'],'text_bytes':sum(len(x['text'].encode()) for x in keep),'embedding_json_bytes':sum(len(json.dumps(v).encode()) for x in keep for v in cache.embed_chunks(x['text']))})
  print('E0',index+1,'/',len(rng_ids),flush=True)
 # Paired aggregation bootstrap and policy comparison.
 def select(cond,mode='max'):return {r['question_id']:r for r in results if r['condition']==cond and r['aggregation']==mode and r['eligible']}
 length=select('length');randoms=[select(f'random_{s}') for s in SEEDS];common=[q for q in length if all(q in d for d in randoms)]
 paired=[(q,length[q]['retained_gold']/length[q]['gold_count']-statistics.mean(d[q]['retained_gold']/d[q]['gold_count'] for d in randoms)) for q in common]
 maxrows=select('fifo','max');meanrows=select('fifo','mean');aggreg=[(q,maxrows[q]['recall5']-meanrows[q]['recall5']) for q in maxrows if q in meanrows]
 output={'dataset_sha256':sha,'config':{'development_count':len(dev_ids),'e0_questions':rng_ids,'session_budget':BUDGET,'seeds':SEEDS,'bootstrap_replicates':BOOTSTRAPS,'model_space':json.loads(SPACE),'cutoff':'session date <= question date','length_match_uses_labels':'diagnostic only','oracle':'diagnostic retention only'},'component_analysis':component_report,'length_analysis':length_info,'paired_length_minus_random':grouped_bootstrap(paired,components),'paired_fifo_max_minus_mean':grouped_bootstrap(aggreg,components),'per_question':results,'matched_per_question':matched,'duration_seconds':time.perf_counter()-started}
 (ROOT/'data/results/e0_full.json').write_text(json.dumps(output,indent=2)+'\n');summary={k:v for k,v in output.items() if k not in ('per_question','matched_per_question')};(ROOT/'reports/e0_summary.json').write_text(json.dumps(summary,indent=2)+'\n');cache.db.close()
if __name__=='__main__':main()
