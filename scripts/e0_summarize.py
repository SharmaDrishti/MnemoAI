"""Summarize frozen E0, including retrospective chunk-score diagnostics."""
import hashlib,json,statistics,sys,platform,importlib.metadata
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from e0_diagnostics import grouped_bootstrap

def mean(vals):return statistics.mean(vals) if vals else None

def main():
 x=json.loads((ROOT/'data/results/e0_full.json').read_text());allrows=x['per_question'];policies={}
 for c in sorted({r['condition'] for r in allrows}):
  policies[c]={}
  for mode in ('max','mean','top3'):
   rows=[r for r in allrows if r['condition']==c and r['aggregation']==mode and r['eligible']]
   policies[c][mode]={'n':len(rows),'retention':mean([r['retained_gold']/r['gold_count'] for r in rows]),'recall5':mean([r['recall5'] for r in rows]),'mrr5':mean([r['mrr5'] for r in rows]),'loss_components':{k:mean([r['loss'][k] for r in rows]) for k in ('cutoff','evicted','retained_not_top5','retrieved')},'text_bytes':mean([r['text_bytes'] for r in rows]),'embedding_json_bytes':mean([r['embedding_json_bytes'] for r in rows])}
 qids=set(x['config']['e0_questions']);devdata={r['question_id']:r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text()) if r['question_id'] in qids};correlations={}
 for mode in ('max','mean','top3'):
  values=[]
  for row in allrows:
   if row['condition']!='fifo' or row['aggregation']!=mode or not row['eligible']:continue
   gold=set(devdata[row['question_id']]['answer_session_ids']);background=[s for s in row['chunk_scores'] if s['sid'] not in gold];chunks=[s['chunks'] for s in background];scores=[s['score'] for s in background]
   if len(set(chunks))>1 and len(set(scores))>1:
    value=float(spearmanr(chunks,scores).statistic)
    if np.isfinite(value):values.append(value)
  correlations[mode]={'n_questions':len(values),'mean_within_question_spearman':mean(values),'median_within_question_spearman':statistics.median(values) if values else None}
 # Build components from development evidence only for paired uncertainty.
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());dev=set(split['development'])
 all_dev={r['question_id']:r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text()) if r['question_id'] in dev};parents={q:q for q in dev}
 def root(q):
  if parents[q]!=q:parents[q]=root(parents[q])
  return parents[q]
 owners={}
 for q in split['development']:
  for sid in all_dev[q]['answer_session_ids']:
   if sid in owners:
    a,b=root(q),root(owners[sid]);parents[b]=a
   else:owners[sid]=q
 components={q:root(q) for q in dev}
 def lookup(condition,mode='max'):
  return {r['question_id']:r for r in allrows if r['condition']==condition and r['aggregation']==mode and r['eligible']}
 fifo=lookup('fifo'); comparisons={}
 for c in ('length','v1','v2'):
  other=lookup(c);pairs=[(q,other[q]['recall5']-fifo[q]['recall5']) for q in fifo if q in other]
  comparisons[c+'_minus_fifo_recall5']=grouped_bootstrap(pairs,components)
 out={'reproducibility':{'python':platform.python_version(),'numpy':importlib.metadata.version('numpy'),'scipy':importlib.metadata.version('scipy'),'model_revision':x['config']['model_space']['revision'],'diagnostic_script_sha256':hashlib.sha256((ROOT/'scripts/e0_diagnostics.py').read_bytes()).hexdigest()},'paired_policy_comparisons':comparisons,'dataset_sha256':x['dataset_sha256'],'config':x['config'],'component_analysis':x['component_analysis'],'length_analysis':x['length_analysis'],'paired_length_minus_random':x['paired_length_minus_random'],'paired_fifo_max_minus_mean':x['paired_fifo_max_minus_mean'],'policies':policies,'background_chunk_count_score_correlations':correlations,'correlation_warning':'Within-question associations among retained non-evidence sessions; relevance, source and content may confound them; not a causal measurement of maximum pooling.'}
 (ROOT/'reports/e0_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
