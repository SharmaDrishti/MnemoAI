"""Summaries and post-retrieval lexical diagnostics, development study only."""
from collections import Counter
import json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.granularity import units
from research_turn_retrieval import tokens

def avg(xs):return statistics.mean(xs) if xs else None

def main():
 study=json.loads((ROOT/'data/results/granularity_experiment.json').read_text());rows=study['results'];out={'config':study['config'],'cache':study['cache'],'conditions':{},'category':{},'sleep_dry_run':study['sleep_dry_run']}
 for name in sorted({r['condition'] for r in rows}):
  out['conditions'][name]={}
  for method in ('dense','bm25','hybrid'):
   allrows=[r for r in rows if r['condition']==name and r['retrieval']==method];eligible=[r for r in allrows if r['eligible']]
   out['conditions'][name][method]={'questions':len(allrows),'eligible':len(eligible)}
   for key in ('evidence_turn_retention_overlap','evidence_turn_retrieval_overlap','literal_answer_retained','literal_answer_retrieved'):
    out['conditions'][name][method][key]=avg([r[key] for r in eligible if r[key] is not None])
   for key in ('active_units','created_units','active_text_bytes','embedding_json_bytes','sqlite_file_bytes','output_bytes','skipped_too_large','ingestion_seconds','ranking_seconds'):
    out['conditions'][name][method][key]=avg([r[key] for r in allrows])
 for typ in sorted({r['question_type'] for r in rows}):
  out['category'][typ]={}
  for method in ('dense','bm25','hybrid'):
   matching=[r for r in rows if r['condition']=='fifo_turn' and r['retrieval']==method and r['question_type']==typ and r['eligible']]
   out['category'][typ][method]={'n':len(matching),'retrieval_overlap':avg([r['evidence_turn_retrieval_overlap'] for r in matching]),'literal_coverage':avg([r['literal_answer_retrieved'] for r in matching])}
 ids={r['question_id'] for r in rows};data={r['question_id']:r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text()) if r['question_id'] in ids};lex=[]
 for qid in ids:
  r=data[qid];query=set(tokens(r['question']));index={}
  for date,sid,turns in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']):
   for u in units(sid,date,turns,'turn'):index[u.unit_id]=u.text
  for method in ('dense','bm25','hybrid'):
   row=next(z for z in rows if z['question_id']==qid and z['condition']=='fifo_turn' and z['retrieval']==method)
   found=set(tokens(' '.join(index[i] for i in row['retrieved_unit_ids'])));lex.append({'method':method,'query_term_coverage':len(query&found)/len(query) if query else 0})
 out['lexical_diagnostic']={m:avg([x['query_term_coverage'] for x in lex if x['method']==m]) for m in ('dense','bm25','hybrid')}
 out['warnings']=['Turn overlap is not exact evidence preservation for an extractive span.','Session conditions skip entire units over the 8000-byte output limit.','Query-term coverage includes common words and is an observation, not a causal explanation.','Text/embedding quotas exclude metadata, DB overhead, archived input, model and cache.']
 (ROOT/'reports/granularity_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'lexical':out['lexical_diagnostic'],'sleep':out['sleep_dry_run']},indent=2))
if __name__=='__main__':main()
