"""Summarize complete compact/noncompact question pairs."""
import json,statistics,platform,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def avg(values):
 values=[v for v in values if v is not None]
 return statistics.mean(values) if values else None

def main():
 path=ROOT/'data/results/release_validation_pairs.jsonl'
 pairs=[json.loads(line) for line in path.read_text().splitlines()]
 out={}
 for compact,name in ((False,'noncompact'),(True,'compact')):
  rows=[next(r for r in p['pair'] if r['compact']==compact) for p in pairs]
  result={'histories':len(rows),'eligible':sum(r['eligible'] for r in rows)}
  for f in ('session_retention','session_retrieval','literal_answer_retrieved','regeneration_count','regeneration_seconds','ingestion_seconds','query_embedding_seconds','search_seconds','query_and_search_seconds'):
   result[f]=avg([r[f] for r in rows])
  for phase in ('retained','retrieved'):
   for metric in ('strict','normalized','partial'):
    result[f'{phase}_turn_{metric}']=avg([r[f'{phase}_turn_coverage'][metric] if r[f'{phase}_turn_coverage'] else None for r in rows])
  for f in ('total_sqlite_bytes','embedding_bytes','active_index_bytes','active_sessions','dormant_sessions'):
   result[f]=avg([r['before_search'][f] for r in rows])
  result['permanent_deletion_events']=sum(r['events'].get('permanent_deletion',0) for r in rows)
  result['fallback_questions']=sum(r['fallback'] for r in rows)
  result['dormant_evidence']=sum(r['dormant_evidence'] or 0 for r in rows)
  result['dormant_evidence_recovered']=sum(r['dormant_evidence_recovered'] or 0 for r in rows)
  out[name]=result
 differences={}
 for f in ('session_retention','session_retrieval','search_seconds'):
  values=[p['pair'][1][f]-p['pair'][0][f] for p in pairs if p['pair'][0][f] is not None]
  differences[f]={'mean_difference':avg(values),'compact_higher':sum(v>1e-12 for v in values),'tie':sum(abs(v)<=1e-12 for v in values),'compact_lower':sum(v< -1e-12 for v in values)}
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 summary={'config':{'development_indices':'65:78','question_ids':split['development'][65:78],
  'dataset_sha256':split['source_sha256'],'model':'sentence-transformers/all-MiniLM-L6-v2',
  'model_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
  'python':sys.version.split()[0],'platform':platform.platform(),
  'histories_planned':13,'wall_time_limit_seconds':600,
  'active_index_bytes':250000,'total_sqlite_bytes':1600000,'fallback_limit':3,'output_bytes':8000,'retention':'fifo',
  'ingestion_embeddings':'existing cache only','query_and_regeneration':'local sentence transformer','prior_confirmed_recalls':0},
  'histories_completed':len(pairs),'results':out,'paired_differences':differences}
 dest=ROOT/'reports/release_validation_summary.json';dest.write_text(json.dumps(summary,indent=2)+'\n');print(dest)
if __name__=='__main__':main()
