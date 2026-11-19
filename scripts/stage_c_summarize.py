"""Aggregate the fixed three-history Stage C run without reopening the dataset."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def mean(values):
 values=[v for v in values if v is not None]
 return statistics.mean(values) if values else None
def main():
 source=json.loads((ROOT/'data/results/stage_c_benchmark.json').read_text())
 summary={}
 for name in ('stage_b','stage_c_uncompacted','fifo','lru','lfu','probation','adaptive'):
  rows=[r for r in source['results'] if r['policy']==name]
  result={'question_count':len(rows),'eligible_count':sum(r['eligible'] for r in rows)}
  for field in ('session_retention','session_retrieval','literal_answer_retrieved','dormant_candidates','recovered_count','recovered_evidence',
                'regeneration_count','regeneration_seconds','regeneration_candidate_bytes','ingestion_seconds','query_embedding_seconds','search_seconds','query_and_search_seconds'):
   result[field]=mean([r[field] for r in rows])
  result['fallback_questions']=sum(r['fallback'] for r in rows)
  for which in ('retained','retrieved'):
   for metric in ('strict','normalized','partial'):
    result[f'{which}_turn_{metric}']=mean([r[f'{which}_turn_coverage'][metric] if r[f'{which}_turn_coverage'] else None for r in rows])
  for field in ('active_index_bytes','total_sqlite_bytes','active_sessions','dormant_sessions','embedding_bytes','event_count'):
   result[field]=mean([r['before_search'][field] for r in rows])
  for event in ('permanent_deletion','demotion','recovery','probation','embedding_regeneration','reinforcement'):
   result[event+'_events']=sum(r['events'].get(event,0) for r in rows)
  summary[name]=result
 (ROOT/'reports/stage_c_results.json').write_text(json.dumps({'dataset_sha256':source['dataset_sha256'],'config':source['config'],'summary':summary},indent=2)+'\n')
 print(ROOT/'reports/stage_c_results.json')
if __name__=='__main__':main()
