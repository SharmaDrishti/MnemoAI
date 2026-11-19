"""Aggregate the fixed three-question Stage B comparison."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def mean(values):
 values=[v for v in values if v is not None]
 return statistics.mean(values) if values else None

def main():
 source=json.loads((ROOT/'data/results/stage_b_benchmark.json').read_text())
 summary={}
 for policy in ('permanent','cache','reversible','reversible_reinforced','full'):
  rows=[r for r in source['results'] if r['policy']==policy]
  obj={'questions':len(rows),'eligible':sum(r['eligible'] for r in rows)}
  for name in ('session_retention','session_retrieval','literal_answer_retrieved','ingestion_seconds','query_embedding_seconds',
               'end_to_end_search_seconds','query_and_search_seconds','active_search_seconds','fallback_lookup_seconds',
               'final_ranking_seconds','event_budget_seconds','dormant_candidates','recovered_count','recovered_evidence_sessions'):
   obj[name]=mean([r[name] for r in rows])
  for which in ('retained','retrieved'):
   for metric in ('strict','normalized','partial'):
    obj[f'{which}_turn_{metric}']=mean([r[f'{which}_turn_coverage'][metric] if r[f'{which}_turn_coverage'] else None for r in rows])
  for field in ('active_index_bytes','total_sqlite_bytes','active_sessions','dormant_sessions','embedding_bytes','event_count'):
   obj[field]=mean([r['before_search'][field] for r in rows])
  obj['fallback_questions']=sum(r['fallback'] for r in rows)
  obj['demotion_events']=sum(r['event_counts'].get('demotion',0) for r in rows)
  obj['permanent_deletion_events']=sum(r['event_counts'].get('permanent_deletion',0) for r in rows)
  summary[policy]=obj
 path=ROOT/'reports/stage_b_results.json'
 path.write_text(json.dumps({'config':source['config'],'dataset_sha256':source['dataset_sha256'],'summary':summary},indent=2)+'\n');print(path)
if __name__=='__main__':main()
