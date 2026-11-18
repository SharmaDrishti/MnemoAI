"""Summarize completed Phase 4 conditions; never substitute missing results."""
import json,statistics
from pathlib import Path

def main():
 summary={}
 for cap in (10,20,40):
  path=Path(f'data/results/phase4_c{cap}.json')
  if not path.exists():
   summary[str(cap)]={'status':'not completed'};continue
  data=json.loads(path.read_text());output={'config':data['config'],'cache':data['cache'],'policies':{}}
  for part in ('pilot','development'):
   output['policies'][part]={}
   for policy in sorted({r['policy'] for r in data['results']}):
    rows=[r for r in data['results'] if r['split']==part and r['policy']==policy]; eligible=[r for r in rows if r['eligible']]
    if not rows or not eligible:continue
    result={'count':len(rows),'eligible':len(eligible)}
    for key in ('evidence_retention_recall','retained_sessions','retained_chunks','embedding_json_bytes','sqlite_bytes','ingestion_seconds','retrieval_seconds'):
     samples=eligible if key=='evidence_retention_recall' else rows
     result[key]=statistics.mean(r[key] for r in samples)
    for key in ('recall_at_1','recall_at_5','mrr','ndcg_at_5'):
     result[key]=statistics.mean(r['metrics'][key] for r in eligible)
    output['policies'][part][policy]=result
  summary[str(cap)]=output
 path=Path('reports/phase4_benchmark_summary.json');path.write_text(json.dumps(summary,indent=2)+'\n');print('Wrote',path)
if __name__=='__main__':main()
