"""Aggregate completed Phase 5 results while retaining per-question files."""
import json,statistics
from pathlib import Path

def main():
 out={}
 for label,path in [('sessions_20','data/results/phase5_c20.json'),('bytes_1500000','data/results/phase5_bytes.json')]:
  data=json.loads(Path(path).read_text()); policies={}
  for name in sorted({r['policy'] for r in data['results']}):
   rows=[r for r in data['results'] if r['policy']==name and r['split']=='development'];eligible=[r for r in rows if r['eligible']]
   if not eligible:continue
   metrics={k:statistics.mean(r['metrics'][k] for r in eligible) for k in ('recall_at_1','recall_at_5','mrr','ndcg_at_5')}
   metrics.update(evidence_retention_recall=statistics.mean(r['evidence_retention_recall'] for r in eligible),eligible=len(eligible),questions=len(rows),
                  embedding_json_bytes=statistics.mean(r['embedding_json_bytes'] for r in rows),sqlite_bytes=statistics.mean(r['sqlite_bytes'] for r in rows),
                  retained_sessions=statistics.mean(r['retained_sessions'] for r in rows),ingestion_seconds=statistics.mean(r['ingestion_seconds'] for r in rows),retrieval_seconds=statistics.mean(r['retrieval_seconds'] for r in rows))
   policies[name]=metrics
  out[label]={'dataset_sha256':data['dataset_sha256'],'representation':data['representation'],'configuration':data['config'],'policies':policies}
 Path('reports/phase5_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
 for label, data in out.items():
  print(label)
  for name,v in data['policies'].items(): print(name,round(v['recall_at_5'],3),round(v['evidence_retention_recall'],3),round(v['embedding_json_bytes']/1e6,2),v['eligible'])
if __name__=='__main__':main()
