"""Aggregate isolated development studies without exposing reference answers."""
import json,statistics
from pathlib import Path

def main():
 summary={}
 for name,file in [('session_budget','research_calibration.json'),('embedding_byte_budget','research_calibration_bytes.json')]:
  x=json.loads(Path('data/results',file).read_text());conditions={}
  for c in sorted({r['condition'] for r in x['per_question']}):
   rows=[r for r in x['per_question'] if r['condition']==c];eligible=[r for r in rows if r['eligible']]
   conditions[c]={'eligible':len(eligible),'retention_recall':statistics.mean(r['evidence_retained'] for r in eligible),'retrieval_recall_at_5':statistics.mean(r['metrics']['recall_at_5'] for r in eligible),'literal_answer_coverage':statistics.mean(r['literal_answer_covered'] for r in eligible if r['literal_answer_covered'] is not None),'embedding_bytes':statistics.mean(r['embedding_bytes'] for r in rows),'ingestion_seconds':statistics.mean(r['ingestion_seconds'] for r in rows),'retrieval_seconds':statistics.mean(r['retrieval_seconds'] for r in rows)}
  summary[name]={'conditions':conditions,'training':x['weights'],'embedding_byte_budget':x.get('embedding_byte_budget')}
 x=json.loads(Path('data/results/research_turn_retrieval_timed.json').read_text()); methods={}
 for m in ('dense','bm25','hybrid'):
  rows=[r for r in x['results'] if r['method']==m];eligible=[r for r in rows if r['eligible']]
  methods[m]={'eligible':len(eligible),'turn_evidence_recall_at_5':statistics.mean(r['metrics']['recall_at_5'] for r in eligible),'literal_answer_coverage':statistics.mean(r['literal_answer_covered'] for r in eligible if r['literal_answer_covered'] is not None),'ranking_seconds':statistics.mean(r['ranking_seconds'] for r in rows),'raw_index_text_bytes':statistics.mean(r['raw_index_text_bytes'] for r in rows),'dense_vector_float_bytes':statistics.mean(r['dense_vector_float_bytes'] for r in rows)}
 summary['turn_retrieval']={'config':x['config'],'cached_prepare_seconds':x['embedding_cache_seconds'],'methods':methods}
 Path('reports/research_integration_results.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
