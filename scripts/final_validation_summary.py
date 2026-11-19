"""Aggregate per-stream outcomes; does not read LongMemEval."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def mean(values):return statistics.mean(values) if values else None

def summarize(rows):
 queries=[q for row in rows for q in row['questions']]
 dormant=[q for q in queries if q['prior_status']=='dormant']
 per_stream_recall=[mean([q['retrieved'] for q in row['questions']]) for row in rows]
 return {'streams':len(rows),'queries':len(queries),'retrieval_recall':mean(per_stream_recall),
         'source_partial_preservation':mean([mean([q['partial_source'] for q in row['questions']]) for row in rows]),
         'source_complete_preservation':mean([mean([q['complete_source'] for q in row['questions']]) for row in rows]),
         'permanent_loss':mean([row['permanent_loss'] for row in rows]),
         'target_retained_at_query':mean([mean([q['prior_status']!='deleted' for q in row['questions']]) for row in rows]),
         'dormant_query_count':len(dormant),'dormant_recoveries':sum(q['recovered'] for q in dormant),
         'dormant_recovery_rate':mean([q['recovered'] for q in dormant]),
         'fallback_rate':mean([mean([q['fallback'] for q in row['questions']]) for row in rows]),
         'total_bytes':mean([row['sizes']['total_sqlite_bytes'] for row in rows]),
         'peak_total_bytes':max(row['peak_total_bytes'] for row in rows),
         'active_index_bytes':mean([row['sizes']['active_index_bytes'] for row in rows]),
         'peak_active_index_bytes':max(row['peak_active_index_bytes'] for row in rows),
         'search_seconds':mean([mean([q['search_seconds'] for q in row['questions']]) for row in rows]),
         'regeneration_seconds':mean([mean([q['regeneration_seconds'] for q in row['questions']]) for row in rows]),
         'regenerations':sum(q['regeneration_count'] for q in queries),
         'total_processing_seconds':mean([row['total_seconds'] for row in rows]),
         'direct_reinforcement_events':sum(row['event_counts'].get('reinforcement',0) for row in rows),
         'associative_reinforcement_events':sum(row['event_counts'].get('associative_reinforcement',0) for row in rows),
         'permanent_deletion_events':sum(row['event_counts'].get('permanent_deletion',0) for row in rows)}

def main():
 source=json.loads((ROOT/'data/results/final_validation.json').read_text());rows=source['results'];out={}
 for budget in source['config']['budgets']:
  grouped={};profiles={}
  for policy in source['config']['policies']:
   selected=[r for r in rows if r['policy']==policy and r['budget']==budget]
   if policy=='full':selected=[r for r in rows if r['policy']=='full'][::2]
   grouped[policy]=summarize(selected)
   profiles[policy]={profile:summarize([r for r in selected if r['profile']==profile]) for profile in source['config']['profiles']}
  paired={}
  reference=[r for r in rows if r['policy']=='cognitive' and r['budget']==budget]
  for ablation in ('no_direct','no_association','no_decay'):
   other={(r['seed'],r['profile']):r for r in rows if r['policy']==ablation and r['budget']==budget}
   differences=[]
   for r in reference:
    a=mean([q['retrieved'] for q in r['questions']]);b=mean([q['retrieved'] for q in other[(r['seed'],r['profile'])]['questions']])
    differences.append(a-b)
   paired[ablation]={'streams':len(differences),'mean_recall_difference':mean(differences),
                     'cognitive_better':sum(d>1e-12 for d in differences),'tie':sum(abs(d)<=1e-12 for d in differences),'cognitive_worse':sum(d< -1e-12 for d in differences)}
  out[str(budget)]={'policies':grouped,'profiles':profiles,'paired_ablation':paired}
 path=ROOT/'reports/final_validation_summary.json';path.write_text(json.dumps({'config':source['config'],'budgets':out},indent=2)+'\n');print(path)
if __name__=='__main__':main()
