"""Measure actual cached chunk counts on the frozen E0 50-question sample."""
import json,sqlite3,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from phase4_benchmark import hashkey
from run_pilot import content

def main():
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());ids=set(split['development'][:50]);records=[r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text()) if r['question_id'] in ids];db=sqlite3.connect(ROOT/'data/cache/chunked-v1.sqlite');out={'evidence':[],'background':[]};missing={'evidence':0,'background':0}
 for r in records:
  if r['question_id'].endswith('_abs'):continue
  gold=set(r['answer_session_ids'])
  for sid,session in zip(r['haystack_session_ids'],r['haystack_sessions']):
   row=db.execute('SELECT vectors FROM vectors WHERE key=?',(hashkey(content(session).strip()),)).fetchone()
   category='evidence' if sid in gold else 'background'
   if row is None:missing[category]+=1;continue
   out[category].append(len(json.loads(row[0])))
 summary={'scope':'first 50 development questions; non-abstention session occurrences; cached model chunks only','missing_session_occurrences':missing,'groups':{k:{'n':len(v),'mean':statistics.mean(v) if v else None,'median':statistics.median(v) if v else None} for k,v in out.items()}}
 (ROOT/'reports/e0_actual_chunks.json').write_text(json.dumps(summary,indent=2)+'\n');db.close();print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
