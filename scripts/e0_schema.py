"""Development-only schema/label audit; held-out record contents are never inspected."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_pilot import parse_date

def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 if hashlib.sha256(raw).hexdigest()!=split['source_sha256']:raise ValueError('Dataset mismatch')
 ids=set(split['development']);dev=[r for r in json.loads(raw) if r['question_id'] in ids];del raw
 fields=Counter();turnkeys=Counter();flags=Counter();roles=Counter();answer_types=Counter();source=Counter();counts=Counter();future=[];mismatch=[]
 for r in dev:
  fields.update(r.keys());answer_types[type(r['answer']).__name__]+=1;gold=set(r['answer_session_ids']);qtime=parse_date(r['question_date']);seen=set();flagged=set();future_ids=[]
  for date,sid,turns in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']):
   prefix = next((p for p in ('answer','sharegpt','ultrachat') if sid.startswith(p+'_')), 'other')
   source[('evidence' if sid in gold else 'background',prefix)]+=1
   if sid in gold:seen.add(sid)
   if sid in gold and parse_date(date)>qtime:future_ids.append(sid)
   for t in turns:
    turnkeys.update(t.keys());roles[t.get('role')]+=1
    if 'has_answer' in t:
     flags[repr(t['has_answer'])]+=1
     if t['has_answer'] is True:flagged.add(sid)
  if future_ids:future.append({'question_id':r['question_id'],'question_type':r['question_type'],'future_evidence_sessions':len(future_ids),'abstention':r['question_id'].endswith('_abs')})
  if seen!=gold or flagged!=gold:mismatch.append({'question_id':r['question_id'],'missing_session_id':len(gold-seen),'session_without_flag':len(gold-flagged),'flag_without_session_label':len(flagged-gold),'abstention':r['question_id'].endswith('_abs')})
  counts['unaligned']+=int(not(len(r['haystack_dates'])==len(r['haystack_session_ids'])==len(r['haystack_sessions'])))
  parsed=[parse_date(d) for d in r['haystack_dates']]
  counts['nonchronological_histories']+=int(parsed!=sorted(parsed))
  counts['nonabstention_without_true_turn_label']+=int(not flagged and not r['question_id'].endswith('_abs'))
  counts['questions_with_duplicate_session_id']+=int(len(r['haystack_session_ids'])!=len(set(r['haystack_session_ids'])))
  counts['abstention']+=r['question_id'].endswith('_abs')
  counts['session_with_answer_id']+=len(gold)
  counts['question_future_evidence']+=bool(future_ids)
  counts['question_future_nonabstention']+=bool(future_ids) and not r['question_id'].endswith('_abs')
  counts['flagged_sessions']+=len(flagged)
 out={'sha256':split['source_sha256'],'scope':'development only','development_questions':len(dev),'top_level_field_occurrences':dict(fields),'turn_field_occurrences':dict(turnkeys),'has_answer_values_when_present':dict(flags),'speaker_roles':dict(roles),'reference_answer_types':dict(answer_types),'counts':dict(counts),'source_prefix_counts':{f'{k[0]}:{k[1]}':v for k,v in source.items()},'future_evidence_cases':future,'label_mismatch_cases':mismatch,'timestamp_format':'YYYY/MM/DD (weekday) HH:MM; no timezone in data'}
 (ROOT/'data/results/e0_schema.json').write_text(json.dumps(out,indent=2)+'\n');(ROOT/'reports/e0_schema_summary.json').write_text(json.dumps({k:v for k,v in out.items() if k not in ('future_evidence_cases','label_mismatch_cases')},indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('future_evidence_cases','label_mismatch_cases')},indent=2))
 print('mismatch cases',len(mismatch),'future cases',len(future))
if __name__=='__main__':main()
