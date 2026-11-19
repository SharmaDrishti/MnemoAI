"""Estimate logical metadata on the first development history, without model inference.

Uses unique fixed-size placeholder vectors per distinct payload solely to reconstruct
metadata. All text/span content is real. Actual measured embedding and physical
file sizes come from the experiment, not from this diagnostic store.
"""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.stage_a_units import make_units
from mnemoai.stage_a_compact import CompactStore
from run_pilot import parse_date

def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes()
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text())
 if hashlib.sha256(raw).hexdigest()!=split['source_sha256']:raise ValueError('Checksum mismatch')
 qid=split['development'][60]
 record=next(x for x in json.loads(raw) if x['question_id']==qid);del raw
 groups=sorted(enumerate(zip(record['haystack_dates'],record['haystack_session_ids'],record['haystack_sessions'])),key=lambda x:(parse_date(x[1][0]),x[0]));out={}
 for mode in ('session','turn','pair','passage'):
  payload_ids={};store=CompactStore();seq=0
  target_span_bytes=context_span_bytes=legacy_target_bytes=legacy_payload_bytes=0
  unique_context=set()
  for occurrence,(_,(date,sid,turns)) in enumerate(groups):
   if parse_date(date)>parse_date(record['question_date']):continue
   for unit in make_units(qid,sid,occurrence,date,turns,mode):
    legacy_target_bytes+=len(unit.target_text.encode('utf-8'))
    legacy_payload_bytes+=len(unit.payload.encode('utf-8'))
    for span in unit.spans:
     text=turns[span.turn_index]['content'][span.start:span.end]
     if span.relation=='target':target_span_bytes+=len(text.encode('utf-8'))
     else:context_span_bytes+=len(text.encode('utf-8'));unique_context.add(text)
    if unit.payload not in payload_ids:payload_ids[unit.payload]=len(payload_ids)+1
    store.add(seq,unit,[[float(payload_ids[unit.payload]),0.0]],turns);seq+=1
  size=store.sizes()
  out[mode]={'unit_count':size['unit_count'],'unique_payload_count':len(payload_ids),'metadata_logical_estimate_bytes':size['metadata_logical_estimate_bytes'],
             'legacy_target_bytes':legacy_target_bytes,'legacy_payload_bytes':legacy_payload_bytes,
             'target_span_occurrence_bytes':target_span_bytes,'context_span_occurrence_bytes':context_span_bytes,
             'context_exact_unique_bytes':sum(len(text.encode('utf-8')) for text in unique_context),
             'unique_target_only_bytes':size['unique_target_only_bytes'],'unique_context_only_bytes':size['unique_context_only_bytes'],'unique_shared_text_bytes':size['unique_shared_text_bytes']}
  store.close()
 path=ROOT/'reports/stage_a_correction_metadata.json';path.write_text(json.dumps({'question_id':qid,'method':'Actual spans and metadata; placeholder vectors only for distinct embedding-key counts; 8-byte integer estimate. Physical storage and model vector bytes come from benchmark.', 'representations':out},indent=2)+'\n');print(path)
if __name__=='__main__':main()
