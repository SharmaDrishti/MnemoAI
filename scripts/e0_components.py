"""Development-only shared-evidence components and residual session/content overlaps."""
from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_pilot import content

def main():
 split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());ids=split['development'];wanted=set(ids);raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=split['source_sha256']:raise ValueError('Dataset mismatch')
 data={r['question_id']:r for r in json.loads(raw) if r['question_id'] in wanted};del raw
 parent={q:q for q in ids}
 def root(q):
  if parent[q]!=q:parent[q]=root(parent[q])
  return parent[q]
 def union(a,b):
  a,b=root(a),root(b)
  if a!=b:parent[b]=a
 gold_owners=defaultdict(list)
 for q in ids:
  for sid in data[q]['answer_session_ids']:gold_owners[sid].append(q)
 for values in gold_owners.values():
  for q in values[1:]:union(values[0],q)
 comp={q:root(q) for q in ids};sizes=Counter(comp.values());sid_components=defaultdict(set);hash_components=defaultdict(set);roles=defaultdict(lambda:defaultdict(set))
 for q in ids:
  r=data[q];gold=set(r['answer_session_ids'])
  for sid,turns in zip(r['haystack_session_ids'],r['haystack_sessions']):
   sid_components[sid].add(comp[q]);roles[sid]['evidence' if sid in gold else 'background'].add(comp[q]);hash_components[hashlib.sha256(content(turns).encode()).hexdigest()].add(comp[q])
 out={'scope':'development only; no held-out evidence or histories','questions':len(ids),'evidence_components':len(sizes),'component_size_counts':dict(sorted(Counter(sizes.values()).items())),'largest_component':max(sizes.values()),
      'session_ids_shared_across_components':sum(len(v)>1 for v in sid_components.values()),'exact_content_hashes_shared_across_components':sum(len(v)>1 for v in hash_components.values()),
      'session_ids_evidence_in_one_component_background_in_another':sum(any(a!=b for a in v['evidence'] for b in v['background']) for v in roles.values()),
      'limitation':'Components avoid only exact shared evidence IDs, not same facts or any overlap with held-out.'}
 (ROOT/'reports/e0_components.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
