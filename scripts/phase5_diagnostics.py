"""Retrospective development-only analysis; labels never enter the store."""
import hashlib,json,statistics,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.clock import SimulationClock
from mnemoai.embeddings import SentenceTransformerEmbedder
from phase4_benchmark import Cache,SPACE
from run_pilot import content,parse_date


def summary(xs):
 return {'n':len(xs),'mean':statistics.mean(xs),'median':statistics.median(xs)} if xs else {'n':0}

def main():
 raw=(ROOT/'data/raw/longmemeval_s_cleaned.json').read_bytes();split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());assert hashlib.sha256(raw).hexdigest()==split['source_sha256']
 selected=set(split['development'][:50]);data=[r for r in json.loads(raw) if r['question_id'] in selected];del raw
 cache=Cache(SentenceTransformerEmbedder(local_files_only=True));features=[];evictions=[]
 for item in data:
  cutoff=parse_date(item['question_date']);rows=sorted([(parse_date(d),sid,content(s)) for d,sid,s in zip(item['haystack_dates'],item['haystack_session_ids'],item['haystack_sessions']) if parse_date(d)<=cutoff],key=lambda x:x[0]);clock=SimulationClock(rows[0][0]);snapshots=[]
  with tempfile.TemporaryDirectory() as tmp:
   with AdaptiveMemoryStore(tmp+'/x',cache,AdaptiveConfig(20,ingestion_boost=.1),clock,embedding_space=SPACE) as store:
    for date,sid,text in rows:
     clock.advance(date-clock.now());before=store.list_memories();new=store.add(text,salience=min(len(text.split())/2000,1),source_id=sid);after={m.id for m in store.list_memories()}
     removed=[m for m in before if m.id not in after];snapshots.extend([{'source_id':m.source_id,'age_days':(date-m.created_at).total_seconds()/86400,'length_words':len(m.text.split()),'chunks':len(cache.embed_chunks(m.text)),'importance':store.config.importance(m.salience,0),'strength':m.retention,'oldest_would_evict':m.id==min(before,key=lambda z:(z.created_at,z.id)).id} for m in removed])
    retained=store.list_memories();end=clock.now(); survivors=[{'source_id':m.source_id,'age_days':(end-m.created_at).total_seconds()/86400,'length_words':len(m.text.split()),'chunks':len(cache.embed_chunks(m.text)),'importance':store.config.importance(m.salience,0),'strength':m.retention} for m in retained]
  # Gold is accessed only after all ingestion and eviction decisions are finished.
  evidence=set(item['answer_session_ids'])
  for status,items in [('evicted',snapshots),('retained',survivors)]:
   for f in items:f.update(question_id=item['question_id'],status=status,is_evidence=f['source_id'] in evidence);features.append(f)
  evictions.extend(snapshots)
  print(item['question_id'],flush=True)
 out={'dataset_sha256':split['source_sha256'],'scope':'first 50 development questions only; labels used post hoc; not held-out', 'new_memory_initial_strength':1.0,
      'groups':{},'within_adaptive_fifo_same':sum(r['oldest_would_evict'] for r in evictions),'evictions':len(evictions),'records':features}
 for status in ('evicted','retained'):
  for label in (True,False):
   group=[x for x in features if x['status']==status and x['is_evidence']==label]
   out['groups'][status+'_'+('evidence' if label else 'other')]={key:summary([x[key] for x in group]) for key in ('length_words','chunks','age_days','importance','strength')}
 (ROOT/'data/results/phase5_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n'); summary_out={k:v for k,v in out.items() if k!='records'};(ROOT/'reports/phase5_diagnostics_summary.json').write_text(json.dumps(summary_out,indent=2)+'\n');print(json.dumps(summary_out,indent=2))
if __name__=='__main__':main()
