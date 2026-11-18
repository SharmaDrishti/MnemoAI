"""Investigate adaptive decisions on pilot histories only; never use gold labels."""
import json,sys,statistics,hashlib,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.adaptive import AdaptiveConfig,AdaptiveMemoryStore
from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.clock import SimulationClock
from run_pilot import content,parse_date
from chunked_benchmark import Cache,SPACE

def main():
 data={r['question_id']:r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text())}; split=json.loads((ROOT/'data/splits/longmemeval_s_seed2027.json').read_text());cache=Cache(SentenceTransformerEmbedder(local_files_only=True)); records=[];scores=[];rates=[]
 for qid in split['pilot']:
  r=data[qid];cutoff=parse_date(r['question_date']);rows=sorted([(parse_date(d),sid,content(s)) for d,sid,s in zip(r['haystack_dates'],r['haystack_session_ids'],r['haystack_sessions']) if parse_date(d)<=cutoff],key=lambda x:x[0]);clock=SimulationClock(rows[0][0]);cfg=AdaptiveConfig(20)
  with tempfile.TemporaryDirectory() as tmp:
   with AdaptiveMemoryStore(tmp+'/db',cache,cfg,clock,embedding_space=SPACE) as store:
    for date,sid,text in rows:
     clock.advance(date-clock.now());before=store.list_memories(); state={m.id:m for m in before}
     for m in before:
      importance=store.importance(m.id);scores.append(importance);rates.append(cfg.min_rate_per_day+(cfg.max_rate_per_day-cfg.min_rate_per_day)*(1-importance))
     new=store.add(text,salience=min(len(text.split())/2000,1),source_id=sid);after={m.id for m in store.list_memories()}
     evicted=[m for m in before if m.id not in after]
     if evicted:
      victim=evicted[0];oldest=min(before,key=lambda m:(m.created_at,m.id));records.append({'question_id':qid,'victim_id':victim.source_id,'victim_strength':victim.retention,'victim_salience':victim.salience,'victim_importance':cfg.importance(victim.salience,0),'victim_rate':cfg.min_rate_per_day+(cfg.max_rate_per_day-cfg.min_rate_per_day)*(1-cfg.importance(victim.salience,0)),'fifo_same':victim.id==oldest.id})
 out={'n_observations':len(scores),'importance_min':min(scores),'importance_median':statistics.median(scores),'importance_max':max(scores),'rate_min':min(rates),'rate_median':statistics.median(rates),'rate_max':max(rates),'eviction_count':len(records),'same_as_fifo':sum(r['fifo_same'] for r in records),'decisions':records,'note':'Scores sampled before insertion, no recall events; importance depends only on word-count salience. FIFO comparison is within adaptive state, not full independent FIFO trajectory.'};(ROOT/'reports/phase4_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='decisions'})
if __name__=='__main__':main()
