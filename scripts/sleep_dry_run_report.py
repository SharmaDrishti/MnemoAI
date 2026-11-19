"""Recreate and save source-linked sleep proposals without changing original data."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mnemoai.granularity import units
from mnemoai.sleep import SleepSource,propose
from mnemoai.embeddings import SentenceTransformerEmbedder
from phase4_benchmark import Cache


def main():
 study=json.loads((ROOT/'data/results/granularity_experiment.json').read_text());case=study['sleep_dry_run']['question_id'];allowed={u['unit_id'] for u in study['unit_provenance'][case+'|fifo_turn']}
 data=next(r for r in json.loads((ROOT/'data/raw/longmemeval_s_cleaned.json').read_text()) if r['question_id']==case)
 cache=Cache(SentenceTransformerEmbedder(local_files_only=True));sources=[]
 for date,sid,turns in zip(data['haystack_dates'],data['haystack_session_ids'],data['haystack_sessions']):
  for unit in units(sid,date,turns,'turn'):
   if unit.unit_id in allowed:
    vectors=cache.embed_chunks(unit.text.strip());centroid=tuple(np.asarray(vectors).mean(axis=0).tolist())
    sources.append(SleepSource(unit.unit_id,unit.text,centroid,{'spans':[vars(span) for span in unit.spans]}))
 # Source input order must match retained chronological order.
 order={u['unit_id']:i for i,u in enumerate(study['unit_provenance'][case+'|fifo_turn'])};sources.sort(key=lambda s:order[s.source_id])
 proposals=propose(sources,.95);output={'source_question_id':case,'method':'non-mutating dry run; retrieval may access representatives only', 'proposals':proposals}
 (ROOT/'data/results/sleep_proposals.json').write_text(json.dumps(output,indent=2)+'\n');cache.db.close();print('Saved',len(proposals),'source-linked proposals')
if __name__=='__main__':main()
