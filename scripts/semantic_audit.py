"""Nearest-neighbor cosine statistics for pilot sessions using cached original embeddings."""
import json, sqlite3, sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts'))
from run_pilot import content,key,MODEL
split=json.loads((root/'data/splits/longmemeval_s_seed2027.json').read_text());ids=set(split['pilot'])
data=json.loads((root/'data/raw/longmemeval_s_cleaned.json').read_text()); db=sqlite3.connect(root/'data/cache/embeddings.sqlite'); nearest=[]; count=0
for item in data:
    if item['question_id'] not in ids: continue
    vectors=[]
    for session in item['haystack_sessions']:
        row=db.execute('SELECT vector FROM vectors WHERE model=? AND key=?',(MODEL,key(content(session)))).fetchone()
        if row: vectors.append(json.loads(row[0]))
    matrix=np.array(vectors); matrix/=np.linalg.norm(matrix,axis=1,keepdims=True); sim=matrix@matrix.T;np.fill_diagonal(sim,-1)
    nearest.extend(sim.max(axis=1).tolist());count+=1
out={'histories':count,'sessions':len(nearest),'median_nearest_cosine':float(np.median(nearest)),'p90_nearest_cosine':float(np.percentile(nearest,90)),'fraction_nearest_cosine_ge_0_9':float(np.mean(np.array(nearest)>=.9)),'limitation':'Cached unchunked model embeddings truncate long sessions; this is not semantic equivalence or a leakage count.'}
(root/'reports/semantic_redundancy.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
