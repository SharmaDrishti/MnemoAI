"""Single local warm-cache timing; not a performance benchmark."""
import json,time
from pathlib import Path
from mnemoai import MnemoCore
ROOT=Path(__file__).resolve().parents[1]
t=time.perf_counter();memory=MnemoCore(local_files_only=True);init=time.perf_counter()-t
t=time.perf_counter();memory.add('I prefer mango tea.');ingest=time.perf_counter()-t
t=time.perf_counter();out=memory.search('Which drink do I like?');query=time.perf_counter()-t
result={'model_initialization_seconds':init,'add_seconds':ingest,'search_with_query_embedding_seconds':query,
        'result_count':len(out.results),'sqlite_bytes':memory.stats()['total_sqlite_bytes'],
        'conditions':'Apple Silicon CPU; cached model; one single-run fictional memory; no network; process already started'}
memory.close();path=ROOT/'reports/release_costs.json';path.write_text(json.dumps(result,indent=2)+'\n');print(result)
