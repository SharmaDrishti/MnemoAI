"""Aggregate the completed Stage A run; keep source-linked per-case data separate."""
import hashlib,json,statistics,platform,importlib.metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def mean_valid(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return statistics.mean(values) if values else None


def main():
    data=json.loads((ROOT/'data/results/stage_a_experiment.json').read_text());out={'dataset_sha256':data['dataset_sha256'],'config':data['config'],'preprocessing':data['preprocessing'],
        'reproducibility':{'python':platform.python_version(),'numpy':importlib.metadata.version('numpy'),
                           'peak_process_rss_platform_units':data['peak_process_rss_platform_units'],
                           'experiment_sha256':hashlib.sha256((ROOT/'scripts/stage_a_experiment.py').read_bytes()).hexdigest(),
                           'units_sha256':hashlib.sha256((ROOT/'src/mnemoai/stage_a_units.py').read_bytes()).hexdigest(),
                           'store_sha256':hashlib.sha256((ROOT/'src/mnemoai/stage_a_store.py').read_bytes()).hexdigest()},'conditions':{}}
    groups=sorted({(r['mode'],r['policy'],r['budget'] if r['budget'] is not None else -1) for r in data['results']})
    for mode,policy,budget in groups:
        cap=None if budget==-1 else budget
        rows=[r for r in data['results'] if (r['mode'],r['policy'],r['budget'])==(mode,policy,cap)]
        key=f'{mode}|{policy}|{cap if cap is not None else "full"}'
        obj={'questions':len(rows),'session_evidence_eligible':sum(r['eligible_session'] for r in rows),
             'turn_evidence_eligible':sum(r['eligible_turn'] for r in rows)}
        for field in ('session_retention','session_retrieval','marked_turn_retention','marked_turn_retrieval',
                      'literal_answer_retained','literal_answer_retrieved','session_mrr5','session_ndcg5',
                      'input_units','unit_count','evictions','stored_text_bytes','embedding_json_bytes',
                      'metadata_json_bytes','sqlite_file_bytes','ingestion_seconds','query_embedding_seconds',
                      'retrieval_ranking_seconds','output_bytes','oversized_units_skipped'):
            obj[field]=mean_valid(rows,field)
        obj['sqlite_other_bytes']=obj['sqlite_file_bytes']-obj['stored_text_bytes']-obj['embedding_json_bytes']-obj['metadata_json_bytes']
        out['conditions'][key]=obj
    (ROOT/'reports/stage_a_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Saved',len(groups),'conditions')
if __name__=='__main__':main()
