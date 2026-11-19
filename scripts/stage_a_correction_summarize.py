"""Summarize completed Stage A correction conditions without reading the dataset."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def mean(values):
    values=[v for v in values if v is not None]
    return round(statistics.mean(values),6) if values else None

def main():
    samples=sys.argv[1:] or ['original','extension']
    output={}
    for sample in samples:
        path=ROOT/f'data/results/stage_a_correction_{sample}.jsonl'
        if not path.exists():continue
        grouped=defaultdict(list)
        by_question=defaultdict(list)
        for line in path.read_text().splitlines():
            row=json.loads(line);by_question[row['question_id']].append(row)
        expected={(mode,policy,budget) for mode in ('session','turn','pair','passage')
                  for policy,budget in (('fifo',1000000),('fifo',2000000),('length',1000000),('length',2000000),('fifo',None))}
        complete=[]
        for question_id,rows in by_question.items():
            conditions={(r['mode'],r['policy'],r['budget']) for r in rows}
            if len(rows)==len(expected) and conditions==expected:complete.append(question_id)
        for question_id in complete:
            for row in by_question[question_id]:
                grouped[(row['mode'],row['policy'],str(row['budget']))].append(row)
        stats=[]
        timing_path=ROOT/f'data/results/stage_a_correction_timing_{sample.removeprefix("binary_")}.jsonl'
        timing=defaultdict(list)
        if timing_path.exists():
            for line in timing_path.read_text().splitlines():
                item=json.loads(line);timing[(item['mode'],item['policy'],str(item['budget']))].append(item)
        for (mode,policy,budget),rows in sorted(grouped.items()):
            obj={'mode':mode,'policy':policy,'budget':None if budget=='None' else int(budget),'question_count':len(rows),'session_eligible_count':sum(r['eligible_session'] for r in rows),'turn_eligible_count':sum(r['eligible_turn'] for r in rows)}
            for name in ('session_retention','session_retrieval','literal_answer_retained','literal_answer_retrieved','session_mrr5','session_ndcg5','sqlite_file_bytes','embedding_bytes','unique_target_only_bytes','unique_context_only_bytes','unique_shared_text_bytes','ingestion_seconds','retrieval_seconds','output_bytes','candidate_windows','unit_count'):
                obj[name]=mean([r.get(name) for r in rows])
            for kind in ('retained','retrieved'):
                for measure in ('strict','normalized','partial'):
                    obj[f'{kind}_{measure}']=mean([r[f'{kind}_turn_coverage'][measure] if r[f'{kind}_turn_coverage'] else None for r in rows])
            measured=timing[(mode,policy,budget)]
            obj['timing_replay_count']=len(measured)
            obj['replay_load_reconstruct_seconds']=mean([r['load_reconstruct_seconds'] for r in measured])
            obj['replay_total_seconds']=mean([r['total_seconds'] for r in measured])
            obj['timing_retained_id_mismatches']=sum(not r['retained_ids_match'] for r in measured)
            obj['timing_returned_window_mismatches']=sum(not r['returned_windows_match'] for r in measured)
            stats.append(obj)
        output[sample]=stats
        output[sample+'_completion']={'complete_question_ids':complete,'complete_histories':len(complete),
                                      'excluded_incomplete_question_ids':[qid for qid in by_question if qid not in complete]}
    out=ROOT/'reports/stage_a_correction_summary.json';out.write_text(json.dumps(output,indent=2)+'\n');print(out)
if __name__=='__main__':main()
