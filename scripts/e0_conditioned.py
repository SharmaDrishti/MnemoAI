"""Re-express saved E0 outcomes using chronologically available evidence only.

This is post-processing of existing per-question results; it runs no policies
and does not load the original dataset or any held-out question.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def condition(row):
    """Partition available evidence; return None when the denominator is zero."""
    available = row['gold_count'] - row['cutoff_gold']
    if available <= 0:
        return None
    retained = row['retained_gold']
    retrieved = row['retrieved_gold']
    if not 0 <= retrieved <= retained <= available:
        raise ValueError('Saved evidence counts are inconsistent')
    return {'available_gold': available,
            'evicted': (available - retained) / available,
            'retained_not_top5': (retained - retrieved) / available,
            'retrieved': retrieved / available}


def main():
    data = json.loads((ROOT / 'data/results/e0_full.json').read_text())
    rows = [r for r in data['per_question'] if r['eligible'] and r['aggregation'] == 'max']
    per_question = []
    for row in rows:
        per_question.append({'question_id': row['question_id'], 'condition': row['condition'],
                             'gold_count': row['gold_count'], 'cutoff_gold': row['cutoff_gold'],
                             'all_gold_loss': row['loss'], 'available_only': condition(row)})
    summary = {}
    for policy in sorted({r['condition'] for r in per_question}):
        all_rows = [r for r in per_question if r['condition'] == policy]
        available = [r['available_only'] for r in all_rows if r['available_only'] is not None]
        summary[policy] = {'eligible_questions_all_gold': len(all_rows),
                           'questions_with_available_gold': len(available),
                           'excluded_zero_available': len(all_rows) - len(available),
                           'all_gold': {key: statistics.mean(r['all_gold_loss'][key] for r in all_rows)
                                        for key in ('cutoff', 'evicted', 'retained_not_top5', 'retrieved')},
                           'available_only': {key: statistics.mean(r[key] for r in available)
                                              for key in ('evicted', 'retained_not_top5', 'retrieved')}}
    output = {'dataset_sha256': data['dataset_sha256'],
              'method': 'Macro-average question-level fractions; available denominator = gold_count - cutoff_gold. Zero-available questions are excluded only from the conditional view.',
              'summary': summary, 'per_question': per_question}
    (ROOT / 'data/results/e0_conditioned.json').write_text(json.dumps(output, indent=2) + '\n')
    (ROOT / 'reports/e0_conditioned_summary.json').write_text(json.dumps({k: v for k, v in output.items() if k != 'per_question'}, indent=2) + '\n')
    print(json.dumps(output['summary'], indent=2))


if __name__ == '__main__':
    main()
