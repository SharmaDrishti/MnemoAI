"""Test whether following a confirmed link lower in search results restores the current note."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import combined_memory as combined
from combined_memory import (
    BUDGETS, CachedEncoder, SessionStore, fixtures, mechanisms, options_for, search_one, seed,
)
from linked_memory_recall import LinkedRanking
from mnemoai.stage_a_correction import _unit_scores, retrieve

MODES = ('previous', 'candidate')


class ReplacementCoverage(LinkedRanking):
    """Give one missing replacement the search position earned by its prior note."""

    def include_active_replacement(self, outcome, sequences, query, vector):
        results = outcome['results']
        ranked_ids = {}
        for index, item in enumerate(results):
            ranked_ids.setdefault(item['row']['memory_id'], index)
        slots = self.replacement_slots(ranked_ids, sequences)
        if not slots:
            return
        index, replacement = min(slots)
        active = self.engine._rows(status='active', ids=[replacement])
        windows, _, _ = retrieve(active, query, vector, limit=1)
        if not windows:
            return
        previous = results[index]
        replacement_window = windows[0]
        output_bytes = outcome['output_bytes'] - len(previous['text'].encode('utf-8'))
        output_bytes += len(replacement_window['text'].encode('utf-8'))
        if output_bytes > 8_000:
            return

        # The older note can carry stronger clues about the topic than its
        # replacement text. Require a clear best match before moving its slot.
        scores = _unit_scores([item['row'] for item in results], vector)
        is_best = scores[index] >= self.engine.config.fallback_threshold and all(
            scores[index] > other or item['row']['memory_id'] == previous['row']['memory_id']
            for item, other in zip(results, scores, strict=True)
        )
        results[index] = replacement_window
        if is_best and index:
            results.insert(0, results.pop(index))
        outcome['output_bytes'] = output_bytes

    def replacement_slots(self, ranked_ids, sequences):
        placeholders = ','.join('?' for _ in ranked_ids)
        matches = self.engine.db.execute(f'''
            SELECT u.memory_id, u.seq, json_extract(m.metadata, '$.replaces_memory_id')
            FROM api_metadata m JOIN units u USING(memory_id)
            JOIN nodes n ON n.node_id=u.memory_id AND n.is_session=1
            WHERE n.status='active' AND json_extract(m.metadata, '$.replaces_memory_id') IN ({placeholders})
        ''', tuple(ranked_ids))
        by_previous = {}
        for identity, sequence, previous in matches:
            if sequence > sequences[previous]:
                by_previous.setdefault(previous, []).append(identity)
        return [(ranked_ids[previous], ids[0]) for previous, ids in by_previous.items()
                if len(ids) == 1 and ids[0] not in ranked_ids]


FRESH_CASES = (
    ('Remember: the greenhouse heater takes a ceramic fuse.',
     'The propagation trays were stored under bench two.',
     'We moved all propagation trays into the side shed cabinet.',
     'The spring seedlings arrive on Monday.',
     'What type of fuse fits the greenhouse heater?', 'Where should I get a seed tray?',
     'Where did we originally keep the propagation trays?', 'When do the seedlings arrive?'),
    ('Keep this on file: my trolley uses a 15 mm axle.',
     'We collected catering supplies at the back office.',
     'The pickup point for catering supplies moved to the covered loading bay.',
     'The tea urn is next to the sink.',
     'Which diameter wheel spindle does the trolley take?', 'Where should I pick up the supplies?',
     'Where did we collect catering supplies before the change?', 'Where is the tea urn?'),
    ('Please remember my easel fits a canvas up to 70 centimetres.',
     'The watercolor class was assigned to Harbor Room.',
     'The watercolor class was reassigned to the glass studio.',
     'My sketchbook is in a blue bag.',
     'How large a painting board fits on my stand?', 'Where do I go for watercolor?',
     'Which room was originally assigned to watercolor?', 'Which bag holds my sketchbook?'),
    ('Save this: the conference recorder takes microSD cards.',
     'Anika used to run the late volunteer shift.',
     'Mateo is now responsible for the late volunteer shift.',
     'The volunteer sign-in sheet is on a clipboard.',
     'Which type of memory card fits the audio recorder?', 'Who should I ask about the late shift?',
     'Who used to run the late volunteer shift?', 'What holds the volunteer sign-in sheet?'),
    ('Remember: my laminator needs a three-mil pouch.',
     'The badge printer queue was Desk-West.',
     'The badge printer has moved to the queue named Entry-Print.',
     'Pickup for new badges runs from 10 to 12.',
     'What thickness sleeve can I put through my laminator?', 'Which printer queue should I use?',
     'What was the queue before we moved the printer?', 'When can I pick up a new badge?'),
    ('For future paint mixes, remember that my workshop uses neutral base.',
     'The painting supplies were previously stored in the tall green cabinet.',
     'Painting supplies now belong in the gray drawers by reception.',
     'The masking tape is on the folding table.',
     'What base should I use for the paint?', 'Where can I get painting supplies before I go?',
     'Where were the supplies previously stored?', 'Where is the masking tape?'),
)


def cases_for(dataset):
    return combined.CASES if dataset == 'previous_cases' else FRESH_CASES


def classify(status, hits, expected):
    if status is None:
        return 'removed'
    if expected not in hits:
        return 'retained_outside_top_five'
    return 'first' if hits[0] == expected else 'in_top_five_below_first'


def check_saved(directory, records, dataset):
    store = SessionStore(directory)
    options = options_for(CachedEncoder())
    scores = {mode: [] for mode in MODES}
    for index, (record, (_, questions)) in enumerate(zip(records, fixtures(cases_for(dataset)), strict=True)):
        order = MODES if index % 2 == 0 else MODES[::-1]
        for mode in order:
            ranking = ReplacementCoverage if mode == 'candidate' else LinkedRanking
            with patch.object(combined, 'LinkedRanking', ranking), mechanisms('combined'):
                for category, query, expected in questions:
                    result, _ = search_one(store, record['scope'], options, query)
                    hits = [item.metadata['source'] for item in result.results]
                    if any(not item.source_spans for item in result.results):
                        raise AssertionError('The reopened result lost its original source')
                    outcome = classify(record['kept'].get(expected), hits, expected)
                    scores[mode].append({'category': category, 'outcome': outcome})
    return scores


def summarize(scores):
    summaries = {}
    for mode, rows in scores.items():
        summary = {}
        for row in rows:
            counts = summary.setdefault(row['category'], {})
            key = row['outcome']
            counts[key] = counts.get(key, 0) + 1
        summaries[mode] = summary
    return summaries


def independent_check(directory, dataset, records):
    process = subprocess.run([sys.executable, __file__, '--worker', dataset, '--directory', str(directory)],
                             input=json.dumps(records), capture_output=True, text=True, timeout=120)
    if process.returncode:
        raise RuntimeError(process.stderr)
    return json.loads(process.stdout)


def evaluate(directory, dataset, budget, encoder):
    with patch.object(combined, 'fixtures', lambda: fixtures(cases_for(dataset))):
        records = seed(directory, 'combined', budget, encoder)
    observed = independent_check(directory, dataset, records)
    if any(
        previous['outcome'] != candidate['outcome']
        for previous, candidate in zip(observed['previous'], observed['candidate'], strict=True)
        if previous['category'] == 'historical'
    ):
        raise AssertionError('Searching for a historical note changed')
    return summarize(observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--worker', choices=('previous_cases', 'fresh_cases'), help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(check_saved(args.directory, json.load(sys.stdin), args.worker)))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    combined.verify_frozen()
    encoder = CachedEncoder()
    runs = {}
    with TemporaryDirectory(prefix='mnemo-current-recall-') as root:
        for dataset in ('previous_cases', 'fresh_cases'):
            runs[dataset] = {}
            for budget in BUDGETS:
                directory = Path(root) / f'{dataset}-{budget}'
                runs[dataset][budget] = evaluate(directory, dataset, budget, encoder)
                print(f'{dataset}, {budget // 1024} KiB: compared both rankings', flush=True)
    with args.output.open('x') as output:
        json.dump({'encoder': encoder.identity, 'runs': runs}, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
