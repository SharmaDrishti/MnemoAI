"""Evaluate the frozen combined prototype on twelve new fictional accounts."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import combined_memory as combined
from combined_memory import ACTIVE_BYTES, BUDGETS, FRAMES, MODES, CachedEncoder, MnemoCore, SessionStore
from current_memory_recall import ReplacementCoverage
from mnemoai.operations import BudgetError

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    'benchmarks/combined_memory.py': 'cbfdd32488c757a4dbf25360c14ff58ee57dc038439eb316980988b5b7699e5a',
    'benchmarks/current_memory_recall.py': 'a84d8595cb6f21da5638f1d54db4a3cac14332c8ffe548b7e38f88b019fc4690',
    'benchmarks/undo_page_delta.py': '11a50d5174b825d9be276394f75564cad8b00973fe64b6d6308a3256d536d3b6',
    'scripts/dormant_recall.py': '3607ef965982bf8dd3a309f604c4aced0844b6ac52bedc850b9ff483885bd7bf',
    'scripts/linked_memory_recall.py': '87e30ea2491aaf5a089dc65941910ce92091e1ab909c2e9ba65dcef505f4124c',
    'src/mnemoai/configuration.py': '22d797f47a0ba6b581885e9c7e0c085efaa9fc307ee45be2d82d8aee041ec5af',
    'src/mnemoai/session_codec.py': 'fb2aba010089fef1c2055b7a3c42e845cb58f26707088e82a7e116533d2dc1bc',
    'src/mnemoai/reversible.py': 'cddcb743b0294080067e113efe6cf2a3a664df9a5e2e750dc0f00d89ce865c2a',
}
SHARDS = (tuple(range(6)), tuple(range(6, 12)))
ORIGIN = datetime(2025, 5, 1, tzinfo=timezone.utc)

# Notes and app-supplied update operations are defined separately from the
# requests below. Marked audit notes are explicitly kept by each fictional app.
CHAINS = (
    ('In May the puppet theater collected tickets at Gate D.',
     'In June the theater updated ticket collection to the courtyard desk.',
     'As of August collect theater tickets at the side lobby.',
     'Where should I collect the puppet theater tickets?',
     'Where did we collect theater tickets in June?',
     'Where were the theater tickets originally collected?'),
    ('The May screen-print class stored ink in locker N5.',
     'In June the screen-print class moved its ink to the west cabinet.',
     'The class now stores all screen-print ink in the rolling cart.',
     'Where can I get ink for the printing class?',
     'Where was the printing ink stored in June?',
     'Where did we initially store the ink?'),
    ('In May the bike cooperative used pickup code NEST-8.',
     'In June the bike cooperative changed the pickup code to COVE-3.',
     'The bike cooperative changed its pickup code again to MINT-6.',
     'What code should I enter to collect my bicycle?',
     'What was the pickup code in June?',
     'What did we use before the first code change?'),
    ('May rehearsal check-in for the brass band was Room 29.',
     'The June brass band rehearsal check-in moved to the back office.',
     'For the August rehearsals the band checks in at the portable desk.',
     'Where should I report for brass band rehearsal?',
     'Where did we check in for the band rehearsals in June?',
     'Where did the brass band originally check in?'),
)

LOOKALIKES = (
    ('We used to pick up workshop aprons at the hall desk.',
     'We used to pick up workshop gloves at the atrium table.',
     'Apron pickup moved to the wardrobe rack.',
     'Glove pickup moved to the safety cage.',
     'Where can I get an apron before my workshop?', 'Where can I get a pair of gloves?',
     'Where did we originally pick up aprons?'),
    ('The east garden hose was originally stored at the tool shed.',
     'The west garden hose was originally stored under the stairs.',
     'Return the east garden hose to the trellis now.',
     'Return the west garden hose to the covered well now.',
     'Where should I put the hose for the east garden?', 'Where should I put the hose for the west garden?',
     'Where did we originally store the west garden hose?'),
    ('The percussion inventory went to the music office.',
     'The instrument repair forms went to the music office.',
     'Email the percussion inventory to the stage coordinator now.',
     'Send instrument repair forms to the repair desk now.',
     'Where should I submit the drum inventory?', 'Where should I submit the repair form for my drum?',
     'Where did we send repair forms before the change?'),
    ('Furniture donations were collected on Bay 3.',
     'Book donations were collected on Bay 5.',
     'Furniture donations moved to the freight platform.',
     'Book donations moved to the covered patio.',
     'Where should I drop off a donated desk?', 'Where should I leave donated novels?',
     'Where did we originally drop off book donations?'),
)

REVISITS = (
    ('I used a 12 mm socket on the old cabinet bolts.',
     'The cabinet has started wobbling again. I need to tighten its bolts.',
     'What size tool did I use for the old cabinet bolts?'),
    ('The backup projector remote takes two AAA cells.',
     'The regular projector failed and I had to bring out the backup.',
     'Which batteries should I get for the spare projector remote?'),
    ('The pattern I printed for the wool cap was size L.',
     'I want to make another wool cap from that same printed pattern.',
     'What size did I choose for the first wool hat?'),
    ('I stored the old plant labels in a tin behind the seed packets.',
     'The old plant labels will be useful for the next seed swap.',
     'Where did I put the labels from last planting season?'),
)

RECENT = (
    ('The table runner is drying on the railing.', 'Where is the table runner drying?'),
    ('I left the paper samples in a cardboard folder.', 'Where did I leave the paper samples?'),
    ('The spare cup holder is on the top rack.', 'Where is the spare cup holder?'),
    ('Signs for the bake sale are ready on Wednesday.', 'When are the bake sale signs ready?'),
    ('A spare stopwatch is in the gray pouch.', 'Where is the spare stopwatch?'),
    ('The new hand truck delivery is on Thursday.', 'When is the hand truck arriving?'),
    ('The meeting room seats twenty people.', 'How many people fit in the meeting room?'),
    ('The travel umbrella has a red handle.', 'What color is the travel umbrella handle?'),
    ('The hall keys should come back by noon.', 'When are the hall keys due?'),
    ('The noticeboard is inside the front vestibule.', 'Where is the noticeboard?'),
    ('Pick up name tags from the third shelf.', 'Where are the name tags?'),
    ('The workshop snacks are in a pink cooler.', 'Where are the workshop snacks?'),
)

PLACES = ('north stairs', 'records office', 'front veranda', 'service bay', 'ticket lobby', 'archive room')
TASKS = ('asked for a revised receipt', 'taped down a loose cable', 'filed the shift report',
         'checked the delivery docket', 'moved the spare folders', 'recounted the sealed cartons',
         'noted a missed appointment', 'checked the door hinges', 'collected a return package',
         'rescheduled the walkthrough', 'picked up the sign-in sheets')


@dataclass(frozen=True)
class Note:
    source: str
    text: str
    day: int
    marked: bool = False
    replaces: str | None = None


def fixture(index):
    if index < len(CHAINS):
        earliest, middle, newest, current, dated, original = CHAINS[index]
        notes = (Note('earliest', earliest, 0, True), Note('middle', middle, 38, True, 'earliest'),
                 Note('latest', newest, 93, replaces='middle'))
        questions = (('chain_current', current, 'latest'), ('chain_middle_date', dated, 'middle'),
                     ('chain_original', original, 'earliest'))
    elif index < len(CHAINS) + len(LOOKALIKES):
        old_a, old_b, new_a, new_b, query_a, query_b, past = LOOKALIKES[index - len(CHAINS)]
        notes = (Note('prior-a', old_a, 0, True), Note('prior-b', old_b, 1, True),
                 Note('updated-a', new_a, 92, replaces='prior-a'),
                 Note('updated-b', new_b, 93, replaces='prior-b'))
        historical = 'prior-a' if index == len(CHAINS) else 'prior-b'
        questions = (('lookalike_current', query_a, 'updated-a'), ('lookalike_current', query_b, 'updated-b'),
                     ('lookalike_historical', past, historical))
    else:
        original, reminder, query = REVISITS[index - len(CHAINS) - len(LOOKALIKES)]
        notes = (Note('ordinary-old', original, 0),
                 Note('marked-a', 'Please keep this: the emergency flashlight is in the wall cabinet.', 1, True),
                 Note('marked-b', 'Keep the handover checklist in the blue binder by the entrance.', 2, True),
                 Note('related-update', reminder, 93))
        questions = (('old_ordinary_revisited', query, 'ordinary-old'),)
    filler = (
        Note(f'log-{step}', f'For ticket {2300 + step}, someone {TASKS[(step * 3 + index) % len(TASKS)]} '
             f'near the {PLACES[(step + index) % len(PLACES)]}. The clerk logged the visit and filed a copy.',
             step + 4)
        for step in range(61)
    )
    lines = (*notes, *filler, Note('recent', RECENT[index][0], 94))
    return sorted(lines, key=lambda note: note.day), (*questions, ('recent_ordinary', RECENT[index][1], 'recent'))


def verify_frozen():
    for name, expected in FROZEN.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen benchmark or engine file changed: {name}')


def setup(directory, mode, budget, indices, encoder):
    store = SessionStore(directory)
    options = combined.options_for(encoder)
    records = []
    with patch.object(combined, 'LinkedRanking', ReplacementCoverage), combined.mechanisms(mode):
        for index in indices:
            notes, _ = fixture(index)
            with MnemoCore(**options, duplicate_policy='reuse', active_bytes=ACTIVE_BYTES,
                           total_bytes=budget, history_max_operations=FRAMES, history_bytes=6_400_000,
                           compact_dormant=mode != 'stock',
                           archive_policy='strength' if mode == 'combined' else 'fifo') as core:
                scope = store.create(core, name=f'Fictional account {index + 1}')
            identities = {}
            rejected = 0
            with store.open(scope, **options) as core:
                for note in notes:
                    metadata = {'source': note.source}
                    if note.replaces in identities:
                        metadata['replaces_memory_id'] = identities[note.replaces]
                    try:
                        identities[note.source] = core.add(note.text, metadata, importance=int(note.marked),
                                                         timestamp=ORIGIN + timedelta(days=note.day))
                    except BudgetError:
                        rejected += 1
                if core.history_status().undo_count != FRAMES or 'recent' not in identities:
                    raise AssertionError('Matched undo depth or recovery target is missing')
                kept = combined.inventory(core)
                records.append({'scope': scope, 'kept': kept, 'rejected': rejected,
                                'recovery_candidate': identities['recent']})
    saved = store.inventory()
    if any(row['live_sqlite_bytes'] > budget for row in saved['sessions']):
        raise AssertionError('Saved scope exceeded its live SQLite budget')
    return records, {key: saved[key] for key in ('registry_bytes', 'journal_bytes')}


def worker(stage, mode, jobs):
    verify_frozen()
    encoder = CachedEncoder()
    results = []
    with patch.object(combined, 'CachedEncoder', lambda: encoder), patch.object(
            combined, 'LinkedRanking', ReplacementCoverage):
        for job in jobs:
            directory = Path(job['directory'])
            if stage == 'score':
                with patch.object(combined, 'fixtures', lambda: (fixture(i) for i in job['indices'])):
                    results.append(combined.score_and_delete(directory, mode, job['records']))
            else:
                results.append(combined.recover(directory, mode, job['proof']))
    return results


def run_worker(mode, stage, jobs):
    process = subprocess.run([sys.executable, __file__, '--worker', stage, '--mode', mode],
                             input=json.dumps(jobs), capture_output=True, text=True, timeout=180)
    if process.returncode:
        raise RuntimeError(f'{mode} {stage} failed:\n{process.stderr}')
    return json.loads(process.stdout)


def trial(root, mode, encoder):
    jobs = []
    for budget in BUDGETS:
        for shard, indices in enumerate(SHARDS):
            directory = root / f'{budget}-{mode}-{shard}'
            records, storage = setup(directory, mode, budget, indices, encoder)
            jobs.append(dict(budget=budget, directory=str(directory), indices=indices, records=records, **storage))
    scores = run_worker(mode, 'score', jobs)
    repairs = run_worker(mode, 'recover', [{**job, 'proof': score['proof']}
                                           for job, score in zip(jobs, scores, strict=True)])
    for job, score, repair in zip(jobs, scores, repairs, strict=True):
        job.update(observed=score['observed'], exact_undo_redo=repair['exact_undo_redo'])
    return jobs


def summarize(jobs):
    categories = {}
    for job in jobs:
        observations = iter(job['observed'])
        for index, record in zip(job['indices'], job['records'], strict=True):
            _, questions = fixture(index)
            for category, _, target in questions:
                row = next(observations)
                if row['category'] != category:
                    raise AssertionError('The query replay order changed')
                counts = categories.setdefault(category, dict(questions=0, retained=0, found=0, first=0))
                counts['questions'] += 1
                counts['retained'] += target in record['kept']
                counts['found'] += row['found']
                counts['first'] += row['first']
    return dict(categories=categories,
                registry_bytes=sum(job['registry_bytes'] for job in jobs),
                journal_bytes=sum(job['journal_bytes'] for job in jobs),
                exact_undo_redo=sum(job['exact_undo_redo'] for job in jobs),
                rejected_writes=sum(record['rejected'] for job in jobs for record in job['records']))


def retained_differences(candidate, control):
    lost = gained = 0
    for c_shard, b_shard in zip(candidate, control, strict=True):
        for index, c_record, b_record in zip(c_shard['indices'], c_shard['records'], b_shard['records'], strict=True):
            unmarked = {note.source for note in fixture(index)[0] if not note.marked}
            lost += len((b_record['kept'].keys() - c_record['kept'].keys()) & unmarked)
            gained += len((c_record['kept'].keys() - b_record['kept'].keys()) & unmarked)
    return dict(lost=lost, gained=gained)


def report_budget(trials, budget):
    at_cap = {mode: [job for job in jobs if job['budget'] == budget] for mode, jobs in trials.items()}
    modes = {mode: summarize(jobs) for mode, jobs in at_cap.items()}
    candidate = modes['combined']
    checks = {
        'whole_file_smaller_than_both_controls': all(candidate['registry_bytes'] < modes[mode]['registry_bytes']
                                                     for mode in MODES[:-1]),
        'all_recovery_checks_passed': all(row['exact_undo_redo'] == len(RECENT) for row in modes.values()),
        'all_requested_intermediate_versions_rank_first': candidate['categories']['chain_middle_date']['first']
        == candidate['categories']['chain_middle_date']['questions'],
    }
    return dict(modes=modes, unmarked_notes_vs_controls={
        mode: retained_differences(at_cap['combined'], at_cap[mode]) for mode in MODES[:-1]
    }, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--worker', choices=('score', 'recover'), help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.mode, json.load(sys.stdin))))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    verify_frozen()
    encoder = CachedEncoder()
    with TemporaryDirectory(prefix='mnemo-broader-') as folder:
        trials = {}
        for mode in MODES:
            trials[mode] = trial(Path(folder), mode, encoder)
            print(f'{mode}: all accounts reopened, searched, and recovered', flush=True)
        results = {budget: report_budget(trials, budget) for budget in BUDGETS}
    verify_frozen()
    with args.output.open('x') as output:
        json.dump(dict(encoder=encoder.identity, frozen_sha256=FROZEN, accounts=len(RECENT),
                       active_bytes=ACTIVE_BYTES, history_frames=FRAMES, budgets=results), output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
