"""Measure saved-session search, date ordering, and process RAM at three archive sizes."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import combined_memory as combined
from combined_memory import ACTIVE_BYTES, CachedEncoder, MnemoCore, SessionStore, distribution
from current_memory_recall import ReplacementCoverage
from dated_memory_recall import DatedRanking

SIZES = (64, 256, 768)
MODES = ('stock', 'combined_previous', 'combined_dated')
REPETITIONS = 12
LIVE_LIMIT = 20_000_000
HISTORY_FRAMES = 2
QUERIES = {
    'dated': 'Where was the makerspace badge printer installed in June 2025?',
    'ordinary': 'Where did I put the soldering iron?',
}
CHAIN = (
    ('May: the makerspace badge printer was installed beside the sign-in table.', '2025-05-01'),
    ('June: the makerspace badge printer moved to the security office.', '2025-06-01'),
    ('August: the makerspace badge printer moved again to the reception alcove.', '2025-08-01'),
)
LOCATIONS = ('kiln workshop', 'reading room', 'loading dock', 'concert hall', 'bike shed', 'coat closet',
             'north vestibule', 'assembly room', 'community garden', 'print studio', 'museum café')
ACTIONS = ('returned a spare screwdriver', 'filed the revised delivery docket', 'asked for a new reservation',
           'recounted boxes after the handover', 'updated the supply checklist', 'rescheduled a walkthrough',
           'added a note to the maintenance board', 'inspected a loose bracket', 'replaced old shelf labels',
           'sorted the collected receipts', 'checked the door latch', 'set out a folding table',
           'handed over the front desk keys')


def seed(directory, size, mode, encoder):
    store = SessionStore(directory)
    options = combined.options_for(encoder)
    archived = mode != 'stock'
    time = datetime(2025, 5, 1, tzinfo=timezone.utc)
    with patch.object(combined, 'LinkedRanking', ReplacementCoverage), combined.mechanisms(mode):
        with MnemoCore(**options, duplicate_policy='reuse', total_bytes=LIVE_LIMIT, active_bytes=ACTIVE_BYTES,
                       compact_dormant=archived, archive_policy='strength' if archived else 'fifo',
                       history_max_operations=HISTORY_FRAMES, history_bytes=32_000_000) as core:
            scope = store.create(core, name='Fictional maintenance archive')
        with store.open(scope, **options) as core:
            predecessor = None
            for index, (text, effective) in enumerate(CHAIN[:2]):
                metadata = {'source': f'version-{index}', 'effective_on': effective}
                if predecessor is not None:
                    metadata['replaces_memory_id'] = predecessor
                predecessor = core.add(text, metadata, timestamp=time + timedelta(days=31 * index), importance=1)
            start = time + timedelta(days=32)
            for index in range(size - 4):
                location = LOCATIONS[index % len(LOCATIONS)]
                action = ACTIONS[index % len(ACTIONS)]
                core.add(f'Work order {4700 + index} in the {location}: the volunteer {action}. '
                         f'The afternoon team closed the order from desk {index % 17}.',
                         {'source': f'work-order-{index}'}, timestamp=start + timedelta(minutes=index))
            text, effective = CHAIN[2]
            core.add(text, {'source': 'version-2', 'effective_on': effective, 'replaces_memory_id': predecessor},
                     timestamp=time + timedelta(days=92))
            ordinary = core.add('I put the soldering iron in the orange tool case.', {'source': 'ordinary'},
                                timestamp=time + timedelta(days=93))
            core.update(ordinary, metadata={'source': 'ordinary', 'review': 'confirmed'},
                        expected_version=core.state_version)
            if len(core.list_memories()) != size or core.history_status().undo_count != HISTORY_FRAMES:
                raise AssertionError('The load fixture did not retain all notes and both undo frames')
    session = store.inventory()
    return {'scope': scope, 'registry_bytes': session['registry_bytes'],
            'live_bytes': session['sessions'][0]['live_sqlite_bytes'],
            'stored_history_bytes': session['sessions'][0]['history_image_bytes']}


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


def timed_ranking(base, measurements):
    class TimedRanking(base):
        def search(self, query, vector):
            original = self.search_before_ordering
            engine_time = 0

            def timed_engine(*args):
                nonlocal engine_time
                start = perf_counter()
                outcome = original(*args)
                engine_time += perf_counter() - start
                return outcome

            self.search_before_ordering = timed_engine
            start = perf_counter()
            try:
                return super().search(query, vector)
            finally:
                total = perf_counter() - start
                self.search_before_ordering = original
                measurements.append((engine_time * 1000, (total - engine_time) * 1000))

    return TimedRanking


def reopened(store, scope, options):
    start = perf_counter()
    with store.open(scope, write=False, **options):
        return (perf_counter() - start) * 1000


def profile(directory, scope, mode):
    startup_peak = peak_rss_bytes()
    encoder = CachedEncoder()
    model_peak = peak_rss_bytes()
    options = combined.options_for(encoder)
    encoder.replay_ingestion = False
    reopening = []
    trials = {name: {'whole_ms': [], 'engine_ms': [], 'ordering_ms': []} for name in QUERIES}
    last_results = {}
    measurements = []
    ranking = DatedRanking if mode == 'combined_dated' else ReplacementCoverage
    ranking = timed_ranking(ranking, measurements)
    registry = 'stock' if mode == 'stock' else 'combined'
    with patch.object(combined, 'LinkedRanking', ranking), combined.mechanisms(registry):
        store = SessionStore(directory)
        for query in QUERIES.values():
            combined.search_one(store, scope, options, query)
        for index in range(REPETITIONS):
            # Use a fresh store object to include its normal first-open validation in every timed sample.
            reopening.append(reopened(SessionStore(directory), scope, options))
            names = tuple(QUERIES) if index % 2 == 0 else tuple(reversed(QUERIES))
            for name in names:
                measurements.clear()
                result, elapsed = combined.search_one(SessionStore(directory), scope, options, QUERIES[name])
                trials[name]['whole_ms'].append(elapsed)
                if registry == 'combined':
                    engine, ordering = measurements.pop()
                    trials[name]['engine_ms'].append(engine)
                    trials[name]['ordering_ms'].append(ordering)
                sources = [hit.metadata['source'] for hit in result.results]
                if name in last_results and last_results[name] != sources:
                    raise AssertionError('Identical searches returned inconsistent results')
                last_results[name] = sources
    if mode == 'combined_dated' and last_results['dated'][:1] != ['version-1']:
        raise AssertionError('Timed date ordering did not put the June result first')
    return {
        'reopen_ms': distribution(reopening),
        'query': {name: {kind: distribution(values) for kind, values in metrics.items() if values}
                  for name, metrics in trials.items()},
        'rss_peak_before_encoder_bytes': startup_peak,
        'rss_peak_after_encoder_bytes': model_peak,
        'rss_peak_workload_bytes': peak_rss_bytes(),
        'dated_query_ranked_expected_first': last_results['dated'][:1] == ['version-1'],
        'ordinary_query_ranked_expected_first': last_results['ordinary'][:1] == ['ordinary'],
    }


def run_worker(directory, scope, mode):
    process = subprocess.run([sys.executable, __file__, '--worker', mode, '--directory', str(directory),
                              '--scope', scope], capture_output=True, text=True, timeout=180)
    if process.returncode:
        raise RuntimeError(f'{mode} worker failed:\n{process.stderr}')
    return json.loads(process.stdout)


def measure(root, size, encoder):
    directories = {mode: root / f'{size}-{mode}' for mode in ('stock', 'combined')}
    saved = {mode: seed(directory, size, mode, encoder) for mode, directory in directories.items()}
    scores = {}
    for mode in MODES:
        registry = 'stock' if mode == 'stock' else 'combined'
        storage = saved[registry]
        scores[mode] = {**{k: v for k, v in storage.items() if k != 'scope'},
                        **run_worker(directories[registry], storage['scope'], mode)}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--worker', choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--scope', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(profile(args.directory, args.scope, args.worker)))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    combined.verify_frozen()
    encoder = CachedEncoder()
    results = {}
    with TemporaryDirectory(prefix='mnemo-memory-load-') as directory:
        for size in SIZES:
            results[size] = measure(Path(directory), size, encoder)
            print(f'{size} retained notes: measured all three modes', flush=True)
    combined.verify_frozen()
    with args.output.open('x') as output:
        json.dump({'encoder': encoder.identity, 'repetitions_per_query': REPETITIONS, 'history_frames': HISTORY_FRAMES,
                   'live_budget_bytes': LIVE_LIMIT, 'active_budget_bytes': ACTIVE_BYTES, 'results': results},
                  output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
