"""Compare saved sessions with today's engine and the three research changes together."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from mnemoai import MnemoCore, SessionStore
from mnemoai import session_codec, sessions
from mnemoai.operations import BudgetError

from undo_page_delta import experimental_registry, restore_delta_session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from dormant_recall import ACTIVE_BYTES, CachedEncoder, DormantPrototype, distribution, inventory
from linked_memory_recall import LinkedRanking
from product_value import MAGIC, WIDTH, dequantize
from validate_dormant_recall import verify_frozen

MODES = ('stock', 'stock_compact', 'combined')
BUDGETS = (196_608, 327_680)
FRAMES = 8

# Marks and replacement operations are supplied by each fictional caller at
# ingestion. The separately listed questions enter only the search and scoring path.
CASES = (
    ('Please keep this: my bread starter is fed rye flour.',
     'The baking bench at the fair used to be in the east tent.',
     'The fair sent a correction moving our baking bench to the pavilion.',
     'I left the cooling rack in the second pantry drawer.',
     'What should I feed my sourdough culture?', 'Where should I set up for the fair?',
     'Where was the baking bench originally?', 'Where is the cooling rack?'),
    ('Remember for future repairs: my cabinet uses 35 mm hinges.',
     'Spare workshop blades were kept in the north tool closet.',
     'We moved the workshop blades to the locked wire cage.',
     'My order of sandpaper is arriving on Tuesday.',
     'What diameter hardware fits the cupboard doors?', 'Where can I get a replacement blade?',
     'Where did the workshop keep blades before the move?', 'When is the sandpaper arriving?'),
    ('Keep this detail: the kiln uses a type K thermocouple.',
     'The ceramics workshop used the freight elevator for deliveries.',
     'Deliveries to the ceramics workshop now use the ramp behind the lobby.',
     'The test tiles have an ivory glaze.',
     'What temperature sensor does my firing oven need?', 'Which route should I take with a delivery?',
     'What route did deliveries use before the change?', 'What glaze did I use on the test tiles?'),
    ('Save this: I use nickel-free strings on my tenor banjo.',
     'Lessons originally met in the basement practice room.',
     'The teacher moved our banjo lessons to the recital loft.',
     'I lent my music stand to Dana.',
     'What kind of replacements should I buy for my instrument?', 'Where do I go for my lesson?',
     'Where did the lessons originally meet?', 'Who has my music stand?'),
    ('Please remember that my aquarium filter takes a size M foam sleeve.',
     'Our aquarium maintenance supplies were billed to account 4116.',
     'Use account 5832 for aquarium maintenance supplies going forward.',
     'The replacement gravel arrives Friday.',
     'What size insert should I order for the fish tank pump?', 'Which account should I charge for supplies?',
     'Which account did we previously charge for supplies?', 'What day does the gravel arrive?'),
    ('Keep this information: my bike rack needs the short locking pin.',
     'The cycling workshop registration desk was at the atrium.',
     'The registration desk was moved to the mezzanine this morning.',
     'Spare helmet pads are in the green bucket.',
     'Which fastener do I need for the bicycle carrier?', 'Where do I check in for the cycling workshop?',
     'Where was the registration desk before the move?', 'Where are the spare helmet pads?'),
)

ACTIVITIES = ('checked the reservation', 'returned a binder', 'flagged a loose handle',
              'signed the receipt', 'confirmed the pickup window', 'ordered a replacement clip',
              'left a note on the noticeboard', 'requested a new label', 'filled the supply tray')
PLACES = ('back office', 'courtyard', 'side entrance', 'supply counter', 'reading room', 'loading area')


def fixtures(cases=CASES):
    start = datetime(2025, 2, 1, tzinfo=timezone.utc)
    for account, case in enumerate(cases):
        old, historical, latest, recent, old_q, now_q, past_q, recent_q = case
        # Preserve the first location/account as a caller-marked planning record.
        notes = [('long-lived', old, True), ('prior-plan', historical, True),
                 ('old-unmarked', 'The spare register key was left with reception.', False)]
        for index in range(58):
            place = PLACES[(index + account) % len(PLACES)]
            action = ACTIVITIES[(index * 2 + account) % len(ACTIVITIES)]
            notes.append((f'entry-{index}', f'For item {1900 + index} at the {place}, a volunteer {action}. '
                          f'The status was sent to team {index % 11} for the next shift.', False))
        notes += [('change', latest, False), ('recent', recent, False)]
        yield [(name, text, mark, start + timedelta(days=index))
               for index, (name, text, mark) in enumerate(notes)], (
                   ('older_paraphrase', old_q, 'long-lived'),
                   ('implied_current', now_q, 'change'),
                   ('historical', past_q, 'prior-plan'),
                   ('older_unmarked', 'Where was the spare register key left?', 'old-unmarked'),
                   ('recent_unmarked', recent_q, 'recent'),
               )


def dimension_with_archive(db, expected):
    """Validate stock vectors and verify the experimental blobs are dormant and intact."""
    for digest, blob, active in db.execute('''
        SELECT e.digest, e.value, EXISTS(
            SELECT 1 FROM units u JOIN nodes n ON n.node_id=u.memory_id AND n.is_session=1
            WHERE u.embedding_key=e.digest AND n.status='active')
        FROM embeddings e WHERE length(e.value)>0
    '''):
        if not isinstance(blob, bytes) or len(blob) <= 4:
            raise ValueError('Invalid saved embedding')
        if blob.startswith(MAGIC):
            if active or hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError('Invalid saved dormant embedding')
            dequantize(blob)
            width = WIDTH
        else:
            width, = struct.unpack_from('<I', blob)
            if width <= 0 or (len(blob) - 4) % (4 * width):
                raise ValueError('Invalid saved embedding shape')
        if expected is not None and expected != width:
            raise ValueError('Inconsistent saved embedding dimensions')
        expected = width
    return expected


def attach_combined(core):
    DormantPrototype(core._engine, semantic=True, rerank=True)
    LinkedRanking(core._engine)
    return core


def restore_combined(*args, **kwargs):
    return attach_combined(restore_delta_session(*args, **kwargs))


@contextmanager
def mechanisms(mode):
    if mode == 'combined':
        with experimental_registry(True), patch.object(session_codec, '_dimension', dimension_with_archive), patch.object(
                sessions, 'restore_session', restore_combined):
            yield
    else:
        yield


def options_for(encoder):
    return {'embedder': encoder, 'encoder_id': encoder.identity}


def seed(directory, mode, budget, encoder):
    options = options_for(encoder)
    store = SessionStore(directory)
    records = []
    with mechanisms(mode):
        for index, (notes, _) in enumerate(fixtures()):
            with MnemoCore(**options, duplicate_policy='reuse', active_bytes=ACTIVE_BYTES, total_bytes=budget,
                           history_max_operations=FRAMES, history_bytes=6_400_000,
                           compact_dormant=mode != 'stock',
                           archive_policy='strength' if mode == 'combined' else 'fifo') as core:
                scope = store.create(core, name=f'Fictional account {index + 1}')
            identities = {}
            rejected = 0
            with store.open(scope, **options) as core:
                for source, text, marked, time in notes:
                    metadata = {'source': source}
                    if source == 'change' and 'prior-plan' in identities:
                        metadata['replaces_memory_id'] = identities['prior-plan']
                    try:
                        identities[source] = core.add(text, metadata, timestamp=time, importance=int(marked))
                    except BudgetError:
                        rejected += 1
                frame_count = core.history_status().undo_count
                if frame_count != FRAMES:
                    raise AssertionError('The strategies must retain the same undo depth')
                kept = inventory(core)
                records.append({'scope': scope, 'rejected': rejected, 'kept': kept,
                                'recovery_candidate': identities['recent']})
    return records


class RollBackSample(Exception):
    """Leave a scored search isolated from subsequent questions."""


def search_one(store, scope, options, query):
    before = perf_counter()
    try:
        with store.open(scope, **options) as core:
            result = core.search(query)
            elapsed = (perf_counter() - before) * 1000
            raise RollBackSample
    except RollBackSample:
        return result, elapsed


def digest(core):
    return hashlib.sha256(core.db.serialize()).hexdigest()


def score_and_delete(directory, mode, records):
    encoder = CachedEncoder()
    options = options_for(encoder)
    store = SessionStore(directory)
    observed = []
    proof = []
    with mechanisms(mode):
        for record, (_, questions) in zip(records, fixtures(), strict=True):
            scope = record['scope']
            with store.open(scope, write=False, **options) as core:
                if inventory(core) != record['kept']:
                    raise AssertionError('The reopened scope changed its retained notes')
            for category, query, expected in questions:
                response, elapsed = search_one(store, scope, options, query)
                sources = [hit.metadata['source'] for hit in response.results]
                if any(not hit.source_spans for hit in response.results):
                    raise AssertionError('A result lost its original source span')
                observed.append({'category': category, 'found': expected in sources,
                                 'first': sources[:1] == [expected], 'ms': elapsed})
            identity = record['recovery_candidate']
            with store.open(scope, **options) as core:
                prior = digest(core)
                note = core.inspect(identity)
                core.delete(identity, reversible=True)
                proof.append({'scope': scope, 'memory': identity, 'note': note,
                              'before': prior, 'after': digest(core)})
    return {'observed': observed, 'proof': proof}


def recover(directory, mode, proof):
    options = options_for(CachedEncoder())
    store = SessionStore(directory)
    with mechanisms(mode):
        for check in proof:
            with store.open(check['scope'], **options) as core:
                if digest(core) != check['after']:
                    raise AssertionError('Deletion failed to persist')
                core.undo(expected_version=core.state_version)
                if digest(core) != check['before'] or core.inspect(check['memory']) != check['note']:
                    raise AssertionError('Undo failed to restore the exact note and source')
            with store.open(check['scope'], **options) as core:
                core.redo(expected_version=core.state_version)
                if digest(core) != check['after']:
                    raise AssertionError('Redo failed to restore the exact deleted image')
    return {'exact_undo_redo': len(proof)}


def run_worker(directory, mode, stage, data):
    process = subprocess.run(
        [sys.executable, __file__, '--worker', stage, '--mode', mode, '--directory', str(directory)],
        input=json.dumps(data), text=True, capture_output=True, timeout=120,
    )
    if process.returncode:
        raise RuntimeError(f'{mode} {stage} failed:\n{process.stderr}')
    return json.loads(process.stdout)


def compare_mode(root, budget, mode, encoder):
    directory = root / f'{budget}-{mode}'
    records = seed(directory, mode, budget, encoder)
    saved = SessionStore(directory).inventory()
    if any(row['live_sqlite_bytes'] > budget for row in saved['sessions']):
        raise AssertionError('Saved live SQLite budget exceeded')
    scored = run_worker(directory, mode, 'score', records)
    recovered = run_worker(directory, mode, 'recover', scored['proof'])
    results = {}
    for result in scored['observed']:
        category = results.setdefault(result['category'], {'found': 0, 'first': 0, 'queries': 0})
        category['found'] += result['found']
        category['first'] += result['first']
        category['queries'] += 1
    return (dict(categories=results, registry_bytes=saved['registry_bytes'],
                 live_image_bytes=sum(row['live_sqlite_bytes'] for row in saved['sessions']),
                 stored_history_bytes=sum(row['history_image_bytes'] for row in saved['sessions']),
                 retained_notes=sum(len(record['kept']) for record in records),
                 rejected_writes=sum(record['rejected'] for record in records),
                 search_and_reopen_ms=distribution([row['ms'] for row in scored['observed']]),
                 journal_bytes=saved['journal_bytes'], **recovered), records)


def compare_budget(root, budget, encoder):
    results, records = {}, {}
    for mode in MODES:
        results[mode], records[mode] = compare_mode(root, budget, mode, encoder)
        print(f'{budget // 1024} KiB {mode}: search and restart recovery verified', flush=True)
    for baseline in MODES[:-1]:
        lost = 0
        gained = 0
        for original, candidate, (notes, _) in zip(records[baseline], records['combined'], fixtures(), strict=True):
            unmarked = {source for source, _, marked, _ in notes if not marked}
            lost += len((original['kept'].keys() - candidate['kept'].keys()) & unmarked)
            gained += len((candidate['kept'].keys() - original['kept'].keys()) & unmarked)
        results['combined'][f'unmarked_change_vs_{baseline}'] = {'lost': lost, 'gained': gained}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--worker', choices=('score', 'recover'), help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        method = score_and_delete if args.worker == 'score' else recover
        print(json.dumps(method(args.directory, args.mode, json.load(sys.stdin))))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    verify_frozen()
    encoder = CachedEncoder()
    with TemporaryDirectory(prefix='mnemo-combined-') as directory:
        report = {'encoder': encoder.identity, 'accounts': len(CASES), 'active_bytes': ACTIVE_BYTES,
                  'history_frames': FRAMES, 'budgets': {
                      budget: compare_budget(Path(directory), budget, encoder) for budget in BUDGETS}}
    verify_frozen()
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
