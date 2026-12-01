"""Measure whole-file size and reopen cost on a larger saved history."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from mnemoai import MnemoCore, SessionStore
from mnemoai.core import LocalEncoder

from undo_page_delta import encode_delta_session, experimental_registry

NOTES = 240
EDITS = 24
FRAMES = 12
REPETITIONS = 15
MODES = ('full', 'delta')
TOPICS = ('garden', 'repair', 'library', 'classroom', 'theater', 'workshop', 'market', 'museum')
DETAILS = ('returned the equipment', 'confirmed the time', 'printed the checklist',
           'checked the inventory', 'called the coordinator', 'moved the reservation',
           'verified the delivery', 'asked for a follow-up', 'organized the supplies')


def digest(core):
    return hashlib.sha256(core.db.serialize()).hexdigest()


def seed(directory, options):
    store = SessionStore(directory)
    with MnemoCore(**options, total_bytes=3_200_000, duplicate_policy='reuse', history_max_operations=FRAMES,
                   history_bytes=32_000_000) as core:
        session_id = store.create(core, name='Fictional maintenance notebook')
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with store.open(session_id, **options) as core:
        identities = []
        for index in range(NOTES):
            topic = TOPICS[index % len(TOPICS)]
            detail = DETAILS[index % len(DETAILS)]
            text = (f'For {topic} ticket {5000 + index}, the volunteer {detail}. '
                    f'The team logged the result in folder {index % 17} for the afternoon handover.')
            identities.append(core.add(text, {'source': f'notebook:{index}'},
                                       timestamp=start + timedelta(minutes=index)))
        for index, identity in enumerate(identities[-EDITS:]):
            core.update(identity, metadata={'source': f'notebook:{NOTES - EDITS + index}',
                                             'review': f'confirmed-{index}'})
        identity = identities[-1]
        before = digest(core)
        note = core.inspect(identity)
        core.delete(identity, reversible=True)
        after = digest(core)
        actual = (len(core.list_memories()), core.history_status().undo_count)
        if actual != (NOTES - 1, FRAMES):
            raise AssertionError(f'The scale fixture retained {actual[0]} notes and {actual[1]} undo frames')
    return {'session': session_id, 'memory_id': identity, 'note': note, 'before': before, 'after': after}


def clone_with_delta(original, directory, session_id, options):
    directory.mkdir()
    store = SessionStore(directory)
    shutil.copyfile(original.path, store.path)
    with store.open(session_id, **options, write=False) as core:
        manifest, images = encode_delta_session(core)
    with store._transaction(write=True) as db:
        db.execute('UPDATE sessions SET manifest=?,images=?,digest=? WHERE id=?',
                   (manifest, images, store._digest(session_id, manifest), session_id))
    return store


def verify_after_restart(directory, mode, check):
    options = local_options()
    store = SessionStore(directory)
    with experimental_registry(mode == 'delta'):
        with store.open(check['session'], **options) as core:
            if digest(core) != check['after']:
                raise AssertionError('Reopened image differed from the original')
            core.undo(expected_version=core.state_version)
            if core.inspect(check['memory_id']) != check['note'] or digest(core) != check['before']:
                raise AssertionError('Undo changed the note, source, or SQLite image')
        with store.open(check['session'], **options) as core:
            core.redo(expected_version=core.state_version)
            if digest(core) != check['after']:
                raise AssertionError('Redo did not restore the exact deleted image')
    return {'undo_and_redo_exact': True}


def local_options():
    encoder = LocalEncoder(local_files_only=True)
    return {'embedder': encoder, 'encoder_id': encoder.identity}


def compare(root, options):
    full = root / 'full'
    check = seed(full, options)
    stores = {'full': SessionStore(full),
              'delta': clone_with_delta(SessionStore(full), root / 'delta', check['session'], options)}
    timings = {mode: [] for mode in MODES}
    for index in range(REPETITIONS):
        for mode in (MODES if index % 2 == 0 else MODES[::-1]):
            with experimental_registry(mode == 'delta'):
                start = perf_counter()
                with SessionStore(stores[mode].path.parent).open(check['session'], **options, write=False):
                    timings[mode].append((perf_counter() - start) * 1000)
    result = {}
    for mode, store in stores.items():
        inventory = store.inventory()
        box = inventory['sessions'][0]
        worker = subprocess.run([sys.executable, __file__, '--worker', mode, '--directory', str(store.path.parent)],
                                input=json.dumps(check), capture_output=True, text=True, timeout=60)
        if worker.returncode:
            raise RuntimeError(worker.stderr)
        result[mode] = {'registry_bytes': inventory['registry_bytes'], 'live_bytes': box['live_sqlite_bytes'],
                        'stored_history_bytes': box['history_image_bytes'],
                        'reopen_median_ms': statistics.median(timings[mode]),
                        'reopen_max_ms': max(timings[mode]), **json.loads(worker.stdout)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--worker', choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(verify_after_restart(args.directory, args.worker, json.load(sys.stdin))))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    with TemporaryDirectory(prefix='mnemo-storage-scale-') as temporary:
        results = compare(Path(temporary), local_options())
    report = {'notes_added': NOTES, 'metadata_edits': EDITS, 'history_frames': FRAMES,
              'warm_reopens_per_mode': REPETITIONS, 'modes': results}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
