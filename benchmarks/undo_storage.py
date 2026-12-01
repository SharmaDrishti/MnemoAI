"""Compare the whole saved registry and verify exact recovery with both codecs."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mnemoai import MnemoCore
from mnemoai.core import LocalEncoder

from undo_page_delta import apply_delta, block_delta, experimental_registry


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'examples'), str(ROOT / 'scripts')]

from memory_recovery_demo import MnemoRecovery, prepare, recover, require, verify
from linked_memory_recall import evaluate, evaluation_sets, verify_frozen
from dormant_recall import CachedEncoder


def storage(backend):
    inventory = backend.store.inventory()
    live_payload = dict(source_text_bytes=0, embedding_bytes=0, event_field_bytes=0)
    for session in inventory['sessions']:
        with backend.store.open(session['session_id'], write=False, **backend.options) as core:
            sizes = core._engine.store.sizes()
            live_payload['source_text_bytes'] += sum(sizes[key] for key in (
                'unique_target_only_bytes', 'unique_context_only_bytes', 'unique_shared_text_bytes'))
            live_payload['embedding_bytes'] += sizes['embedding_bytes']
            live_payload['event_field_bytes'] += core.db.execute('''
                SELECT coalesce(sum(length(time)+length(kind)+coalesce(length(node_id),0)+length(detail)),0)
                FROM events
            ''').fetchone()[0]
    return dict(registry_bytes=inventory['registry_bytes'], journal_bytes=inventory['journal_bytes'],
                live_image_bytes=sum(row['live_sqlite_bytes'] for row in inventory['sessions']),
                history_image_bytes=sum(row['history_image_bytes'] for row in inventory['sessions']),
                manifest_bytes=sum(row['metadata_bytes'] for row in inventory['sessions']), **live_payload)


def worker(directory, mode, stage, payload):
    with experimental_registry(mode == 'delta'):
        backend = MnemoRecovery(directory, LocalEncoder(local_files_only=True))
        if stage == 'undo':
            recovered = recover(backend, payload)
            # Check redo across a separate process using an actual metadata mutation.
            session_id = payload['session_id']
            identity = recovered['host_context'][0]['id']
            with backend.store.open(session_id, **backend.options) as core:
                core.update(identity, metadata={'source': 'temporary-edit'}, expected_version=core.state_version)
                core.undo(expected_version=core.state_version)
            return recovered
        session_id = payload['session_id']
        identity = payload['memory_id']
        with backend.store.open(session_id, **backend.options) as core:
            original_metadata = core.inspect(identity)['metadata']
            core.redo(expected_version=core.state_version)
            require(core.inspect(identity)['metadata'] == {'source': 'temporary-edit'}, 'Redo restored different metadata')
            core.undo(expected_version=core.state_version)
            require(core.inspect(identity)['metadata'] == original_metadata,
                    'Undo failed to restore the original provenance')
        return verify(backend)


def run_worker(directory, mode, stage, payload):
    proc = subprocess.run([sys.executable, __file__, '--worker', stage, '--directory', str(directory),
                           '--mode', mode], input=json.dumps(payload), text=True, capture_output=True, timeout=45)
    if proc.returncode:
        raise RuntimeError(f'{mode} {stage} process failed:\n{proc.stderr}')
    return json.loads(proc.stdout)


def recovery_trial(directory, mode, encoder):
    with experimental_registry(mode == 'delta'):
        backend = MnemoRecovery(directory, encoder)
        incident = prepare(backend)
        measured = storage(backend)
        repair = run_worker(directory, mode, 'undo', incident)
        reopened = run_worker(directory, mode, 'verify', {
            'session_id': incident['session_id'], 'memory_id': repair['host_context'][0]['id'],
        })
        require(repair['restored']['memories'] == incident['valid']['memories'], 'Original ID or memory changed')
        require(reopened['host_context'] == repair['host_context'], 'Recovered context changed across restart')
    return {**measured, 'undo_transitions': [operation['transition'] for operation in repair['operations']],
            'identical_recovered_context': True, 'redo_after_restart': True, 'historical_receipts_replayed': True,
            'scopes_isolated': True}


def replay_searches(reference):
    verify_frozen()
    original_restore = MnemoCore._restore_checkpoint
    roundtrips = 0

    def restore_with_delta(core, checkpoint):
        nonlocal roundtrips
        previous = core.db.serialize()
        patch_data = block_delta(previous, checkpoint.image)
        restored = apply_delta(previous, patch_data, len(checkpoint.image))
        if restored != checkpoint.image:
            raise AssertionError('Research search checkpoint did not round trip byte-for-byte')
        roundtrips += 1
        return original_restore(core, replace(checkpoint, image=restored))

    encoder = CachedEncoder()
    with patch.object(MnemoCore, '_restore_checkpoint', restore_with_delta):
        outcomes = {name: evaluate(cases, encoder) for name, cases in evaluation_sets()}
    for name, mode_results in outcomes.items():
        for mode, data in mode_results['modes'].items():
            for category, result in data['cases'].items():
                baseline = reference['comparisons'][name]['modes'][mode]['cases'][category]
                for metric in ('found', 'first_result', 'status'):
                    if result[metric] != baseline[metric]:
                        raise AssertionError(f'Search replay changed {metric}: {name} {mode} {category}')
    return {'questions': 60, 'matching_checkpoints': roundtrips, 'retrieval_counts_match': True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path, nargs='?')
    cli.add_argument('--worker', choices=('undo', 'verify'), help=argparse.SUPPRESS)
    cli.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    cli.add_argument('--mode', choices=('full', 'delta'), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(args.directory, args.mode, args.worker, json.load(sys.stdin))))
        return
    if args.output is None or args.output.exists():
        cli.error('Supply a new output path')
    encoder = LocalEncoder(local_files_only=True)
    trials = {}
    with TemporaryDirectory(prefix='mnemo-undo-storage-') as root:
        for mode in ('full', 'delta'):
            trials[mode] = recovery_trial(Path(root) / mode, mode, encoder)
            print(f'{mode} history: {trials[mode]["registry_bytes"]} registry bytes', flush=True)
    path = ROOT / 'reports' / 'linked_memory_recall.json'
    raw = path.read_bytes()
    search = replay_searches(json.loads(raw))
    report = dict(encoder=encoder.identity, recovery=trials, search_replay=search,
                  search_reference_sha256=hashlib.sha256(raw).hexdigest())
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
