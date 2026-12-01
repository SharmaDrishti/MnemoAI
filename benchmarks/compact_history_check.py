"""Measure the production opt-in history format on two local edit workloads."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from mnemoai import SessionStore

import undo_storage_scale as scale


WORKLOADS = {'short_notes': (32, 8, 8), 'larger_notebook': (240, 24, 12)}
REOPENS = 15


def compare(root, workload, options):
    notes, edits, frames = workload
    stores = {}
    sample = {}
    for compact in (False, True):
        mode = 'compact' if compact else 'full'
        directory = root / mode

        class CreateWithFormat(SessionStore):
            def create(self, core, *, name=None):
                return super().create(core, name=name, compact_history=compact)

        # Reuse the existing edit workload. Both formats use the shipped encoder,
        # normal registry writes, and the production reader throughout.
        with patch.multiple(scale, SessionStore=CreateWithFormat, NOTES=notes, EDITS=edits, FRAMES=frames):
            target = scale.seed(directory, options)
        stores[mode] = directory, target
        summary = SessionStore(directory).inventory()
        row = summary['sessions'][0]
        if row.get('compact_history', False) != compact:
            raise AssertionError('The stored format does not match the creation option')
        sample[mode] = dict(registry_bytes=summary['registry_bytes'], live_bytes=row['live_sqlite_bytes'],
                            stored_history_bytes=row['history_image_bytes'])

    timings = {mode: [] for mode in stores}
    for index in range(REOPENS):
        modes = tuple(stores)
        for mode in modes if index % 2 == 0 else modes[::-1]:
            directory, target = stores[mode]
            start = perf_counter()
            with SessionStore(directory).open(target['session'], write=False, **options):
                timings[mode].append((perf_counter() - start) * 1000)

    for mode, (directory, target) in stores.items():
        child = subprocess.run([sys.executable, str(Path(scale.__file__).resolve()), '--worker', 'full',
                                '--directory', str(directory)],
                               input=json.dumps(target), text=True, capture_output=True, timeout=60)
        if child.returncode:
            raise RuntimeError(child.stderr)
        sample[mode].update(reopen_median_ms=statistics.median(timings[mode]), **json.loads(child.stdout))
    return dict(notes_added=notes, edits=edits, undo_frames=frames, modes=sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    options = scale.local_options()
    with TemporaryDirectory(prefix='mnemo-compact-history-check-') as directory:
        workloads = {name: compare(Path(directory) / name, workload, options)
                     for name, workload in WORKLOADS.items()}
    with args.output.open('x') as output:
        json.dump(dict(encoder=options['encoder_id'], reopens_per_mode=REOPENS, workloads=workloads), output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
