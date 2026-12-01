"""Measure scalar versus experimental grouped inference on frozen dormant candidates."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from profile_milestone6 import QUERY_DORMANT, ROOT, imports, summary, timed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--source', type=Path, default=ROOT)
    args = parser.parse_args()
    imports(args.source)
    from mnemoai import MnemoCore
    from mnemoai.core import LocalEncoder
    from mnemoai.cognitive import CognitiveMemory

    encoder = LocalEncoder(local_files_only=True)
    query = encoder.embed(QUERY_DORMANT)
    report = {}
    for size in ('small', 'large'):
        with MnemoCore.load(args.fixtures / f'{size}-1.sqlite', embedder=encoder,
                            encoder_id=encoder.identity) as memory:
            collected = []

            def observe(obj, payload, identity):
                collected.append(payload)
                return orig(obj, payload, identity)

            orig = CognitiveMemory._encode
            with patch.object(CognitiveMemory, '_encode', observe):
                memory._engine.search(QUERY_DORMANT, query)
        chunk_groups = []

        def capture(pieces, **kwargs):
            chunk_groups.append(pieces)
            return np.zeros((len(pieces), encoder.dimension))

        with patch.object(encoder.model, 'encode', capture):
            for payload in collected:
                encoder.embed_chunks(payload)

        def grouped():
            return encoder.model.encode([p for parts in chunk_groups for p in parts], batch_size=32,
                                        convert_to_numpy=True, show_progress_bar=False)

        def scalar():
            return np.concatenate([encoder.model.encode(parts, batch_size=32,
                                                        convert_to_numpy=True, show_progress_bar=False)
                                   for parts in chunk_groups])

        if not collected:
            raise RuntimeError('Fixture did not exercise regeneration')
        scalar()
        grouped()
        times = {'scalar': [], 'grouped': []}
        for i in range(args.repetitions):
            for label, call in ((('scalar', scalar), ('grouped', grouped)) if i % 2 == 0
                                else (('grouped', grouped), ('scalar', scalar))):
                _, ms = timed(call)
                times[label].append(ms)
        a, b = scalar(), grouped()
        report[size] = {'candidates': len(collected), 'chunks': list(map(len, chunk_groups)),
                        'scalar': summary(times['scalar']), 'grouped': summary(times['grouped']),
                        'exact_vectors': bool(np.array_equal(a, b)),
                        'max_abs_diff': float(np.max(np.abs(a - b))), 'temporary_vector_bytes': int(a.nbytes)}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
