"""Fixed retrieval engineering fixtures. Raw per-trial output belongs under ignored data/results."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import cProfile
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import sqlite3
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
QUERY_ACTIVE = 'printer warehouse inventory'
QUERY_DORMANT = 'obsidian calibration beacon'
QUERY_MISS = 'saffron interstellar eclipse'
SIZES = {'small': (12, 5_000, 1), 'large': (160, 48_000, 3)}


def timed(call, *args):
    start = perf_counter()
    value = call(*args)
    return value, (perf_counter() - start) * 1000


def summary(values):
    return {'mean': statistics.mean(values), 'median': statistics.median(values),
            'p95': sorted(values)[(95 * len(values) + 99) // 100 - 1],
            'min': min(values), 'max': max(values)}


def imports(source):
    sys.path[:0] = [str(source / 'src'), str(source), str(ROOT / 'tests')]


def seed(directory, encoder):
    from mnemoai import MnemoCore
    from datetime import datetime, timezone
    from random import Random
    from uuid import UUID
    for label, (count, active, candidates) in SIZES.items():
        for compact in (False, True):
            path = directory / f'{label}-{int(compact)}.sqlite'
            if path.exists():
                continue
            random = Random(606)
            with MnemoCore(embedder=encoder, encoder_id=encoder.identity, active_bytes=active,
                           total_bytes=1_600_000, compact_dormant=compact, history_bytes=6_400_000,
                           history_max_operations=3) as memory, patch(
                               'mnemoai.core.uuid.uuid4', side_effect=lambda: UUID(int=random.getrandbits(128))):
                now = datetime(2026, 10, 1, tzinfo=timezone.utc)
                for i in range(count):
                    text = (
                        f'Obsidian calibration beacon reading {i}. ' +
                        f'Technician {i} recorded spectral reference and alignment. ' * (28 + i * 12)
                        if i < candidates else f'Printer warehouse inventory ledger for station {i} lists toner and paper.'
                    )
                    memory.add(text, {'index': i}, timestamp=now)
                memory.save(path)


def cold_child(source, directory):
    imports(source)
    from mnemoai import MnemoCore
    from mnemoai.core import LocalEncoder
    encoder, init = timed(lambda: LocalEncoder(local_files_only=True))
    with MnemoCore.load(directory / 'small-1.sqlite', embedder=encoder, encoder_id=encoder.identity) as memory:
        vector, query = timed(encoder.embed, QUERY_DORMANT)
        _, engine = timed(memory._engine.search, QUERY_DORMANT, vector)
    print(json.dumps({'init_ms': init, 'query_ms': query, 'engine_ms': engine}))


def normalized(value):
    # Timings and random search receipts are intentionally outside comparison.
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items() if k not in (
            'seconds', 'regeneration_seconds', 'time')}
    if isinstance(value, (list, tuple)):
        return [normalized(v) for v in value]
    return value


def profile_call(profile, run, checkpoint):
    from mnemoai import MnemoCore, SessionStore
    from mnemoai.cognitive import CognitiveMemory
    import mnemoai.reversible as rev
    import mnemoai.sessions as sessions

    phases = Counter()
    statements = Counter()
    def measure(obj, name, label):
        orig = getattr(obj, name)
        def call(*args, **kwargs):
            start = perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                phases[label] += (perf_counter() - start) * 1000
        return patch.object(obj, name, call)

    def trace(sql):
        word = sql.lstrip().split()[0].upper()
        statements['read' if word in ('SELECT', 'PRAGMA') else 'write' if word in (
            'INSERT', 'DELETE', 'UPDATE', 'REPLACE') else 'control'] += 1

    def install_trace(memory):
        memory.db.set_trace_callback(trace)

    with ExitStack() as stack:
        for owner, method, name in [
            (MnemoCore, '_embed_text', 'query_encoding'), (MnemoCore, '_checkpoint', 'checkpoint_snapshot'),
            (MnemoCore, '_record_transition', 'revision_history'),
            (rev, '_unit_scores', 'similarity'), (rev, '_rank_windows', 'ranking'),
            (CognitiveMemory, '_rows', 'row_loading_with_regeneration'),
            (CognitiveMemory, 'refresh', 'clock_and_write'), (CognitiveMemory, '_event', 'event_recording'),
            (sessions, 'restore_session', 'durable_restore'),
            (sessions, 'encode_session', 'durable_serialization'), (SessionStore, '_commit', 'durable_commit'),
        ]:
            stack.enter_context(measure(owner, method, name))
        stack.callback(checkpoint, None)
        checkpoint(install_trace)
        profile.runcall(run)
    return dict(phases), dict(statements)


def fixtures(source, directory, output, repetitions, variant):
    imports(source)
    from mnemoai import MnemoCore, SessionStore
    from mnemoai.core import LocalEncoder
    from mnemoai.cognitive import CognitiveMemory
    from mnemoai.stage_a_correction import clipped_spans
    from studio.backend.main import create_app
    from test_studio_api import request
    import mnemoai.sessions as sessions

    encoder = LocalEncoder(local_files_only=True)
    model_options = dict(embedder=encoder, encoder_id=encoder.identity)
    seed(directory, encoder)
    args = [sys.executable, str(Path(__file__).resolve()), '--source', str(source), '--fixtures', str(directory)]
    cold = [json.loads(subprocess.check_output([*args, '--cold-child'], text=True).splitlines()[-1])
            for _ in range(3)]
    queries = {'active': QUERY_ACTIVE, 'recovery': QUERY_DORMANT, 'miss': QUERY_MISS}
    preencoded = {name: encoder.embed(text) for name, text in queries.items()}
    report = {'environment': {'date': __import__('datetime').date.today().isoformat(),
                              'platform': platform.platform(), 'python': platform.python_version(),
                              'sqlite': sqlite3.sqlite_version, 'encoder': encoder.identity,
                              'threads': os.environ.get('OMP_NUM_THREADS'), 'repetitions': repetitions,
                              'variant': variant},
              'cold_process_samples': cold, 'cases': []}
    profiler = cProfile.Profile()
    for label in SIZES:
        for compact in (False, True):
            image = directory / f'{label}-{int(compact)}.sqlite'
            for name, query in queries.items():
                case = {'size': label, 'compact': compact, 'query': name, 'layers': {}}
                report['cases'].append(case)
                for layer in ('engine', 'core', 'durable_asgi'):
                    samples = []
                    n = repetitions if name != 'miss' else 3
                    diagnostic = [None]
                    for index in range(n + 2):
                        with TemporaryDirectory() as tmp:
                            memory = MnemoCore.load(image, **model_options)
                            store = SessionStore(tmp)
                            if layer == 'durable_asgi':
                                scope = store.create(memory)
                                memory.close()
                                app = create_app(encoder_factory=lambda: encoder, session_dir=tmp)

                                def execute():
                                    return asyncio.run(request(app, 'POST', f'/api/v1/sessions/{scope}/search',
                                                               {'query': query}))
                            else:
                                def execute():
                                    if layer == 'engine':
                                        return memory._engine.search(query, preencoded[name])
                                    return asdict(memory.search(query))

                            engine_results = []
                            original = CognitiveMemory.search
                            restore = sessions.restore_session

                            def observe(obj, *args):
                                result = original(obj, *args)
                                engine_results.append(result)
                                return result

                            def traced_restore(*args, **kwargs):
                                core = restore(*args, **kwargs)
                                if diagnostic[0]:
                                    diagnostic[0](core)
                                return core

                            def checkpoint(callback):
                                diagnostic[0] = callback
                                if layer != 'durable_asgi' and callback:
                                    callback(memory)

                            with patch.object(CognitiveMemory, 'search', observe):
                                if index == n + 1:
                                    with patch.object(sessions, 'restore_session', traced_restore):
                                        spans = profile_call(profiler, execute, checkpoint)
                                    if layer != 'durable_asgi':
                                        memory.close()
                                    continue
                                result, ms = timed(execute)
                            raw = engine_results[-1]
                            if layer == 'durable_asgi':
                                if result.status != 200:
                                    raise RuntimeError(f'ASGI search failed with HTTP {result.status}')
                                persistent_bytes = store.inventory()['registry_bytes']
                                response_bytes = len(json.dumps(result.body).encode())
                                with store.open(scope, write=False, **model_options) as persisted:
                                    engine_stats, events = persisted.stats(), persisted.events()
                            else:
                                persistent_bytes = 0
                                response_bytes = len(json.dumps(result).encode()) if layer == 'core' else None
                                engine_stats, events = memory.stats(), memory.events()
                                memory.close()
                            if index == 0:
                                continue  # Warm-up for this condition.
                            samples.append({
                                'ms': ms, 'active_ms': raw['active_search_seconds'] * 1000,
                                'fallback_ms': raw['fallback_lookup_seconds'] * 1000,
                                'regeneration_ms': raw['regeneration_seconds'] * 1000,
                                'ranking_ms': raw['final_ranking_seconds'] * 1000,
                                'event_budget_ms': raw['event_budget_seconds'] * 1000,
                            })
                            stable = {'windows': [
                                [item['row']['memory_id'], item['start'], item['end'],
                                 hashlib.sha256(item['text'].encode()).hexdigest(),
                                 clipped_spans(item)]
                                for item in raw['results']], 'recovered': raw['recovered_ids'],
                                'candidates': raw['dormant_candidates'], 'regenerations': raw['regeneration_count'],
                                'fallback_reasons': raw['fallback_reasons'], 'stats': engine_stats,
                                'events': [normalized(e) for e in events], 'persistent_bytes': persistent_bytes,
                            }
                    case['layers'][layer] = dict(samples=samples, stable=stable, diagnostic=spans,
                                                 latency=summary([sample['ms'] for sample in samples]),
                                                 response_bytes=response_bytes)
                print(label, compact, name, flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['process_peak_rss_bytes'] = peak if sys.platform == 'darwin' else peak * 1024
    output.mkdir(parents=True, exist_ok=False)
    (output / 'fixtures.json').write_text(json.dumps(report, indent=2))
    with (output / 'cprofile.txt').open('w') as stream:
        pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumulative').print_stats()



def development(source, output):
    """Replay only the existing checksum-pinned development selection."""
    imports(source)
    sys.path.insert(0, str(source / 'scripts'))
    import profile_search as archived

    with patch.object(sys, 'argv', [str(source / 'scripts/profile_search.py'), str(output)]):
        archived.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--fixtures', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--variant', default='current')
    parser.add_argument('--cold-child', action='store_true')
    args = parser.parse_args()
    if args.development:
        development(args.source.resolve(), args.output)
        return
    if args.fixtures is None:
        parser.error('--fixtures is required for the synthetic replay')
    args.fixtures.mkdir(parents=True, exist_ok=True)
    if args.cold_child:
        cold_child(args.source.resolve(), args.fixtures.resolve())
    else:
        fixtures(args.source.resolve(), args.fixtures.resolve(), args.output, args.repetitions, args.variant)


if __name__ == '__main__':
    main()
