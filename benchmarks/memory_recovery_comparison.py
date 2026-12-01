"""Replay the memory incident across independent subprocesses and local stores."""
import argparse
from contextlib import redirect_stdout
from importlib import metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import mem0_recovery_adapter as mem0
from benchmarks import sqlite_recovery_reference as reference
from examples import memory_recovery_demo as mnemo
from mnemoai import MemoryScope
from mnemoai.core import LocalEncoder


IMPLEMENTATIONS = {'mnemoai': mnemo, 'sqlite': reference, 'mem0': mem0}


def milliseconds(call):
    start = perf_counter()
    value = call()
    return value, (perf_counter() - start) * 1000


def distribution(values):
    ordered = sorted(values)
    return dict(n=len(ordered), p50_ms=statistics.median(ordered),
                p95_ms=ordered[math.ceil(.95 * len(ordered)) - 1])


def files(directory):
    return {p.relative_to(directory).as_posix(): p.stat().st_size for p in directory.rglob('*') if p.is_file()}


def measure_reads(backend, implementation, count):
    if implementation == 'mnemoai':
        with backend.open(MemoryScope('fictional-user', 'drinks-assistant')) as agent:
            return timed_reads(lambda: backend.retrieve(agent), count)
    return timed_reads(backend.search, count)


def timed_reads(search, count):
    mnemo.expect_context(search(), 1)
    values = []
    for _ in range(count):
        response, elapsed = milliseconds(search)
        mnemo.expect_context(response, 1)
        values.append(elapsed)
    return values


def storage(backend, implementation, state):
    if implementation == 'mnemoai':
        inventory = backend.store.inventory()
        with backend.open(mnemo.OTHER_USER) as other:
            other_scope = backend.inspect(other.session_id)
        scopes = (state, other_scope)
        return dict(database_bytes=inventory['registry_bytes'],
                    live_database_bytes=sum(s['storage']['total_sqlite_bytes'] for s in scopes),
                    embedding_bytes=sum(s['storage']['embedding_bytes'] for s in scopes),
                    history_image_bytes=sum(r['history_image_bytes'] for r in inventory['sessions']),
                    history_accounted_bytes=sum(s['limits']['history_bytes'] for s in scopes),
                    receipt_metadata_bytes=sum(r['receipt_bytes'] for r in inventory['sessions']),
                    journal_bytes=inventory['journal_bytes'])
    if implementation == 'sqlite':
        return backend.sizes()
    # Qdrant's internal VECTOR encoding is provider-specific. Report actual files.
    return dict(history_database_bytes=Path(backend.store.config.history_db_path).stat().st_size)


def worker(args, evidence):
    module = IMPLEMENTATIONS[args.worker]
    root = args.work_dir
    root.mkdir(parents=True, exist_ok=True)
    if args.worker == 'mem0':
        module.configure_process(root)
        encoder = None
        model_ms = None
    else:
        encoder, model_ms = milliseconds(lambda: LocalEncoder(local_files_only=True))
    results = []
    for i in range(args.runs):
        directory = root / f'trial-{i}'
        directory.mkdir(exist_ok=True)
        if args.worker == 'mem0':
            initialize = lambda: module.Mem0Reference(directory, args.mem0_model_dir, args.ollama_model)
        else:
            cls = module.MnemoRecovery if args.worker == 'mnemoai' else module.SQLiteReference
            initialize = lambda: cls(directory, encoder)
        backend, instance_ms = milliseconds(initialize)
        if args.stage == 'prepare':
            result = module.prepare(backend)
        elif args.stage == 'recover':
            result = module.recover(backend, evidence[i]['result'])
        else:
            result = module.verify(backend)
            result['storage'] = storage(backend, args.worker, result['persisted'])
            result['files'] = files(directory)
            result['warm_query_ms'] = measure_reads(backend, args.worker, args.warm_queries)
        results.append(dict(initialize_ms=instance_ms, result=result))
    embedding = []
    if encoder is not None:
        encoder.embed(mnemo.QUESTION)
        for _ in range(args.warm_queries):
            _, elapsed = milliseconds(lambda: encoder.embed(mnemo.QUESTION))
            embedding.append(elapsed)
    return dict(model_initialization_ms=model_ms, embedding_only_ms=embedding, trials=results,
                shared_files={name: value for name, value in files(root).items() if not name.startswith('trial-')})


def stage_call(args, engine, directory, stage, evidence=None):
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', engine, '--stage', stage,
           '--work-dir', str(directory), '--runs', str(args.runs), '--warm-queries', str(args.warm_queries)]
    if args.mem0_model_dir:
        cmd.extend(('--mem0-model-dir', args.mem0_model_dir))
    if args.ollama_model:
        cmd.extend(('--ollama-model', args.ollama_model))
    run, elapsed = milliseconds(lambda: subprocess.run(cmd, input=json.dumps(evidence),
                                                       text=True, capture_output=True))
    if run.returncode:
        raise RuntimeError(f'{engine} {stage} failed:\n{run.stderr}')
    return dict(json.loads(run.stdout), worker_wall_ms=elapsed)


def line_count(symbol):
    return sum(bool(line.strip()) and not line.lstrip().startswith('#') for line in inspect.getsource(symbol).splitlines())


def compare(args, engine, directory):
    prepare = stage_call(args, engine, directory, 'prepare')
    repair = stage_call(args, engine, directory, 'recover', prepare['trials'])
    verify = stage_call(args, engine, directory, 'verify')
    passed = [row['result'] for row in verify['trials']]
    fixed = [row['result'] for row in repair['trials']]
    for state, correction in zip(passed, fixed):
        mnemo.require(state['persisted']['memories'] == correction['restored']['memories'],
                      'Fresh process did not reopen the restored records')
        if engine == 'mnemoai':
            mnemo.require(state['reopened_version'] == correction['restored']['version'],
                          'Fresh process opened a different revision')
    module = IMPLEMENTATIONS[engine]
    wrapper = {'mnemoai': mnemo.MnemoRecovery, 'sqlite': reference.SQLiteReference,
               'mem0': mem0.Mem0Reference}[engine]
    embeddings = [value for run in (prepare, repair, verify) for value in run['embedding_only_ms']]
    return dict(
        status='PASS', completed=args.runs,
        version=metadata.version('mem0ai') if engine == 'mem0' else
        (metadata.version('mnemoai') if engine == 'mnemoai' else sqlite3.sqlite_version),
        warm_query=distribution([ms for row in passed for ms in row['warm_query_ms']]),
        first_query_for_each_scope_after_restart=distribution([row['first_query_after_restart_ms'] for row in passed]),
        recovery=distribution([row['recovery_ms'] for row in fixed]),
        embedding_only=distribution(embeddings) if embeddings else None,
        cold_model_initialization_ms=[run['model_initialization_ms'] for run in (prepare, repair, verify)],
        adapter_construction=distribution([row['initialize_ms'] for run in (prepare, repair, verify) for row in run['trials']]),
        child_wall_ms={name: run['worker_wall_ms'] for name, run in
                       (('prepare', prepare), ('recover', repair), ('verify', verify))},
        storage=[dict(**row['storage'], files=row['files'], total_persisted_bytes=sum(row['files'].values()))
                 for row in passed],
        shared_files=verify['shared_files'],
        code_lines=dict(application_adapter=line_count(wrapper), scenario_repair_function=line_count(module.recover)),
        exemplar=dict(incident=prepare['trials'][0]['result'], repair=fixed[0],
                      verified={key: value for key, value in passed[0].items() if key != 'warm_query_ms'}),
    )


def mem0_blocker(args):
    try:
        metadata.version('mem0ai')
    except metadata.PackageNotFoundError:
        return 'mem0ai is absent from this Python environment'
    if not args.mem0_model_dir or not args.ollama_model:
        return 'Use --mem0-model-dir with the pinned local MiniLM snapshot and --ollama-model with a local model'
    return None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path)
    cli.add_argument('--backend', choices=(*IMPLEMENTATIONS, 'all'), default='all')
    cli.add_argument('--runs', type=int, default=5)
    cli.add_argument('--warm-queries', type=int, default=12)
    cli.add_argument('--mem0-model-dir')
    cli.add_argument('--ollama-model')
    cli.add_argument('--worker', choices=IMPLEMENTATIONS, help=argparse.SUPPRESS)
    cli.add_argument('--stage', choices=('prepare', 'recover', 'verify'), help=argparse.SUPPRESS)
    cli.add_argument('--work-dir', type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        with redirect_stdout(sys.stderr):
            result = worker(args, json.load(sys.stdin))
        print(json.dumps(result))
        return
    if not args.output or args.output.exists() or min(args.runs, args.warm_queries) < 1:
        cli.error('Choose a new --output file and positive repetition counts')
    results = {}
    failures = False
    with TemporaryDirectory(prefix='recovery-comparison-') as temporary:
        for engine in IMPLEMENTATIONS if args.backend == 'all' else (args.backend,):
            blocker = mem0_blocker(args) if engine == 'mem0' else None
            if blocker:
                results[engine] = dict(status='NOT RUN', reason=blocker)
                continue
            try:
                results[engine] = compare(args, engine, Path(temporary) / engine)
            except RuntimeError as exc:
                results[engine] = dict(status='FAILED', reason=str(exc))
                failures = True
            print(engine, results[engine]['status'], flush=True)
    result = dict(environment=dict(python=platform.python_version(), platform=platform.platform(),
                                  sqlite=sqlite3.sqlite_version, encoder=LocalEncoder.identity,
                                  numpy=metadata.version('numpy'), sentence_transformers=metadata.version('sentence-transformers'),
                                  model_answer_inference=False, runs=args.runs, warm_queries_per_scope=args.warm_queries),
                  question=mnemo.QUESTION, implementations=results)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
