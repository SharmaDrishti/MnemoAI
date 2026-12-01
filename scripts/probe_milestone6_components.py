"""Isolate exact cache reuse, rank preparation and checkpoint encoding."""
import argparse
import ast
from dataclasses import asdict
from inspect import getsource
from textwrap import dedent
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from profile_milestone6 import QUERY_ACTIVE, QUERY_DORMANT, QUERY_MISS, ROOT, imports, summary, timed


def load_original(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired(original, optimized, iterations):
    earlier, later = [], []
    for index in range(iterations):
        if index % 2:
            _, b = timed(optimized)
            _, a = timed(original)
        else:
            _, a = timed(original)
            _, b = timed(optimized)
        earlier.append(a)
        later.append(b)
    return {'original': summary(earlier), 'optimized': summary(later)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--diagnostics-only', action='store_true')
    args = parser.parse_args()
    imports(ROOT)
    from mnemoai import MnemoCore, SessionStore
    from mnemoai.core import LocalEncoder
    from mnemoai.session_codec import encode_session
    from mnemoai.reversible import ReversibleMemory
    from mnemoai.stage_a_correction import _prepare_windows, _rank_windows, _unit_scores

    encoder = LocalEncoder(local_files_only=True)
    opts = dict(embedder=encoder, encoder_id=encoder.identity)
    vector = encoder.embed(QUERY_DORMANT)
    if args.diagnostics_only:
        path = args.fixtures / 'large-1.sqlite'
        tree = ast.parse(dedent(getsource(ReversibleMemory.search)))
        keyword_sql, = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                        and isinstance(node.value, str) and 'keyword_index MATCH' in node.value]
        params = ('"beacon" OR "calibration" OR "obsidian"', 3)
        with MnemoCore.load(path, **opts) as core:
            plan = [row[3] for row in core.db.execute('EXPLAIN QUERY PLAN ' + keyword_sql, params)]
            keyword = lambda: core.db.execute(keyword_sql, params).fetchall()
            candidates = keyword()
            response = core.search(QUERY_DORMANT)
            serialization = lambda: json.dumps(asdict(response)).encode('utf-8')
            report = {
                'warm_query_encoding_ms': {name: summary([timed(encoder.embed, query)[1] for _ in range(20)])
                                           for name, query in [('active', QUERY_ACTIVE), ('recovery', QUERY_DORMANT),
                                                               ('miss', QUERY_MISS)]},
                'fts_ms': summary([timed(keyword)[1] for _ in range(40)]),
                'fts_plan': plan, 'candidate_count': len(candidates),
                'response_serialization_ms': summary([timed(serialization)[1] for _ in range(40)]),
                'response_bytes': len(serialization()),
            }
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2)
        return
    report = {'cache': {}}
    for label in ('small', 'large'):
        path = args.fixtures / f'{label}-1.sqlite'
        with MnemoCore.load(path, **opts) as original, MnemoCore.load(
                path, regeneration_cache_bytes=64_000, **opts) as cached:
            def old_search():
                return original.search(QUERY_DORMANT)

            def cache_search():
                return cached.search(QUERY_DORMANT)

            a, a_ms = timed(old_search)
            b, b_ms = timed(cache_search)
            assert a.results == b.results and a.regeneration_count == b.regeneration_count
            samples = paired(old_search, cache_search, 20)
            final_a, final_b = old_search(), cache_search()
            assert final_a.results == final_b.results and final_a.fallback_reasons == final_b.fallback_reasons
            report['cache'][label] = {'first_ms': [a_ms, b_ms], 'warm': samples,
                                      'regenerations': [final_a.regeneration_count, final_b.regeneration_count],
                                      'cache': cached.regeneration_cache_status(),
                                      'storage': [original.stats(), cached.stats()]}

    legacy = load_original('legacy_rank', args.original / 'src/mnemoai/stage_a_correction.py')
    codec = load_original('mnemoai._legacy_codec', args.original / 'src/mnemoai/session_codec.py')
    path = args.fixtures / 'large-1.sqlite'
    with MnemoCore.load(path, **opts) as core:
        active = core._engine._rows(status='active')
        dormant = core._engine._rows(status='dormant', regenerate=False)[:3]
        old_scores = _unit_scores(active, vector)
        all_scores = old_scores + [0.25] * len(dormant)

        def old_rank():
            legacy._rank_windows(active, QUERY_DORMANT, old_scores)
            return legacy._rank_windows(active + dormant, QUERY_DORMANT, all_scores)

        def new_rank():
            prepared = _prepare_windows(active)
            _rank_windows(active, QUERY_DORMANT, old_scores, prepared=prepared)
            return _rank_windows(active + dormant, QUERY_DORMANT, all_scores,
                                 prepared=prepared + _prepare_windows(dormant))

        assert old_rank() == new_rank()
        report['rank'] = paired(old_rank, new_rank, 100)
        with TemporaryDirectory() as tmp:
            store = SessionStore(tmp)
            identity = store.create(core)
            for _ in range(3):
                with store.open(identity, **opts) as current:
                    current.search(QUERY_ACTIVE)
            with store.open(identity, write=False, **opts) as current:
                old_encode = lambda: codec.encode_session(current)
                new_encode = lambda: encode_session(current)
                assert old_encode() == new_encode()
                report['checkpoint'] = paired(old_encode, new_encode, 40)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
