"""Profile the pinned release slice without overwriting any release artifacts."""
import argparse
from collections import Counter
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from release_validation import (CognitiveConfig, CognitiveMemory, EmbeddingCache,
                                SentenceTransformerEmbedder, chunks, clipped_spans,
                                coverage_metrics, make_units, parse_date)


def prepare(record, cache):
    cutoff = parse_date(record['question_date'])
    groups = zip(record['haystack_dates'], record['haystack_session_ids'], record['haystack_sessions'])
    ordered = sorted(enumerate(groups), key=lambda entry: (parse_date(entry[1][0]), entry[0]))
    inputs, marked = [], []
    for occurrence, (_, (date, session, turns)) in enumerate(ordered):
        marked.extend((session, occurrence, i, turn['content'])
                      for i, turn in enumerate(turns) if turn.get('has_answer') is True)
        when = parse_date(date)
        if when <= cutoff:
            unit = make_units(record['question_id'], session, occurrence, date, turns, 'session')[0]
            row = cache.db.execute('SELECT value FROM vectors WHERE key=?', (cache._key(unit.payload),)).fetchone()
            if row is None:
                raise ValueError('A pinned ingestion vector is missing from the local cache')
            vectors = np.frombuffer(row[0], dtype='<f4').reshape(-1, cache.width).tolist()
            inputs.append((unit, turns, vectors, when))
    return cutoff, inputs, marked


def replay(record, cache, model, profiler):
    cutoff, inputs, marked = prepare(record, cache)
    query = record['question'].strip()
    vector = model.embed(query)

    def encode(text):
        parts = chunks(text, model.model.tokenizer, model.model.max_seq_length)
        return model.model.encode(parts, batch_size=32, convert_to_numpy=True, show_progress_bar=False).tolist()

    for compact in (False, True):
        config = CognitiveConfig(250000, 1600000, mode='reversible', admission='fifo',
                                 compact_dormant=compact, reinforcement=False, fallback_limit=3)
        image_source = CognitiveMemory(config, encode)
        try:
            for seq, (unit, turns, vectors, when) in enumerate(inputs):
                image_source.add(seq, unit, vectors, turns, now=when)
            image_source.refresh(cutoff)
            image = image_source.db.serialize()
            kept = image_source._rows(regenerate=False)
        finally:
            image_source.close()

        def search(profiling=False):
            store = CognitiveMemory(config, encode)
            try:
                store.db.deserialize(image)
                store.db.execute('PRAGMA foreign_keys=ON')
                store.now = cutoff
                before = time.perf_counter()
                out = profiler[compact].runcall(store.search, query, vector) if profiling else store.search(query, vector)
                seconds = time.perf_counter() - before
                budget = store.sizes()
                if budget['active_index_bytes'] > 250000 or budget['total_sqlite_bytes'] > 1600000 or out['output_bytes'] > 8000:
                    raise AssertionError('Budget violation in replay')
                events = Counter(event['type'] for event in store.events())
                return out, seconds, budget, events
            finally:
                store.close()

        timed = [search() for _ in range(3)]
        search(profiling=True)
        out, _, budget, events = timed[0]
        gold = set(record['answer_session_ids'])
        eligible = bool(gold) and not record['question_id'].endswith('_abs')
        spans = [span for fragment in out['results'] for span in clipped_spans(fragment)]
        windows = [(fragment['row']['memory_id'], fragment['start'], fragment['end'],
                    hashlib.sha256(fragment['text'].encode()).hexdigest(), clipped_spans(fragment)) for fragment in out['results']]
        stable = {
            'windows': windows, 'retained': [row['memory_id'] for row in kept],
            'fallback': out['fallback'], 'fallback_reasons': out['fallback_reasons'], 'recovered_ids': out['recovered_ids'],
            'regeneration_count': out['regeneration_count'], 'events': events, 'budget': budget,
            'session_retention': len({r['source_id'] for r in kept} & gold) / len(gold) if eligible else None,
            'session_retrieval': len({f['row']['source_id'] for f in out['results']} & gold) / len(gold) if eligible else None,
            'coverage': coverage_metrics(spans, marked)['partial'] if eligible and marked else None,
        }
        phase_keys = ('active_search_seconds', 'fallback_lookup_seconds', 'final_ranking_seconds',
                      'event_budget_seconds', 'regeneration_seconds')
        yield {'compact': compact, 'stable': stable, 'timing': [t[1] for t in timed],
               'phases': {key: statistics.median(t[0][key] for t in timed) for key in phase_keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    raw = (ROOT / 'data/raw/longmemeval_s_cleaned.json').read_bytes()
    manifest = json.loads((ROOT / 'data/splits/longmemeval_s_seed2027.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['source_sha256']:
        raise ValueError('Dataset checksum mismatch')
    ids = manifest['development'][65:78]
    selected = set(ids)
    records = {r['question_id']: r for r in json.loads(raw) if r['question_id'] in selected}
    del raw
    model = SentenceTransformerEmbedder(local_files_only=True)
    model.embed('Warm up the fixed local inference path.')
    cache = EmbeddingCache(ROOT / 'data/cache/stage_a_correction_embeddings.sqlite', model)
    profiles = {compact: cProfile.Profile() for compact in (False, True)}
    try:
        with (args.output / 'pairs.jsonl').open('x') as handle:
            for identity in ids:
                pair = list(replay(records[identity], cache, model, profiles))
                handle.write(json.dumps(pair, sort_keys=True) + '\n')
                handle.flush()
                print(f'Completed {len(pair)} configurations', flush=True)
        for compact, profile in profiles.items():
            with (args.output / ('compact.txt' if compact else 'noncompact.txt')).open('x') as handle:
                pstats.Stats(profile, stream=handle).strip_dirs().sort_stats('cumulative').print_stats()
    finally:
        cache.close()


if __name__ == '__main__':
    main()
