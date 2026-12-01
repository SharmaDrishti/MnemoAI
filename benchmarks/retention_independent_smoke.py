"""Short, frozen retention check on four previously approved development histories."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import mmap
from pathlib import Path
import re
import sqlite3
from time import perf_counter

import numpy as np

import automatic_retention as automatic
from diverse_retention import Diversity, MODES
from dormant_recall import CachedEncoder, DormantPrototype, inventory, observe
from mnemoai.configuration import ConfigurableMemory, stable_config
from mnemoai.embeddings import MODEL_REVISION
from mnemoai.stage_a_units import make_units
from release_validation import parse_date

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_INDICES = (65, 66, 67, 68)
ACTIVE = 250_000
TOTAL = 1_200_000
PROBE_TOTAL = 196_608


def approved_records():
    data = ROOT / 'data'
    manifest = json.loads((data / 'splits/longmemeval_s_seed2027.json').read_text())
    identifiers = [manifest['development'][index] for index in DEVELOPMENT_INDICES]
    if len(set(identifiers)) != len(identifiers) or set(identifiers) & set(manifest['held_out']):
        raise ValueError('Invalid development selection')
    # Seek to exact approved IDs in the pinned file. Only these records are decoded.
    with (data / 'raw/longmemeval_s_cleaned.json').open('rb') as file, mmap.mmap(
            file.fileno(), 0, access=mmap.ACCESS_READ) as source:
        if hashlib.sha256(source).hexdigest() != manifest['source_sha256']:
            raise ValueError('Dataset checksum differs from the approved release')
        for identity in identifiers:
            key = rb'(?m)^        "question_id":\s*' + re.escape(json.dumps(identity).encode()) + rb'\s*,'
            match = re.search(key, source)
            if match is None:
                raise ValueError('Approved development record could not be located')
            start = source.rfind(b'\n    {', 0, match.start()) + len(b'\n    ')
            end = source.find(b'\n    }', match.end())
            if start < len(b'\n    ') or end < 0:
                raise ValueError('Unexpected source format')
            record = json.loads(source[start:end + len(b'\n    }')])
            if record['question_id'] != identity:
                raise ValueError('Located record does not match the development selection')
            yield record


def inputs_for(record, cache, namespace):
    cutoff = parse_date(record['question_date'])
    inputs, source_by_id = [], {}
    sessions = zip(record['haystack_dates'], record['haystack_session_ids'], record['haystack_sessions'], strict=True)
    ordered = sorted(enumerate(sessions), key=lambda row: (parse_date(row[1][0]), row[0]))
    aliases = {}
    for occurrence, (_, (stamp, source, raw_turns)) in enumerate(ordered):
        when = parse_date(stamp)
        if when > cutoff:
            continue
        alias = aliases.setdefault(source, f'source-{len(aliases):05d}')
        source_by_id[alias] = source
        turns = [{key: turn[key] for key in ('role', 'content')} for turn in raw_turns]
        unit, = make_units('development-smoke', alias, occurrence, stamp, turns, 'session')
        digest = hashlib.sha256((namespace + unit.payload).encode()).hexdigest()
        row = cache.execute('SELECT value FROM vectors WHERE key=?', (digest,)).fetchone()
        if row is None:
            raise ValueError('Missing cached vector in the approved slice')
        vectors = np.frombuffer(row[0], dtype='<f4').reshape(-1, 384)
        inputs.append((unit, turns, vectors, when))
    return cutoff, inputs, source_by_id


def classifier_importance(classifier, vectors):
    score = classifier.probability(vectors)
    return score if score >= automatic.PRIORITY_THRESHOLD else 0.0


def external_trial(inputs, cutoff, mode, classifier, query, query_vector, gold, source_by_id):
    config = stable_config(active_bytes=ACTIVE, total_bytes=TOTAL, compact_dormant=True)
    engine = ConfigurableMemory.create(config, None, archive_policy='fifo' if mode == 'fifo' else 'strength')
    diversity = Diversity()
    try:
        DormantPrototype(engine, semantic=True, rerank=True)
        if mode in ('classifier_with_reserve', 'classifier_with_diversity'):
            choose = diversity.choose if mode == 'classifier_with_diversity' else None
            engine._enforce_total = lambda: automatic.enforce_reserve(engine, choose)
        for seq, (unit, turns, vectors, when) in enumerate(inputs):
            importance = 0.0 if mode == 'fifo' else classifier_importance(classifier, vectors)
            engine.add(seq, unit, vectors.tolist(), turns, now=when, importance=importance)
        engine.refresh(cutoff)
        aliases = {row[0] for row in engine.db.execute('SELECT source_id FROM sessions')}
        start = perf_counter()
        out = engine.search(query, query_vector)
        elapsed = (perf_counter() - start) * 1000
        result_sources = [source_by_id[row['row']['source_id']] for row in out['results']]
        retained = {source_by_id[alias] for alias in aliases}
        sizes = engine.sizes()
        if sizes['active_index_bytes'] > ACTIVE or sizes['total_sqlite_bytes'] > TOTAL or out['output_bytes'] > 8_000:
            raise AssertionError('A policy exceeded the matched limits')
        return dict(evidence_sources=len(gold), retained_evidence=len(gold & retained),
                    returned_evidence=len(gold.intersection(result_sources)),
                    first_source_is_evidence=bool(result_sources and result_sources[0] in gold),
                    live_sqlite_bytes=sizes['total_sqlite_bytes'], search_ms=elapsed,
                    priority_exclusions=diversity.demoted_priorities)
    finally:
        engine.close()


def external(encoder, classifier):
    rows = {mode: [] for mode in MODES}
    cache_path = ROOT / 'data/cache/stage_a_correction_embeddings.sqlite'
    namespace = f'{MODEL_REVISION}|token-windows-v1|{encoder.encoder.model.max_seq_length}|f32|384|'
    cache = sqlite3.connect(cache_path.as_uri() + '?mode=ro', uri=True)
    try:
        for index, record in enumerate(approved_records()):
            cutoff, inputs, aliases = inputs_for(record, cache, namespace)
            query = record['question'].strip()
            query_vector = encoder.embed(query)
            gold = set(record['answer_session_ids'])
            order = MODES[index:] + MODES[:index]
            for mode in order:
                rows[mode].append(external_trial(inputs, cutoff, mode, classifier, query, query_vector, gold, aliases))
            print(f'Development history {index + 1}/4', flush=True)
    finally:
        cache.close()
    return {mode: dict(histories=len(metrics), with_expected_sources=sum(bool(row['evidence_sources']) for row in metrics),
                       evidence_sources=sum(row['evidence_sources'] for row in metrics),
                       retained_evidence=sum(row['retained_evidence'] for row in metrics),
                       returned_evidence=sum(row['returned_evidence'] for row in metrics),
                       first_source_is_evidence=sum(row['first_source_is_evidence'] for row in metrics),
                       max_live_sqlite_bytes=max(row['live_sqlite_bytes'] for row in metrics),
                       mean_search_ms=sum(row['search_ms'] for row in metrics) / len(metrics),
                       priority_exclusions=sum(row['priority_exclusions'] for row in metrics))
            for mode, metrics in rows.items()}


def distinct_probe(encoder, classifier):
    # A controlled failure-mode check, separate from the external conversations.
    settings = ((118, 24), (119, 19), (120, 12))
    texts = [f'The classroom projector in room {room} always needs the {volts}-volt adapter.'
             for room, volts in settings]
    questions = [('distinct', f'What adapter voltage does the projector in room {room} need?', f'projector-{room}')
                 for room, _ in settings]
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    values = [(f'projector-{room}', text) for (room, _), text in zip(settings, texts, strict=True)]
    for index in range(61):
        statement = ('I filed yesterday’s delivery form.' if index % 2 else 'The clerk put the carton by reception.')
        values.append((f'log-{index}', f'{statement} This was log entry {1300 + index}.'))
    notes = [(name, text, start + timedelta(days=index)) for index, (name, text) in enumerate(values)]
    vectors = np.vstack([automatic.features(encoder.embed_chunks('user: ' + text)) for text in texts])
    similarities = vectors @ vectors.T

    results = {}
    for mode in MODES:
        encoder.replay_ingestion = True
        diversity = Diversity()
        selected = 'classifier_with_reserve' if mode == 'classifier_with_diversity' else mode
        callback = diversity.choose if mode == 'classifier_with_diversity' else None
        core, rejected, scored = automatic.prepare(notes, PROBE_TOTAL, selected, encoder, classifier,
                                                  choose_priority=callback)
        with core:
            encoder.replay_ingestion = False
            state = inventory(core)
            checkpoint = core._checkpoint()
            observed = [observe(core, question, state, checkpoint) for question in questions]
            if rejected or any(row['after_search_bytes'] > PROBE_TOTAL for row in observed):
                raise AssertionError('Unmatched caps or rejections in the probe')
            results[mode] = dict(retained=sum(row['status'] != 'removed' for row in observed),
                                 found=sum(row['hit'] for row in observed),
                                 first=sum(row['first'] for row in observed),
                                 classified_high=sum(score >= automatic.PRIORITY_THRESHOLD for score, _ in scored[:3]))
    return dict(important_distinct_facts=3, minimum_pair_similarity=float(min(similarities[np.triu_indices(3, 1)])),
                modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    encoder = CachedEncoder()
    classifier = automatic.ImportanceClassifier(encoder)
    report = dict(development_indices=DEVELOPMENT_INDICES, active_bytes=ACTIVE, live_sqlite_bytes=TOTAL,
                  probe_live_sqlite_bytes=PROBE_TOTAL, encoder=encoder.identity, modes=external(encoder, classifier),
                  distinct_similar_notes=distinct_probe(encoder, classifier))
    with args.output.open('x') as out:
        json.dump(report, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
