"""Run a fixed development comparison with simple SQLite alternatives and dormant INT8."""
import argparse
from collections import Counter
import hashlib
import json
import math
import platform
import sqlite3
import statistics
import struct
import time

from profile_search import ROOT, prepare
from release_validation import (
    CognitiveConfig, CognitiveMemory, EmbeddingCache, SentenceTransformerEmbedder,
    MODEL_REVISION, chunks, coverage_metrics,
)
import numpy as np

from mnemoai.stage_a_correction import clipped_spans, tokens, windows, _rank_windows, _unit_scores

ACTIVE = 250_000
TOTAL = 1_600_000
MODES = ('plain_dense', 'fts5', 'noncompact', 'compact', 'dormant_int8')
CODEC = struct.Struct('<4sH')
MAGIC = b'MQ01'
WIDTH = 384


def quantize(blob):
    """Maximum-absolute per-vector calibration v1. No cross-vector calibration."""
    if len(blob) < 4 or struct.unpack_from('<I', blob)[0] != WIDTH:
        raise ValueError('Expected 384-dimensional FP32 vectors')
    vectors = np.frombuffer(blob, dtype='<f4', offset=4).reshape(-1, WIDTH)
    if not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError('Expected finite nonempty vectors')
    scales = (np.max(np.abs(vectors), axis=1) / 127).astype('<f4')
    scales[scales == 0] = 1
    codes = np.clip(np.rint(vectors / scales[:, None]), -127, 127).astype('i1')
    return CODEC.pack(MAGIC, len(codes)) + scales.tobytes() + codes.tobytes()


def dequantize(blob):
    magic, count = CODEC.unpack_from(blob)
    if magic != MAGIC or not count or len(blob) != CODEC.size + count * (WIDTH + 4):
        raise ValueError('Invalid dormant INT8 v1 payload')
    scales = np.frombuffer(blob, dtype='<f4', count=count, offset=CODEC.size)
    codes = np.frombuffer(blob, dtype='i1', offset=CODEC.size + count * 4).reshape(count, WIDTH)
    if not np.isfinite(scales).all() or np.any(scales <= 0) or np.any(codes == -128):
        raise ValueError('Invalid dormant INT8 v1 calibration')
    return struct.pack('<I', WIDTH) + (codes * scales[:, None]).astype('<f4', copy=False).tobytes()


class QuantizedDormant(CognitiveMemory):
    """Benchmark-only archive codec. Public snapshots never use this format."""

    def _compact(self, memory_id):
        blob = self.db.execute(
            'SELECT value FROM units JOIN embeddings ON digest=embedding_key WHERE memory_id=?',
            (memory_id,)).fetchone()[0]
        encoded = quantize(blob)
        digest = hashlib.sha256(encoded).hexdigest()
        self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?)', (digest, encoded))
        self.db.execute('UPDATE units SET embedding_key=? WHERE memory_id=?', (digest, memory_id))
        self.store._cleanup()

    def _rows(self, status=None, ids=None, *, regenerate=True):
        rows = super()._rows(status, ids, regenerate=regenerate)
        if regenerate and status != 'active':
            for row in rows:
                blob = row['embedding']
                if blob.startswith(MAGIC):
                    row['embedding'] = dequantize(blob)
        return rows


def physical(db):
    return db.execute('PRAGMA page_count').fetchone()[0] * db.execute('PRAGMA page_size').fetchone()[0]


class SimpleSQLite:
    """FIFO SQLite alternatives with explicit provenance and actual SQLite pages."""

    def __init__(self, mode, budget=TOTAL, path=':memory:'):
        self.mode = mode
        self.budget = budget
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS source (seq INTEGER PRIMARY KEY, payload TEXT, provenance TEXT, vector BLOB)')
        if mode == 'fts5':
            self.db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS lookup USING fts5(body, seq UNINDEXED, start UNINDEXED, end UNINDEXED)')

    def add(self, seq, row, vectors):
        payload = row['payload']
        vector = struct.pack('<I', WIDTH) + np.asarray(vectors, dtype='<f4').tobytes() if self.mode == 'plain_dense' else b''
        # Store original payload only once. The JSON carries source coordinates.
        provenance = {k: v for k, v in row.items() if k != 'payload'}
        self.db.execute('INSERT INTO source VALUES (?,?,?,?)', (seq, payload, json.dumps(provenance), vector))
        if self.mode == 'fts5':
            self.db.executemany('INSERT INTO lookup VALUES (?,?,?,?)',
                                [(body, seq, a, b) for a, b, body in windows(payload)])
        self.db.commit()
        if physical(self.db) > self.budget:
            self.db.execute('VACUUM')
        while physical(self.db) > self.budget:
            victim = self.db.execute('SELECT min(seq) FROM source').fetchone()[0]
            if victim is None:
                raise ValueError('Budget cannot fit the SQLite schema')
            if self.mode == 'fts5':
                self.db.execute('DELETE FROM lookup WHERE seq=?', (victim,))
            self.db.execute('DELETE FROM source WHERE seq=?', (victim,))
            self.db.commit()
            self.db.execute('VACUUM')

    @staticmethod
    def row(values):
        payload, provenance, blob = values
        return dict(json.loads(provenance), payload=payload, embedding=blob)

    def retained(self):
        return [json.loads(row[0]) for row in self.db.execute('SELECT provenance FROM source ORDER BY seq')]

    def search(self, query, vector):
        if self.mode == 'plain_dense':
            rows = [self.row(row) for row in self.db.execute('SELECT payload,provenance,vector FROM source ORDER BY seq')]
            return _rank_windows(rows, query, _unit_scores(rows, np.asarray(vector)))[0]
        terms = sorted(set(tokens(query)))
        if not terms:
            return []
        expression = ' OR '.join(f'"{term}"' for term in terms)
        matches = self.db.execute('''
            SELECT source.payload,source.provenance,source.vector,lookup.start,lookup.end
            FROM lookup JOIN source ON source.seq=lookup.seq WHERE lookup MATCH ?
            ORDER BY bm25(lookup),source.seq,lookup.start LIMIT 5''', (expression,))
        results = []
        for payload, source, blob, a, b in matches:
            row = self.row((payload, source, blob))
            results.append(dict(row=row, start=a, end=b, text=payload[a:b]))
        return results


def source_row(unit, seq):
    spans = []
    cursor = 0
    for span in unit.spans:
        start = cursor + len(span.speaker) + 2
        end = start + span.end - span.start
        spans.append(dict(session_id=span.session_id, occurrence=span.occurrence,
                          turn_index=span.turn_index, start=span.start, end=span.end,
                          payload_start=start, payload_end=end, speaker=span.speaker,
                          timestamp=span.timestamp, relation=span.relation))
        cursor = end + 1
    return dict(seq=seq, memory_id=unit.memory_id, source_id=unit.session_id,
                payload=unit.payload, spans=spans)


def score(results, retained, record, marked):
    gold = set(record['answer_session_ids'])
    eligible = bool(gold) and not record['question_id'].endswith('_abs')
    return dict(
        evidence=len({f['row']['source_id'] for f in results} & gold)/len(gold) if eligible else None,
        retained=len({r['source_id'] for r in retained} & gold)/len(gold) if eligible else None,
        coverage=coverage_metrics([span for f in results for span in clipped_spans(f)], marked)['partial']
        if eligible and marked else None,
        ranked=[(f['row']['memory_id'], f['start'], f['end']) for f in results],
    )


def distribution(values):
    return dict(mean=statistics.mean(values), p50=statistics.median(values),
                p95=sorted(values)[math.ceil(len(values)*.95)-1]) if values else None


def replay_mode(mode, inputs, cutoff, query, vector, encode):
    simple = mode in ('plain_dense', 'fts5')
    cls = QuantizedDormant if mode == 'dormant_int8' else CognitiveMemory
    config = CognitiveConfig(ACTIVE, TOTAL, mode='reversible', admission='fifo',
                             compact_dormant=mode != 'noncompact', reinforcement=False, fallback_limit=3)

    def fresh():
        return SimpleSQLite(mode) if simple else cls(config, encode)

    memory = fresh()
    try:
        for seq, (unit, turns, vectors, when) in enumerate(inputs):
            if simple:
                memory.add(seq, source_row(unit, seq), vectors)
            else:
                memory.add(seq, unit, vectors, turns, now=when)
        if not simple:
            memory.refresh(cutoff)
        image = memory.db.serialize()
        kept = memory.retained() if simple else memory._rows(regenerate=False)
    finally:
        memory.db.close()
    trials = []
    for _ in range(3):
        memory = fresh()
        try:
            memory.db.deserialize(image)
            if not simple:
                memory.db.execute('PRAGMA foreign_keys=ON')
                memory.now = cutoff
            before = time.perf_counter()
            out = memory.search(query, vector)
            elapsed = (time.perf_counter() - before) * 1000
            results = out if simple else out['results']
            sizes = (dict(total_sqlite_bytes=physical(memory.db), embedding_bytes=memory.db.execute(
                'SELECT coalesce(sum(length(vector)),0) FROM source').fetchone()[0]) if simple else memory.sizes())
            assert sizes['total_sqlite_bytes'] <= TOTAL and sizes.get('active_index_bytes', 0) <= ACTIVE
            assert len(results) <= 5 and sum(len(f['text'].encode()) for f in results) <= 8000
            trials.append((elapsed, results, sizes, {} if simple else out))
        finally:
            memory.db.close()
    elapsed, results, sizes, out = trials[0]
    return results, kept, dict(
        first_ms=elapsed, warm_ms=statistics.median(t[0] for t in trials[1:]),
        engine_ms=statistics.median(t[0] for t in trials), sqlite_bytes=sizes['total_sqlite_bytes'],
        embedding_bytes=sizes['embedding_bytes'], dormant=sizes.get('dormant_sessions'),
        candidate_count=out.get('dormant_candidates'), regenerations=out.get('regeneration_count', 0),
        recovered=len(out.get('recovered_ids', ())),
        phases={key: statistics.median(t[3][key] * 1000 for t in trials) for key in (
            'active_search_seconds', 'fallback_lookup_seconds', 'final_ranking_seconds',
            'event_budget_seconds', 'regeneration_seconds') if key in out},
    )


def summarize(pairs):
    summary = {}
    compact_rows = [row['compact'] for row in pairs]
    recovery = [i for i, row in enumerate(compact_rows) if row['regenerations']]
    for mode in MODES:
        rows = [pair[mode] for pair in pairs]
        summary[mode] = {
            **{key: statistics.mean(values) if (values := [r[key] for r in rows if r[key] is not None]) else None
               for key in ('retained', 'evidence', 'coverage', 'sqlite_bytes', 'embedding_bytes', 'dormant')},
            **{key: distribution([r[key] for r in rows]) for key in ('engine_ms', 'warm_ms', 'first_ms')},
            'compact_regeneration_subset_ms': distribution([rows[i]['engine_ms'] for i in recovery]),
            'candidate_count': sum(r['candidate_count'] or 0 for r in rows),
            'regenerations': sum(r['regenerations'] for r in rows),
            'recovered': sum(r['recovered'] for r in rows),
            'identical_ranked_windows_to_compact': sum(r['ranked'] == base['ranked'] for r, base in zip(rows, compact_rows)),
            'phases_ms': {key: distribution([row['phases'][key] for row in rows]) for key in rows[0]['phases']},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    raw = (ROOT / 'data/raw/longmemeval_s_cleaned.json').read_bytes()
    manifest = json.loads((ROOT / 'data/splits/longmemeval_s_seed2027.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['source_sha256']:
        raise ValueError('Dataset checksum mismatch')
    ids = manifest['development'][65:78]
    selected = set(ids)
    records = {r['question_id']: r for r in json.loads(raw) if r['question_id'] in selected}
    del raw
    started = time.perf_counter()
    model = SentenceTransformerEmbedder(local_files_only=True)
    load_ms = (time.perf_counter() - started) * 1000
    cache = EmbeddingCache(ROOT / 'data/cache/stage_a_correction_embeddings.sqlite', model)

    def encode(payload):
        parts = chunks(payload, model.model.tokenizer, model.model.max_seq_length)
        return model.model.encode(parts, batch_size=32, convert_to_numpy=True, show_progress_bar=False).tolist()

    pairs, encodes = [], []
    try:
        with (output / 'pairs.jsonl').open('x') as handle:
            for index, identity in enumerate(ids):
                record = records[identity]
                cutoff, inputs, marked = prepare(record, cache)
                query = record['question'].strip()
                started = time.perf_counter()
                vector = model.embed(query)
                encodes.append((time.perf_counter() - started) * 1000)
                ordered = MODES[index % len(MODES):] + MODES[:index % len(MODES)]
                pair = {}
                for mode in ordered:
                    results, kept, stats = replay_mode(mode, inputs, cutoff, query, vector, encode)
                    pair[mode] = dict(stats, **score(results, kept, record, marked))
                handle.write(json.dumps(pair) + '\n')
                handle.flush()
                pairs.append(pair)
                print(f'{len(pairs)}/{len(ids)} matched histories', flush=True)
    finally:
        cache.close()
    summary = dict(histories=len(pairs), eligible=sum(row['compact']['evidence'] is not None for row in pairs),
                   compact_regeneration_histories=sum(bool(row['compact']['regenerations']) for row in pairs),
                   machine=platform.machine(), system=platform.platform(), model_revision=MODEL_REVISION,
                   sqlite=sqlite3.sqlite_version, active_cap=ACTIVE, sqlite_cap=TOTAL,
                   model_load_ms=load_ms, query_encoding_ms=distribution(encodes), modes=summarize(pairs))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
