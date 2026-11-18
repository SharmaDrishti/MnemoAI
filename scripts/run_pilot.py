#!/usr/bin/env python3
"""Run session-level retrieval pilot; evidence is isolated until scoring."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import Unlimited, FIFO, UniformDecay, RandomEviction, SalienceOnly, SemanticRedundancy
from mnemoai.evaluation import retrieval_metrics
from mnemoai.embeddings import SentenceTransformerEmbedder

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def parse_date(s):
    return datetime.strptime(s, '%Y/%m/%d (%a) %H:%M').replace(tzinfo=timezone.utc)


def content(session):
    # Whitelist only role and content: has_answer and all other labels are excluded.
    return '\n'.join(f"{turn['role']}: {turn['content']}" for turn in session)


def key(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class CacheEmbedder:
    def __init__(self, path, model):
        self.model = model
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS vectors (model TEXT, key TEXT, text TEXT, vector TEXT, PRIMARY KEY(model, key))')

    def prepare(self, texts):
        missing = {}
        for text in texts:
            k = key(text)
            if not self.db.execute('SELECT 1 FROM vectors WHERE model=? AND key=?', (MODEL, k)).fetchone():
                missing[k] = text
        items = list(missing.items())
        for start in range(0, len(items), 32):
            batch = items[start:start+32]
            vectors = self.model.model.encode([x[1] for x in batch], batch_size=32, convert_to_numpy=True, show_progress_bar=False)
            with self.db:
                self.db.executemany('INSERT OR IGNORE INTO vectors VALUES (?, ?, ?, ?)',
                                    [(MODEL, k, text, json.dumps(vector.tolist())) for (k, text), vector in zip(batch, vectors)])
            print(f'Embedded {min(start+len(batch),len(items))}/{len(items)} uncached texts', flush=True)
        return len(items)

    def embed(self, text):
        row = self.db.execute('SELECT vector FROM vectors WHERE model=? AND key=?', (MODEL, key(text))).fetchone()
        if row is None:
            raise ValueError('Text not precomputed in cache')
        return json.loads(row[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/raw/longmemeval_s_cleaned.json')
    p.add_argument('--splits', default='data/splits/longmemeval_s_seed2027.json')
    p.add_argument('--output', default='data/results/pilot.json')
    p.add_argument('--capacity', type=int, default=20)
    p.add_argument('--top-k', type=int, default=5)
    args = p.parse_args()
    raw = Path(args.data).read_bytes()
    split = json.loads(Path(args.splits).read_text())
    if hashlib.sha256(raw).hexdigest() != split['source_sha256']:
        raise ValueError('Dataset hash does not match split manifest')
    instances = {x['question_id']: x for x in json.loads(raw)}
    records = [instances[x] for x in split['pilot']]
    # Construct a strictly label-free input; labels are held separately for scoring.
    inputs, gold = [], {}
    for item in records:
        rows = sorted((row for row in zip(item['haystack_dates'], item['haystack_session_ids'], item['haystack_sessions'])
                       if parse_date(row[0]) <= parse_date(item['question_date'])), key=lambda x: parse_date(x[0]))
        inputs.append({'id': item['question_id'], 'question': item['question'],
                       'sessions': [(parse_date(d), sid, content(session)) for d, sid, session in rows]})
        gold[item['question_id']] = set(item['answer_session_ids'])
    del records, instances, raw
    cache_path = Path('data/cache/embeddings.sqlite')
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    model_start = time.perf_counter()
    model = SentenceTransformerEmbedder(local_files_only=True)
    load_seconds = time.perf_counter() - model_start
    cache = CacheEmbedder(str(cache_path), model)
    texts = [text for item in inputs for _, _, text in item['sessions']] + [x['question'] for x in inputs]
    started = time.perf_counter()
    missing = cache.prepare(texts)
    embedding_seconds = time.perf_counter() - started
    print(f'Cache prepared: {missing} new texts in {embedding_seconds:.2f}s', flush=True)
    results = {'dataset_sha256': split['source_sha256'], 'model': MODEL,
               'config': {'pilot_seed': split['seed'], 'capacity': args.capacity, 'top_k': args.top_k,
                          'granularity': 'session', 'decay_rate_per_day': 0.01,
                          'cutoff': 'exclude sessions later than question timestamp',
                          'session_embedding_note': 'model truncates long sessions to its maximum sequence length',
                          'abstention': 'excluded from evidence recall when gold evidence is empty or ID ends in _abs'},
               'shared': {'model_load_seconds': load_seconds, 'cache_prepare_seconds': embedding_seconds,
                          'uncached_texts': missing, 'cache_bytes': os.path.getsize(cache_path)}, 'policies': {}}
    for name, factory in [('unlimited', lambda: Unlimited()), ('fifo', lambda: FIFO(args.capacity)),
                          ('uniform_decay', lambda: UniformDecay(args.capacity, 0.01)),
                          ('random', lambda: RandomEviction(args.capacity, 2027)),
                          ('salience_length', lambda: SalienceOnly(args.capacity)),
                          ('semantic_redundancy', lambda: SemanticRedundancy(args.capacity))]:
        policy_start = time.perf_counter()
        details = []
        with tempfile.TemporaryDirectory() as tmp:
            for index, item in enumerate(inputs):
                clock = SimulationClock(item['sessions'][0][0])
                path = os.path.join(tmp, f'{index}.sqlite')
                ingest_start = time.perf_counter()
                with PersistentMemoryStore(path, cache, factory(), clock, embedding_space=MODEL) as store:
                    mapping = {}
                    for date, sid, text in item['sessions']:
                        clock.advance(date - clock.now())
                        # Label-free length proxy, bounded to [0,1]; not a validated importance score.
                        memory = store.add(text, salience=min(len(text.split()) / 2000, 1.0))
                        mapping[memory.id] = sid
                    ingestion = time.perf_counter() - ingest_start
                    retained = store.list_memories()
                    # Queries only enter after all retention decisions; scoring follows search.
                    query_start = time.perf_counter()
                    matches = store.search(item['question'], limit=args.top_k)
                    latency = time.perf_counter() - query_start
                    ranked = [mapping[x.memory.id] for x in matches]
                    retrieved = set(ranked)
                    evidence = gold[item['id']]
                    eligible = bool(evidence) and not item['id'].endswith('_abs')
                    details.append({'question_id': item['id'], 'eligible': eligible,
                                    'evidence_count': len(evidence) if eligible else 0,
                                    'metrics': retrieval_metrics(ranked, evidence) if eligible else None,
                                    'retention_ratio': len(retained) / len(item['sessions']),
                                    'evidence_found': len(evidence & retrieved) if eligible else 0,
                                    'hit': bool(evidence & retrieved) if eligible else None,
                                    'ingestion_seconds': ingestion, 'retrieval_seconds': latency,
                                    'active_memories': len(retained),
                                    'active_payload_bytes': sum(len(m.text.encode()) + len(json.dumps(m.embedding).encode()) for m in retained),
                                    'sqlite_file_bytes': os.path.getsize(path)})
                print(f'{name}: {index+1}/{len(inputs)}', flush=True)
        eligible = [x for x in details if x['eligible']]
        found = sum(x['evidence_found'] for x in eligible)
        total = sum(x['evidence_count'] for x in eligible)
        results['policies'][name] = {'macro_session_recall_at_k': sum(x['evidence_found']/x['evidence_count'] for x in eligible)/len(eligible) if eligible else None,
                                    'micro_session_recall_at_k': found/total if total else None,
                                    'hit_rate_at_k': sum(x['hit'] for x in eligible)/len(eligible) if eligible else None,
                                    'eligible_questions': len(eligible), 'total_questions': len(details),
                                    'mean_metrics': {k: sum(x['metrics'][k] for x in eligible) / len(eligible) for k in ('recall_at_1','recall_at_5','mrr','ndcg_at_5')} if eligible else {},
                                    'mean_retention_ratio': sum(x['retention_ratio'] for x in details) / len(details),
                                    'mean_retrieval_ms': 1000*sum(x['retrieval_seconds'] for x in details)/len(details),
                                    'mean_ingestion_seconds': sum(x['ingestion_seconds'] for x in details)/len(details),
                                    'total_policy_seconds': time.perf_counter()-policy_start,
                                    'mean_active_memories': sum(x['active_memories'] for x in details)/len(details),
                                    'mean_active_payload_bytes': sum(x['active_payload_bytes'] for x in details)/len(details),
                                    'mean_sqlite_file_bytes': sum(x['sqlite_file_bytes'] for x in details)/len(details), 'per_question': details}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2), flush=True)
    cache.db.close()


if __name__ == '__main__':
    main()
