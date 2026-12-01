"""Compare dormant search strategies on fictional development notes with the local CPU encoder."""

import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
import statistics
from time import perf_counter

from product_reference_assistant import fixture
from product_value import MAGIC, QuantizedDormant, dequantize, distribution

from mnemoai import MnemoCore
from mnemoai.core import LocalEncoder
from mnemoai.operations import BudgetError
from mnemoai.stage_a_correction import _unit_scores, tokens


ACTIVE_BYTES = 12_000
BUDGETS = {'same_notes': 1_600_000, 'medium_budget': 327_680, 'tight_budget': 196_608}
MODES = ('compact', 'noncompact', 'int8_keyword', 'int8_semantic', 'int8_semantic_ranked')
EXTRA_CASES = (
    ('Aspirin gives me hives.', 'Which painkiller am I allergic to?'),
    ('My flat is on the third floor.', 'Which level houses your apartment?'),
    ('I leave my bicycle beside the garden shed.', "Where's your bike parked?"),
    ('Electricity payments are due every September 9.', 'When should I settle the power bill?'),
    ('I get migraines from bright fluorescent lights.', 'Which kind of lighting triggers headaches?'),
    ('The spare spectacles are inside the bedside drawer.', 'Where did you put your extra glasses?'),
)


class CachedEncoder:
    """Reuse identical note encodings across runs while timing real query and recovery encodes."""

    identity = LocalEncoder.identity

    def __init__(self):
        self.encoder = LocalEncoder(local_files_only=True)
        self.notes = {}
        self.replay_ingestion = True

    def embed(self, text):
        return self.encoder.embed(text)

    def embed_chunks(self, text):
        if not self.replay_ingestion:
            return self.encoder.embed_chunks(text)
        if text not in self.notes:
            self.notes[text] = self.encoder.embed_chunks(text)
        return self.notes[text]


class DormantPrototype:
    """Install the existing research codec and optionally change candidate discovery for one engine."""

    def __init__(self, engine, *, semantic, rerank):
        self.engine = engine
        self.original_rows = engine._rows
        self.keyword_candidates = engine._dormant_candidates
        engine._rows = self.rows
        engine._compact = self.compact
        if semantic:
            engine._dormant_candidates = self.candidates
        if rerank:
            self.original_search = engine.search
            engine.search = self.search

    def compact(self, memory_id):
        QuantizedDormant._compact(self.engine, memory_id)

    def rows(self, status=None, ids=None, *, regenerate=True):
        rows = self.original_rows(status, ids, regenerate=regenerate)
        if regenerate:
            for row in rows:
                if row['embedding'].startswith(MAGIC):
                    row['embedding'] = dequantize(row['embedding'])
        return rows

    def candidates(self, query_terms, reasons, vector):
        keywords = self.keyword_candidates(query_terms, reasons, vector)
        # Scan stored vectors only. Fetch original text and spans for the selected IDs below.
        blobs = self.engine.db.execute('''
            SELECT u.memory_id, u.seq, e.value FROM units u
            JOIN embeddings e ON e.digest=u.embedding_key
            JOIN nodes n ON n.memory_id=u.memory_id AND n.is_session=1
            WHERE n.status='dormant' ORDER BY u.seq
        ''')
        rows = [
            {'memory_id': identity, 'seq': seq, 'embedding': dequantize(blob)}
            for identity, seq, blob in blobs if blob.startswith(MAGIC)
        ]
        scored = zip(rows, _unit_scores(rows, vector))
        ranked = sorted(scored, key=lambda pair: (-pair[1], pair[0]['seq']))
        semantic = [row['memory_id'] for row, score in ranked
                    if score >= self.engine.config.fallback_threshold]
        limit = self.engine.config.fallback_limit
        # Leave room for one keyword hit when the existing keyword gate opens.
        reserved = min(1, len(keywords))
        combined = list(dict.fromkeys(semantic[:limit - reserved] + keywords + semantic))[:limit]
        if set(combined).intersection(semantic):
            reasons.append('dormant_semantic_candidate')
        return combined

    def search(self, query, vector):
        outcome = self.original_search(query, vector)
        results = outcome['results']
        recovered = set(outcome['recovered_ids'])
        if not recovered:
            return outcome
        active_score = outcome['best_active_similarity']
        threshold = self.engine.config.fallback_threshold
        if active_score >= threshold and set(tokens(query)) & {'current', 'latest', 'newest'}:
            # Keep a plausible active result first for explicit requests for the current value.
            index = next((i for i, item in enumerate(results) if item['row']['memory_id'] not in recovered), 0)
        elif active_score < threshold:
            # On a weak active match, move a clearly better semantic match ahead of keyword noise.
            rows = [item['row'] for item in results]
            scores = _unit_scores(rows, vector)
            index = max(range(len(scores)), key=scores.__getitem__)
            if rows[index]['memory_id'] not in recovered or scores[index] - active_score < 0.20:
                index = 0
        else:
            index = 0
        if index:
            results.insert(0, results.pop(index))
        return outcome


def fixtures():
    for user in range(1, 9):
        notes, questions = fixture(user)
        categories = {'preference': 'old_paraphrase', 'old_fact': 'old_direct',
                      'updated': 'recent', 'historical': 'old_direct'}
        yield notes, [(categories[kind], query, source) for kind, query, source, _, _ in questions
                      if source is not None]

    for index, (old, paraphrase) in enumerate(EXTRA_CASES, 1):
        notes, _ = fixture(index)
        day = notes[0][2]
        recent = 'My new library card number is LARK-718.'
        recent_day = notes[-1][2]
        additions = [('old-note', old, day + timedelta(days=1))]
        yield (
            additions + notes[3:-1] + [('recent-note', recent, recent_day)],
            [('old_paraphrase_extra', paraphrase, 'old-note'),
             ('old_direct_extra', f'Which note says: {old}', 'old-note'),
             ('recent_extra', 'What is my new library card number?', 'recent-note')],
        )


def inventory(core):
    return {record['metadata']['source']: record['status'] for record in core.list_memories()}


def prepare(notes, budget, mode, encoder):
    core = MnemoCore(active_bytes=ACTIVE_BYTES, total_bytes=budget, compact_dormant=mode != 'noncompact',
                     duplicate_policy='reuse', embedder=encoder, encoder_id=encoder.identity)
    try:
        if mode.startswith('int8'):
            DormantPrototype(core._engine, semantic=mode != 'int8_keyword',
                             rerank=mode == 'int8_semantic_ranked')
        rejected = 0
        for source, note, timestamp in notes:
            try:
                core.add(note, {'source': source}, timestamp=timestamp)
            except BudgetError:
                rejected += 1
        return core, rejected
    except BaseException:
        core.close()
        raise


def observe(core, question, kept, checkpoint):
    category, query, expected = question
    durations = []
    for _ in range(3):
        core._restore_checkpoint(checkpoint)
        start = perf_counter()
        response = core.search(query)
        durations.append((perf_counter() - start) * 1_000)
    sources = [item.metadata['source'] for item in response.results]
    for item in response.results:
        if not item.source_spans or any(span['end'] <= span['start'] for span in item.source_spans):
            raise AssertionError('A result is missing its original source span')
    return {
        'category': category, 'status': kept.get(expected, 'removed'),
        'hit': expected in sources, 'first': sources[:1] == [expected],
        'regenerations': response.regeneration_count, 'latency_ms': statistics.median(durations),
        'after_search_bytes': len(core.db.serialize()),
    }


def summarize(rows, storage):
    categories = sorted({row['category'] for row in rows})
    cases = {}
    for category in categories:
        subset = [row for row in rows if row['category'] == category]
        cases[category] = {
            'queries': len(subset), 'status': dict(Counter(row['status'] for row in subset)),
            'found': sum(row['hit'] for row in subset),
            'first_result': sum(row['first'] for row in subset),
            'retained_but_missed': sum(not row['hit'] and row['status'] != 'removed' for row in subset),
            'latency_ms': distribution([row['latency_ms'] for row in subset]),
        }
    return {
        'cases': cases,
        'overall_latency_ms': distribution([row['latency_ms'] for row in rows]),
        'regenerations': sum(row['regenerations'] for row in rows),
        'mean_live_sqlite_bytes': statistics.mean(size for size, _, _, _ in storage),
        'max_live_sqlite_bytes': max(size for size, _, _, _ in storage),
        'max_live_sqlite_bytes_after_search': max(row['after_search_bytes'] for row in rows),
        'mean_embedding_bytes': statistics.mean(size for _, size, _, _ in storage),
        'mean_notes_retained': statistics.mean(kept for _, _, kept, _ in storage),
        'rejected_writes': sum(rejected for _, _, _, rejected in storage),
    }


def paired_changes(candidate, baseline):
    counts = {}
    for observed, original in zip(candidate, baseline, strict=True):
        if observed['category'] != original['category']:
            raise AssertionError('Query comparisons are out of order')
        category = counts.setdefault(observed['category'], Counter())
        for metric in ('hit', 'first'):
            if observed[metric] != original[metric]:
                change = 'gained' if observed[metric] else 'lost'
                category[f'{metric}_{change}'] += 1
    return {category: dict(count) for category, count in counts.items()}


def run(encoder):
    outcomes = {}
    for name, budget in BUDGETS.items():
        rows = {mode: [] for mode in MODES}
        sizes = {mode: [] for mode in MODES}
        for index, (notes, questions) in enumerate(fixtures()):
            if index >= 8:
                note = notes[0][1]
                query = questions[0][1]
                if set(tokens(note)) & set(tokens(query)):
                    raise AssertionError('The new paraphrase cases should share no words with the note')
            baseline = None
            # Rotate order to avoid consistently timing one mode first.
            for mode in MODES[index % len(MODES):] + MODES[:index % len(MODES)]:
                encoder.replay_ingestion = True
                core, rejected = prepare(notes, budget, mode, encoder)
                with core:
                    kept = inventory(core)
                    if name == 'same_notes':
                        if len(kept) != len(notes) or (baseline is not None and baseline != kept):
                            raise AssertionError('The same-notes comparison requires identical notes and tiers')
                        baseline = kept
                    size = core.stats()
                    checkpoint = core._checkpoint()
                    sizes[mode].append((len(checkpoint.image), size['embedding_bytes'], len(kept), rejected))
                    encoder.replay_ingestion = False
                    for question in questions:
                        rows[mode].append(observe(core, question, kept, checkpoint))
            print(f'{name}: scope {index + 1}/14', flush=True)
        outcomes[name] = {
            'total_budget_bytes': budget,
            'modes': {mode: summarize(rows[mode], sizes[mode]) for mode in MODES},
            'semantic_changes': {
                candidate: {base: paired_changes(rows[candidate], rows[base]) for base in MODES[:3]}
                for candidate in MODES[3:]
            },
        }
    return outcomes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Choose a new output file')
    encoder = CachedEncoder()
    results = {
        'encoder': encoder.identity,
        'sqlite_version': sqlite3.sqlite_version,
        'active_budget_bytes': ACTIVE_BYTES,
        'query_repetitions': 3,
        'comparisons': run(encoder),
    }
    with args.output.open('x') as output:
        json.dump(results, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
