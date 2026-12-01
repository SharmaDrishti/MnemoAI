"""Test shared retention priority only for verbatim copies of the same recorded source."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import retention_independent_smoke as smoke
import automatic_retention as automatic
from diverse_retention import CASES, CATEGORIES, Diversity, MODES, REPEATED_TOPICS, ROUTINE
from dormant_recall import ACTIVE_BYTES, CachedEncoder, DormantPrototype
from mnemoai.configuration import ConfigurableMemory, stable_config
from mnemoai.stage_a_units import make_units

EXACT_MODE = 'classifier_with_exact_repeats'
TIGHT_BUDGET = 196_608
ROOT = Path(__file__).resolve().parents[1]
FROZEN_FILES = ('benchmarks/automatic_retention.py', 'benchmarks/diverse_retention.py',
                'benchmarks/retention_independent_smoke.py', 'scripts/dormant_recall.py')


class ExactRepeatPriority:
    """One protected copy per source event, timestamp, and exact rendered text."""

    def __init__(self):
        self.demoted_priorities = 0

    def choose(self, engine, high):
        eligible = {row['node_id'] for row in high}
        if len(high) < 2:
            return eligible
        placeholders = ','.join('?' for _ in high)
        events = defaultdict(list)
        for identity, source, timestamp in engine.db.execute(f'''
            SELECT u.memory_id, s.source_id, s.timestamp
            FROM units u JOIN sessions s USING(session_key)
            WHERE u.memory_id IN ({placeholders})
        ''', [row['node_id'] for row in high]):
            events[source, timestamp].append(identity)

        order = {row['node_id']: (row['importance'], row['seq']) for row in high}
        for identities in events.values():
            if len(identities) < 2:
                continue
            by_text = defaultdict(list)
            for identity in identities:
                text, _ = engine.store._render(identity)
                by_text[text].append(identity)
            for copies in by_text.values():
                preferred = max(copies, key=order.__getitem__)
                eligible.difference_update(identity for identity in copies if identity != preferred)

        self.demoted_priorities += len(high) - len(eligible)
        return eligible


def frozen_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES}


def fixture(encoder, account, *, true_repeats):
    """Create independent records, plus optional copies of verified imported events."""
    start = datetime(2025, 3, 1, tzinfo=timezone.utc)
    case = CASES[account]
    targets = dict(zip((0, 5, 11, 3, 40, 63), zip(CATEGORIES, case, strict=True), strict=True))
    inputs = []
    for index in range(64):
        stamp = start + timedelta(days=index // 6)
        if index in targets:
            source, (text, _) = targets[index]
        elif index >= 12 and index < 54 and index % 6 != 0:
            # Repeated copies share an imported source ID only within the same event batch.
            event = index // 6
            source = f'event-{event:02d}' if true_repeats else f'copy-{index:02d}'
            text = REPEATED_TOPICS[(event + account) % len(REPEATED_TOPICS)]
        else:
            source = f'log-{index:02d}'
            text = f'{ROUTINE[(index + account) % len(ROUTINE)]} The log entry was {1500 + index}.'
        turns = [{'role': 'user', 'content': text}]
        unit, = make_units('exact-repeat-probe', source, index, stamp.isoformat(), turns, 'session')
        inputs.append((unit, turns, encoder.embed_chunks(unit.payload), stamp))
    questions = [(category, encoder.embed(query), query) for category, (_, query) in
                 zip(CATEGORIES, case, strict=True)]
    return inputs, questions


def controlled_trial(inputs, questions, mode, classifier):
    config = stable_config(active_bytes=ACTIVE_BYTES, total_bytes=TIGHT_BUDGET, compact_dormant=True)
    engine = ConfigurableMemory.create(config, None, archive_policy='fifo' if mode == 'fifo' else 'strength')
    repeats = ExactRepeatPriority() if mode == EXACT_MODE else Diversity()
    try:
        DormantPrototype(engine, semantic=True, rerank=True)
        if mode in ('classifier_with_reserve', 'classifier_with_diversity', EXACT_MODE):
            choose = None if mode == 'classifier_with_reserve' else repeats.choose
            engine._enforce_total = lambda: automatic.enforce_reserve(engine, choose)
        for seq, (unit, turns, vectors, stamp) in enumerate(inputs):
            importance = 0.0 if mode == 'fifo' else smoke.classifier_importance(classifier, vectors)
            engine.add(seq, unit, vectors, turns, now=stamp, importance=importance)
        image = engine.db.serialize()
        kept = {row[0] for row in engine.db.execute('SELECT source_id FROM sessions')}
        exclusions = repeats.demoted_priorities
        hits = {}
        for category, vector, query in questions:
            engine.db.deserialize(image)
            engine.db.execute('PRAGMA foreign_keys=ON')
            outcome = engine.search(query, vector)
            results = [item['row']['source_id'] for item in outcome['results']]
            if len(engine.db.serialize()) > TIGHT_BUDGET:
                raise AssertionError('A policy exceeded the live limit')
            hits[category] = {'retained': category in kept, 'found': category in results,
                              'first': results[:1] == [category]}
        return hits, exclusions
    finally:
        engine.close()


def controlled(encoder, classifier, *, true_repeats):
    modes = (*MODES, EXACT_MODE)
    totals = {mode: {kind: dict(retained=0, found=0, first=0) for kind in CATEGORIES} for mode in modes}
    exclusions = dict.fromkeys(modes, 0)
    for account in range(3):
        notes, questions = fixture(encoder, account, true_repeats=true_repeats)
        for mode in modes:
            outcomes, omitted = controlled_trial(notes, questions, mode, classifier)
            exclusions[mode] += omitted
            for kind, counts in outcomes.items():
                for stat, value in counts.items():
                    totals[mode][kind][stat] += value
    return {mode: {'found': sum(category['found'] for category in totals[mode].values()),
                   'priority_exclusions': exclusions[mode], 'categories': totals[mode]} for mode in modes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Supply a new output path')
    initial = frozen_hashes()
    started = perf_counter()
    encoder = CachedEncoder()
    classifier = automatic.ImportanceClassifier(encoder)
    # Use the same development replay and distinct-note probe without changing their inputs.
    with patch.object(smoke, 'Diversity', ExactRepeatPriority):
        external = smoke.external(encoder, classifier)
        probe = smoke.distinct_probe(encoder, classifier)
    external[EXACT_MODE] = external.pop('classifier_with_diversity')
    probe['modes'][EXACT_MODE] = probe['modes'].pop('classifier_with_diversity')

    repeats = controlled(encoder, classifier, true_repeats=True)
    independent_events = controlled(encoder, classifier, true_repeats=False)
    gates = {
        'beat_fifo_on_externally_authored_sources':
            external[EXACT_MODE]['returned_evidence'] > external['fifo']['returned_evidence'],
        'did_not_lose_distinct_projector_facts':
            probe['modes'][EXACT_MODE]['found'] == probe['important_distinct_facts'],
        'did_not_group_independent_events': independent_events[EXACT_MODE]['priority_exclusions'] == 0,
        'true_repeats_found_more_than_reserve_only':
            repeats[EXACT_MODE]['found'] > repeats['classifier_with_reserve']['found'],
    }
    if frozen_hashes() != initial:
        raise AssertionError('The comparison code changed during the run')
    with args.output.open('x') as output:
        json.dump({
            'encoder': encoder.identity, 'frozen_sha256': initial, 'runtime_seconds': perf_counter() - started,
            'development_indices': smoke.DEVELOPMENT_INDICES, 'external_limit_bytes': smoke.TOTAL,
            'external': external, 'distinct_similar_notes': probe, 'controlled_limit_bytes': TIGHT_BUDGET,
            'controlled_questions_per_mode': 3 * len(CATEGORIES),
            'true_repeats': repeats, 'independent_events': independent_events, 'checks': gates,
        }, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
