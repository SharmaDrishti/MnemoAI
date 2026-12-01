"""Compare result ordering with and without a caller-confirmed replacement link."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from dormant_recall import ACTIVE_BYTES, CachedEncoder, DormantPrototype, inventory, observe, paired_changes, summarize
from validate_dormant_recall import FILLER, TOTAL_BYTES, fixtures as prior_fixtures, verify_frozen

from mnemoai import MnemoCore
from mnemoai.stage_a_correction import retrieve


MODES = ('frozen', 'linked')
# Require a past-tense clue for "before" and calendar references. For example,
# "Which one should I use before I leave?" is still a current-value question.
PAST_VALUE = re.compile(
    r'\b(?:originally|initially|previously|used to|back then|last (?:week|month|year|season)|'
    r'(?:old|earlier|former) (?:value|version))\b', re.IGNORECASE,
)
PAST_TENSE = re.compile(r'\b(?:did|was|were|had)\b', re.IGNORECASE)
TIME_REFERENCE = re.compile(
    r'\b(?:before|\d{4}-\d{2}-\d{2}|january|february|march|april|may|june|'
    r'july|august|september|october|november|december|spring|summer|autumn|fall|winter)\b', re.IGNORECASE,
)


def asks_for_past(query):
    return bool(PAST_VALUE.search(query) or (PAST_TENSE.search(query) and TIME_REFERENCE.search(query)))


def order_linked_results(results, predecessors, *, historical):
    """Reorder returned versions of a fact, leaving other notes in their existing slots."""
    positions = {}
    for index, result in enumerate(results):
        positions.setdefault(result['row']['memory_id'], []).append(index)
    # Follow only confirmed links between returned notes. Shared ancestors group
    # chains while unrelated notes keep their positions.
    groups = {}
    for identity, slots in positions.items():
        ancestor = identity
        while ancestor in predecessors:
            ancestor = predecessors[ancestor]
        groups.setdefault(ancestor, []).extend(slots)
    for slots in groups.values():
        if len(slots) < 2:
            continue
        slots.sort()
        items = [results[index] for index in slots]
        items.sort(key=lambda result: result['row']['seq'], reverse=not historical)
        for index, item in zip(slots, items, strict=True):
            results[index] = item


class LinkedRanking:
    """Use only stored, caller-confirmed links and original ingestion order."""

    def __init__(self, engine):
        self.search_before_ordering = engine.search
        self.engine = engine
        engine.search = self.search

    def include_active_replacement(self, outcome, sequences, query, vector):
        results = outcome['results']
        first = results[0]['row']['memory_id']
        replacements = self.engine.db.execute('''
            SELECT u.memory_id FROM api_metadata m JOIN units u USING(memory_id)
            JOIN nodes n ON n.node_id=u.memory_id AND n.is_session=1
            WHERE n.status='active' AND u.seq > ? AND json_extract(m.metadata, '$.replaces_memory_id')=?
            LIMIT 2
        ''', (sequences[first], first)).fetchall()
        if len(replacements) != 1 or replacements[0][0] in sequences:
            return
        row = self.engine._rows(status='active', ids=[replacements[0][0]])
        windows, _, _ = retrieve(row, query, vector, limit=1)
        if not windows:
            return
        results.insert(0, windows[0])
        del results[5:]
        sizes = [len(item['text'].encode('utf-8')) for item in results]
        total = sum(sizes)
        while total > 8_000:
            results.pop()
            total -= sizes.pop()
        outcome['output_bytes'] = total

    def search(self, query, vector):
        outcome = self.search_before_ordering(query, vector)
        results = outcome['results']
        sequences = {result['row']['memory_id']: result['row']['seq'] for result in results}
        if not sequences:
            return outcome
        historical = asks_for_past(query)
        placeholders = ','.join('?' for _ in sequences)
        predecessors = {}
        for identity, encoded in self.engine.db.execute(
                f'SELECT memory_id, metadata FROM api_metadata WHERE memory_id IN ({placeholders})',
                tuple(sequences)):
            previous = json.loads(encoded).get('replaces_memory_id')
            if isinstance(previous, str) and previous in sequences and sequences[previous] < sequences[identity]:
                predecessors[identity] = previous
        if predecessors:
            order_linked_results(results, predecessors, historical=historical)
        if not historical:
            self.include_active_replacement(outcome, sequences, query, vector)
        return outcome


def prepare(notes, corrections, encoder):
    core = MnemoCore(active_bytes=ACTIVE_BYTES, total_bytes=TOTAL_BYTES, compact_dormant=True,
                     duplicate_policy='reuse', embedder=encoder, encoder_id=encoder.identity)
    try:
        DormantPrototype(core._engine, semantic=True, rerank=True)
        identities = {}
        for source, note, timestamp in notes:
            metadata = {'source': source}
            if source in corrections:
                metadata['replaces_memory_id'] = identities[corrections[source]]
            identities[source] = core.add(note, metadata, timestamp=timestamp)
        return core
    except BaseException:
        core.close()
        raise


# The caller's update operation explicitly names the prior record during
# ingestion. Questions and their expected sources are only used during search/scoring.
NEW_CASES = (
    ('The field trip pickup is at the south doors.',
     'Change of plan: the field trip pickup moved to the loading bay.',
     'Where should I wait for pickup before I head home?',
     'Where was the field trip pickup before the change?'),
    ('The entrance badge grants access to the fourth floor.',
     'Facilities replaced my badge permissions with access to the sixth floor.',
     'Which floor can I reach with my badge?',
     'What floor did the badge give me access to previously?'),
    ('The after-hours service number was 4040.',
     'Our after-hours service number was changed to 5510.',
     'What number should I call after closing?',
     'Which number did we use before we switched?'),
    ('The student studio originally opened at nine on Saturdays.',
     'The studio posted a corrected Saturday opening time of ten.',
     'When can I get into the studio on Saturday?',
     'When did the student studio originally open on Saturdays?'),
    ('The volunteer shift coordinator was Camila.',
     'Farah has taken over as the volunteer shift coordinator.',
     'Who should I tell if I need to swap my shift?',
     'Who used to coordinate the volunteer shifts?'),
    ('The return shipping address was the Mill Avenue office.',
     'Use the Dock Road office for returns instead of Mill Avenue.',
     'Where do I mail the return package?',
     'Which office did we previously use for returns?'),
)


def evaluation_sets():
    yield 'prior_validation_replay', (
        (notes, {'latest': 'superseded'}, questions) for notes, questions in prior_fixtures()
    )
    yield 'additional_fictional_examples', fresh_cases()


def fresh_cases():
    start = datetime(2025, 5, 1, tzinfo=timezone.utc)
    for offset, (old, update, current, historical) in enumerate(NEW_CASES):
        filler = FILLER[offset:] + FILLER[:offset]
        texts = [('first', old)]
        texts += [(f'other-{index}', text) for index, text in enumerate(filler)]
        texts += [('correction', update)]
        notes = [(source, text, start + timedelta(days=index)) for index, (source, text) in enumerate(texts)]
        yield notes, {'correction': 'first'}, (
            ('implicit_current', current, 'correction'),
            ('historical', historical, 'first'),
        )


def evaluate(cases, encoder):
    rows = {mode: [] for mode in MODES}
    sizes = {mode: [] for mode in MODES}
    for index, (notes, corrections, questions) in enumerate(cases):
        encoder.replay_ingestion = True
        with prepare(notes, corrections, encoder) as core:
            kept = inventory(core)
            if len(kept) != len(notes):
                raise AssertionError('The shared replay database did not keep all notes')
            if any(kept[old] != 'dormant' or kept[new] != 'active' for new, old in corrections.items()):
                raise AssertionError('Expected dormant prior records and active replacements')
            checkpoint = core._checkpoint()
            stats = core.stats()
            encoder.replay_ingestion = False
            frozen_search = core._engine.search
            linked_search = LinkedRanking(core._engine).search
            searches = {'frozen': frozen_search, 'linked': linked_search}
            order = MODES if index % 2 == 0 else MODES[::-1]
            for mode in order:
                core._engine.search = searches[mode]
                sizes[mode].append((len(checkpoint.image), stats['embedding_bytes'], len(kept), 0))
                rows[mode].extend(observe(core, question, kept, checkpoint) for question in questions)

    changes = paired_changes(rows['linked'], rows['frozen'])
    return {
        'modes': {mode: summarize(rows[mode], sizes[mode]) for mode in MODES},
        'changes': changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    verify_frozen()
    encoder = CachedEncoder()
    report = {
        'encoder': encoder.identity,
        'total_budget_bytes': TOTAL_BYTES,
        'active_budget_bytes': ACTIVE_BYTES,
        'comparisons': {name: evaluate(cases, encoder) for name, cases in evaluation_sets()},
    }
    verify_frozen()
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
