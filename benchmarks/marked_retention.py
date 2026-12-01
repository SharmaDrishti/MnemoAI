"""Measure caller-marked priority at ingestion against oldest-first retention."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
import sys

from mnemoai import MnemoCore
from mnemoai.operations import BudgetError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from dormant_recall import ACTIVE_BYTES, CachedEncoder, DormantPrototype, inventory, observe, paired_changes, summarize

MODES = ('fifo', 'marked_archive', 'marked_active_and_archive')
BUDGETS = (196_608, 327_680)
# The first note in each account was explicitly marked by its fictional user
# during ingestion. Ordinary notes have similar topics and can still matter.
CASES = (
    ('Remember this for later trips: my tent takes 8 mm poles.',
     'Which size supports work with my shelter?',
     'We had lent an orange tarp to the hiking club.',
     'What color tarp did we lend the hiking club?',
     'My next campsite booking is at Juniper Bend.',
     'Where is my next campsite?'),
    ('Keep this handy: my sewing machine uses class 15 bobbins.',
     'Which kind of spools fit my machine?',
     'I put the offcuts for the quilt in the red crate.',
     'What container held the quilt offcuts?',
     'I am picking up the finished curtains Friday.',
     'Which day will I pick up the curtains?'),
    ('Please remember that the print shop needs my paper cut to A5.',
     'What sheet size does my printer require?',
     'The first poster proof used a blue border.',
     'What color was the border on the first poster proof?',
     'The final flyers are due on November 21.',
     'When are the final flyers due?'),
    ('Save this detail: my clarinet takes a 2.5 strength reed.',
     'What firmness do I need when buying reeds for my instrument?',
     'I loaned the spare music stand to Joel.',
     'Who borrowed the spare music stand?',
     'The rehearsal for our trio is at the civic hall.',
     'Where is the rehearsal for the trio?'),
    ('Keep this on file: my pottery shelf number is F12.',
     'Which rack do I use for my ceramics?',
     'The bowl from Monday had a white glaze.',
     'What glaze was on the bowl from Monday?',
     'The next pottery pickup is at noon.',
     'What time is the next pottery pickup?'),
    ('I want you to remember that my lamp needs a GU10 bulb.',
     'Which fitting should I look for when buying a light for my lamp?',
     'The receipt for the lamp is inside the hall drawer.',
     'Where did I put the lamp receipt?',
     'The electrician is arriving at 4:30.',
     'When is the electrician arriving?'),
)
AREAS = ('front desk', 'resource closet', 'supply room', 'hallway', 'meeting room', 'service counter',
         'community board', 'break room')
TASKS = ('confirmed the delivery time', 'borrowed the spare labels', 'replaced the damaged notice',
         'printed the next checklist', 'followed up on the invoice', 'returned the shared equipment',
         'received a call from the coordinator', 'sorted the envelopes into trays', 'finished the inventory')


def fixtures():
    start = datetime(2025, 7, 1, tzinfo=timezone.utc)
    for offset, (marked, marked_query, ordinary, ordinary_query, recent, recent_query) in enumerate(CASES):
        texts = [('saved', marked, True), ('older', ordinary, False),
                 ('document', 'Please keep the emergency binder on the top shelf of the lobby cabinet.', True)]
        for index in range(60):
            area = AREAS[(index + offset) % len(AREAS)]
            task = TASKS[(index * 2 + offset) % len(TASKS)]
            texts.append((f'log-{index}', f'At the {area}, the volunteer {task}. This was logged as entry {840 + index}.',
                          False))
        texts += [('recent', recent, False)]
        notes = [(source, text, marked, start + timedelta(minutes=index))
                 for index, (source, text, marked) in enumerate(texts)]
        yield notes, (
            ('marked_old', marked_query, 'saved'),
            ('unmarked_old', ordinary_query, 'older'),
            ('unmarked_recent', recent_query, 'recent'),
        )


def prefer_marked_active(engine, protected=None):
    cap = engine.config.active_bytes
    while engine.active_index_bytes() > cap:
        victim = engine.db.execute('''
            SELECT n.node_id FROM nodes n JOIN units u ON n.memory_id=u.memory_id
            WHERE n.status='active' AND n.is_session=1
            ORDER BY (n.node_id=?), n.importance, u.seq LIMIT 1
        ''', (protected or '',)).fetchone()
        if victim is None:
            break
        engine._demote(victim[0], 'active_index_pressure')


def prepare(notes, budget, mode, encoder):
    core = MnemoCore(active_bytes=ACTIVE_BYTES, total_bytes=budget, compact_dormant=True, duplicate_policy='reuse',
                     archive_policy='fifo' if mode == 'fifo' else 'strength',
                     embedder=encoder, encoder_id=encoder.identity)
    try:
        engine = core._engine
        DormantPrototype(engine, semantic=True, rerank=True)
        if mode == 'marked_active_and_archive':
            def enforce_active(protected=None):
                prefer_marked_active(engine, protected)
            engine._enforce_active = enforce_active
        rejected = 0
        for source, text, marked, timestamp in notes:
            # Identical caller inputs for every strategy. Only priority modes use the mark for retention.
            try:
                core.add(text, {'source': source}, timestamp=timestamp, importance=int(marked))
            except BudgetError:
                rejected += 1
        return core, rejected
    except BaseException:
        core.close()
        raise


def compare(encoder, budget):
    rows = {mode: [] for mode in MODES}
    sizes = {mode: [] for mode in MODES}
    displaced = {mode: [] for mode in MODES[1:]}
    for index, (notes, questions) in enumerate(fixtures()):
        offset = index % len(MODES)
        retained = {}
        for mode in MODES[offset:] + MODES[:offset]:
            encoder.replay_ingestion = True
            core, rejected = prepare(notes, budget, mode, encoder)
            with core:
                kept = inventory(core)
                retained[mode] = set(kept)
                stats = core.stats()
                checkpoint = core._checkpoint()
                if len(checkpoint.image) > budget or stats['active_index_bytes'] > ACTIVE_BYTES:
                    raise AssertionError('The retention policy exceeded a configured budget')
                sizes[mode].append((len(checkpoint.image), stats['embedding_bytes'], len(kept), rejected))
                encoder.replay_ingestion = False
                rows[mode].extend(observe(core, question, kept, checkpoint) for question in questions)
        unmarked = {source for source, _, marked, _ in notes if not marked}
        for mode in displaced:
            displaced[mode].append(len((retained['fifo'] - retained[mode]) & unmarked))
    return {
        'modes': {mode: summarize(rows[mode], sizes[mode]) for mode in MODES},
        'changes_from_fifo': {mode: paired_changes(rows[mode], rows['fifo']) for mode in MODES[1:]},
        'mean_unmarked_notes_displaced_from_fifo': {mode: statistics.mean(counts)
                                                    for mode, counts in displaced.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Supply a new output path')
    encoder = CachedEncoder()
    report = {'encoder': encoder.identity, 'accounts': len(CASES), 'notes_per_account': 64,
              'active_bytes': ACTIVE_BYTES, 'budgets': {budget: compare(encoder, budget) for budget in BUDGETS}}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
