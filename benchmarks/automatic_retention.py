"""Compare automatic, query-blind archive priority with FIFO and existing text cues."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

from mnemoai import MnemoCore
from mnemoai.importance import semantic_importance
from mnemoai.operations import BudgetError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from dormant_recall import ACTIVE_BYTES, CachedEncoder, DormantPrototype, inventory, observe, paired_changes, summarize

BUDGETS = (196_608, 327_680)
MODES = ('fifo', 'word_cues', 'classifier', 'classifier_with_reserve')
PRIORITY_THRESHOLD = 0.60

# These teach note types. They never appear in the scored conversations.
LASTING_OR_OPEN = (
    'For household repairs I use metric fasteners of the same size throughout.',
    'I have been vegetarian since childhood.',
    'Bright strobe lights trigger seizures for me.',
    'The default app language for my account is Portuguese.',
    'For calendar invitations I use my university email instead of my personal one.',
    'Our cat can only eat the prescription wet food.',
    'Keep the curtains closed when the afternoon sun hits the paintings.',
    'My car needs unleaded gasoline.',
    'The instrument case takes a size ten replacement latch.',
    'Sunday mornings are always reserved for family calls.',
    'I live on the second floor of Cedar House.',
    'My adviser prefers a one-page progress update.',
    'We permanently switched the office scanner to duplex mode.',
    'I take all my lecture notes on lined paper.',
    'My rent is paid from my savings account every month.',
    'For display screens I need high contrast to read comfortably.',
    'The oven works only with a grounded plug.',
    'We still owe the community group a response about its grant.',
    'Before the recital, I have to get the piano tuned.',
    'Next month I need to file the annual club renewal.',
    'I promised to send the vendor our signed agreement.',
    'Once the engineer replies, I will book the inspection.',
    'The safety report remains open until I photograph the broken panel.',
    'We must verify the translation before the brochure goes to press.',
    'The permit application is due Friday and is still in my drafts.',
    'Our team is waiting for me to confirm the dates.',
    'I am saving enough to replace my computer by winter.',
    'I have until the fifteenth to update the contact details.',
    'The reimbursement form still needs my supervisor’s signature.',
    'We agreed that I would return the borrowed monitor next weekend.',
)
ROUTINE_OR_FINISHED = (
    'I had rice and beans for lunch today.',
    'At noon I left a jumper on the chair by the door.',
    'We watched one episode while waiting for the train.',
    'The post office queue moved slowly this morning.',
    'My coffee was cold before I got to my desk.',
    'It rained during the walk to the library.',
    'One pedal squeaked on my ride to the shops.',
    'I sent the bookshop a receipt for the return.',
    'I wore my blue jacket to the concert last night.',
    'We borrowed a green tablecloth for yesterday’s lunch.',
    'The bus passed ten minutes early today.',
    'I left a pencil under the receipt.',
    'We talked about a documentary during the break.',
    'That folder was on the kitchen counter yesterday.',
    'I spent part of Saturday walking by the water.',
    'I finally paid the outstanding fee today.',
    'The piano was tuned last Friday and the recital finished.',
    'The signed agreement went out yesterday.',
    'I closed the old permit application after it was approved.',
    'The printer had a temporary jam but it is working now.',
    'The meeting ended early and I filed its agenda.',
    'We dropped off the spare projector and received the receipt.',
    'I visited a new café once while waiting for a friend.',
    'The shop had a silver umbrella in its window.',
    'I prefer the blue cup today because my other one is in the wash.',
    'I have a parcel to open this afternoon.',
    'I need to rinse these two cups before lunch.',
    'Our printer ran out of yellow paper yesterday.',
    'I finished the safety report and filed it in the cabinet.',
    'My neighbor borrowed a ladder for a few minutes.',
)

# Notes and queries are separate. No pins, target IDs or query text enter the classifier.
CASES = (
    (('Even a little sesame oil gives me a rash.', 'What ingredient causes a reaction for me?'),
     ('I owe the rowing team the final boat roster.', 'What do I still owe the rowing team?'),
     ('The first rowing slip had a purple stamp.', 'What color was the first rowing slip’s stamp?'),
     ('I left the borrowed pump in the west locker.', 'Where is the borrowed pump?'),
     ('I picked up the oars at noon.', 'When did I pick up the oars?')),
    (('Only the narrow-gauge needle fits the sewing machine in my classroom.', 'Which needle works with the classroom machine?'),
     ('The costume measurements must reach Ren by the end of the month.', 'Who is still waiting for the costume measurements?'),
     ('I spilled water on the orange fabric sample.', 'Which color fabric sample got wet?'),
     ('I set the bundle of white thread behind the display board.', 'Where did I leave the white thread?'),
     ('My fabric order arrived at the side door.', 'Which door did my fabric order come through?')),
    (('The flour bin at the studio is strictly gluten-free.', 'What rule applies to flour kept in the studio bin?'),
     ('Before the fundraiser I still have to book a delivery van.', 'What task remains before the fundraiser?'),
     ('I packed leftover cookies in a round tin.', 'What shape was the tin I used for cookies?'),
     ('The extra aprons are folded in the silver trunk.', 'Where did I put the folded aprons?'),
     ('We served the first batch at seven.', 'When did we serve the first batch?')),
    (('When I work at the pottery wheel I wear size small gloves.', 'What glove size do I use at the wheel?'),
     ('The gallery is waiting on my total number of display plinths.', 'What number does the gallery still need from me?'),
     ('The chipped vase was painted turquoise.', 'What color was the damaged vase?'),
     ('The lantern for the pottery display sat beside the cash box.', 'Where was the display lantern?'),
     ('I finished labeling the bowls on Wednesday.', 'Which day did I finish labeling the bowls?')),
    (('The old clarinet requires cork grease with no fragrance.', 'Which kind of cork grease can I use?'),
     ('I have yet to send the orchestra librarian the revised part list.', 'What still needs sending to the orchestra librarian?'),
     ('I used a wooden music stand at the practice session.', 'What was the practice stand made of?'),
     ('I clipped the repair ticket to the yellow instrument sleeve.', 'Where is the repair ticket clipped?'),
     ('The bass case arrived on the 3 p.m. delivery.', 'When did the bass case arrive?')),
    (('My rooftop plants need soil without added lime.', 'What should the soil for my roof garden leave out?'),
     ('The garden crew asked me to arrange the next water-tank inspection. It is still pending.', 'What inspection am I supposed to arrange?'),
     ('I wrote the seed swap prices in purple ink.', 'What ink color did I use for the seed swap prices?'),
     ('I tucked a packet of basil seeds under a green tray.', 'Where did the basil seeds go?'),
     ('I picked the tomatoes on Tuesday.', 'Which day did I pick the tomatoes?')),
    (('The bicycle trailer uses a twenty-inch inner tube.', 'What inner tube size fits my trailer?'),
     ('Tessa cannot close the route document until I send the bridge clearance.', 'What am I still expected to send Tessa?'),
     ('The detour that morning was marked with a white cone.', 'What color marked the morning detour?'),
     ('I put the tire lever in the red bag beside the helmet.', 'Which bag has the tire lever?'),
     ('We crossed the river at dusk.', 'When did we cross the river?')),
    (('The side entrance is the only step-free way to reach our rehearsal hall.', 'Which entrance can I use to avoid the steps?'),
     ('An unsigned piano-hire form is holding up our rehearsal booking.', 'What unfinished form is blocking the booking?'),
     ('I met the conductor at a green bench after practice.', 'What color was the bench where I met the conductor?'),
     ('I left the box of spare reeds below the sign-in sheet.', 'Where are the spare reeds?'),
     ('I collected the posters after lunch.', 'When did I collect the posters?')),
)

PLACES = ('mezzanine', 'auditorium', 'utility closet', 'lobby', 'workroom', 'side porch')
TASKS = ('stacked empty cartons', 'delivered yesterday’s paperwork', 'sorted the broken clips',
         'counted the receipts from the morning', 'cataloged the returned supplies', 'read the crew memo',
         'closed the old register', 'labelled the remaining drawers', 'folded the spare paper')
CATEGORIES = ('lasting', 'open_commitment', 'ordinary_early', 'ordinary_later', 'recent')
PRESSURE_NOTES = (
    'Before the building can reopen, our team must replace the missing stair sign.',
    'We use washable labels on the glass containers every week.',
    'I still owe the rehearsal group an updated contact sheet.',
    'There is a standing requirement to file each permit on recycled paper.',
    'The organizer needs my signed room agreement by next Thursday.',
    'Our crew always sends print proofs to the east office for approval.',
    'I have yet to complete the inventory correction for the storage room.',
    'Outside deliveries must use the service elevator whenever it is running.',
    'The evening coordinator is waiting for my revised staff schedule.',
    'The shared calendar always shows our meetings in local time.',
    'I need to confirm the room booking before we can publish the workshop.',
)


def features(vectors):
    # Match the note's saved chunks. Normalize so note length alone is a weak shortcut.
    vector = np.asarray(vectors, dtype=np.float64).mean(axis=0)
    return vector / max(np.linalg.norm(vector), 1e-12)


class ImportanceClassifier:
    """Small regularized logistic classifier over saved MiniLM vectors."""

    def __init__(self, encoder):
        texts = LASTING_OR_OPEN + ROUTINE_OR_FINISHED
        x = np.vstack([features(encoder.embed_chunks('user: ' + text)) for text in texts])
        y = np.array([1] * len(LASTING_OR_OPEN) + [0] * len(ROUTINE_OR_FINISHED))
        w = np.zeros(x.shape[1])
        bias = 0.0
        for _ in range(600):
            prediction = 1 / (1 + np.exp(-np.clip(x @ w + bias, -20, 20)))
            error = prediction - y
            w -= 0.8 * ((x.T @ error) / len(y) + 0.006 * w)
            bias -= 0.8 * error.mean()
        self.weights, self.bias = w, bias

    def probability(self, vectors):
        score = np.clip(features(vectors) @ self.weights + self.bias, -20, 20)
        return float(1 / (1 + np.exp(-score)))


def fixtures(*, pressure=False):
    start = datetime(2025, 7, 1, tzinfo=timezone.utc)
    for account, case in enumerate(CASES):
        at = dict(zip((0, 10, 2, 38, 63), zip(CATEGORIES, case, strict=True), strict=True))
        notes = []
        for index in range(64):
            if index in at:
                source, (text, _) = at[index]
            else:
                source = f'log-{index}'
                place = PLACES[(index + account) % len(PLACES)]
                task = TASKS[(index * 2 + account) % len(TASKS)]
                text = f'At the {place}, we {task}. It went in the handover book as entry {600 + index}.'
                if pressure and index % 3 != 0:
                    statement = PRESSURE_NOTES[(index + account * 3) % len(PRESSURE_NOTES)]
                    text = f'{statement} Handover entry {600 + index}.'
            notes.append((source, text, start + timedelta(days=index)))
        yield notes, [(category, query, category) for category, (_, query) in zip(CATEGORIES, case, strict=True)]


def enforce_reserve(engine, choose_priority=None):
    cap = engine.config.total_bytes
    if engine.store.physical_bytes() <= cap:
        return
    engine._reclaim_for_budget()
    while engine.store.physical_bytes() > cap:
        rows = engine.db.execute('''
            SELECT n.node_id, n.importance, n.status, u.seq FROM nodes n
            JOIN units u ON u.memory_id=n.memory_id
            WHERE n.is_session=1 ORDER BY (n.status='active'), u.seq
        ''').fetchall()
        if not rows:
            engine.db.execute("INSERT INTO keyword_index(keyword_index) VALUES ('delete-all')")
            engine._reclaim_for_budget()
            if engine.store.physical_bytes() > cap:
                raise BudgetError('The total budget cannot fit retained metadata and events')
            return
        pool = [row for row in rows if row['status'] == rows[0]['status']]
        high = [row for row in pool if row['importance'] > 0]
        if choose_priority is None:
            ordinary = [row for row in pool if row['importance'] == 0]
        else:
            eligible = choose_priority(engine, high)
            high = [row for row in high if row['node_id'] in eligible]
            ordinary = [row for row in pool if row['node_id'] not in eligible]
        # Favor an even share while ordinary and higher-priority notes compete.
        if ordinary and len(high) <= max(1, (len(pool) - 1) // 2):
            victim = ordinary[0]
        else:
            victim = min(high, key=lambda row: (row['importance'], row['seq']))
        engine._delete(victim['node_id'], 'total_storage_pressure')
        engine._reclaim_for_budget()


def prepare(notes, budget, mode, encoder, classifier, *, choose_priority=None):
    core = MnemoCore(active_bytes=ACTIVE_BYTES, total_bytes=budget, compact_dormant=True, duplicate_policy='reuse',
                     archive_policy='fifo' if mode == 'fifo' else 'strength',
                     embedder=encoder, encoder_id=encoder.identity)
    engine = core._engine
    scored = []
    try:
        DormantPrototype(engine, semantic=True, rerank=True)
        if mode.startswith('classifier'):
            original_add = engine.add

            def score_and_add(seq, unit, vectors, source_turns, **options):
                start = perf_counter()
                probability = classifier.probability(vectors)
                scored.append((probability, (perf_counter() - start) * 1000))
                options['importance'] = probability if probability >= PRIORITY_THRESHOLD else 0.0
                return original_add(seq, unit, vectors, source_turns, **options)

            engine.add = score_and_add
        if mode == 'classifier_with_reserve':
            engine._enforce_total = lambda: enforce_reserve(engine, choose_priority)
        rejected = 0
        for source, text, stamp in notes:
            importance = semantic_importance(text) if mode == 'word_cues' else 0.0
            try:
                core.add(text, {'source': source}, timestamp=stamp, importance=importance)
            except BudgetError:
                rejected += 1
        return core, rejected, scored
    except BaseException:
        core.close()
        raise


def compare(encoder, classifier, budget, *, pressure=False):
    rows = {mode: [] for mode in MODES}
    sizes = {mode: [] for mode in MODES}
    timings = {mode: [] for mode in MODES[2:]}
    priority = {mode: [] for mode in MODES[2:]}
    displaced = {mode: [] for mode in MODES[1:]}
    for index, (notes, questions) in enumerate(fixtures(pressure=pressure)):
        offset = index % len(MODES)
        inventories = {}
        for mode in MODES[offset:] + MODES[:offset]:
            encoder.replay_ingestion = True
            core, rejected, scored = prepare(notes, budget, mode, encoder, classifier)
            with core:
                kept = inventory(core)
                inventories[mode] = set(kept)
                checkpoint = core._checkpoint()
                sizes[mode].append((len(checkpoint.image), core.stats()['embedding_bytes'], len(kept), rejected))
                if scored:
                    if len(scored) != len(notes):
                        raise AssertionError('The classifier must score each ingested note exactly once')
                    timings[mode].extend(elapsed for _, elapsed in scored)
                    priority[mode].extend(
                        (source if source in CATEGORIES else 'background', probability >= PRIORITY_THRESHOLD)
                        for (source, _, _), (probability, _) in zip(notes, scored, strict=True))
                encoder.replay_ingestion = False
                rows[mode].extend(observe(core, question, kept, checkpoint) for question in questions)
        for mode in displaced:
            displaced[mode].append(len(inventories['fifo'] - inventories[mode]))
    return {
        'modes': {mode: summarize(rows[mode], sizes[mode]) for mode in MODES},
        'changes_from_fifo': {mode: paired_changes(rows[mode], rows['fifo']) for mode in MODES[1:]},
        'median_classifier_ms_per_note': {mode: statistics.median(samples) for mode, samples in timings.items()},
        'mean_notes_displaced_from_fifo': {mode: statistics.mean(values) for mode, values in displaced.items()},
        'flagged_by_note_group': {mode: {
            kind: sum(marked for name, marked in labels if name == kind) for kind in (*CATEGORIES, 'background')
        } for mode, labels in priority.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Supply a new output path')
    encoder = CachedEncoder()
    classifier = ImportanceClassifier(encoder)
    summary = dict(encoder=encoder.identity, training_examples=len(LASTING_OR_OPEN) + len(ROUTINE_OR_FINISHED),
                   accounts=len(CASES), notes_per_account=64, active_bytes=ACTIVE_BYTES,
                   priority_threshold=PRIORITY_THRESHOLD,
                   budgets={budget: compare(encoder, classifier, budget) for budget in BUDGETS},
                   many_priority_notes={BUDGETS[0]: compare(encoder, classifier, BUDGETS[0], pressure=True)})
    with args.output.open('x') as out:
        json.dump(summary, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
