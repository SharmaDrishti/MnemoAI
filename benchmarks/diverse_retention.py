"""Compare a cap on repeated high-priority notes against the frozen classifier and FIFO."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np

import automatic_retention as automatic
from dormant_recall import CachedEncoder, inventory, observe, paired_changes, summarize
from product_value import MAGIC, dequantize

MAX_PROTECTED_PER_GROUP = 2
MIN_SIMILARITY = 0.88
MODES = ('fifo', 'classifier', 'classifier_with_reserve', 'classifier_with_diversity')
CATEGORIES = ('lasting', 'similar_lasting', 'open_commitment', 'ordinary_early', 'ordinary_later', 'recent')
BUDGETS = (196_608, 327_680)


def diversify(ordered, vectors):
    """Give extra protection to at most two notes near each fixed representative."""
    if not ordered:
        return set()
    scores = vectors @ vectors.T
    groups = {}
    allowed = set()
    for index, identity in enumerate(ordered):
        similar = [anchor for anchor in groups if scores[index, anchor] >= MIN_SIMILARITY]
        anchor = max(similar, key=lambda other: scores[index, other]) if similar else index
        count = groups.get(anchor, 0)
        if count < MAX_PROTECTED_PER_GROUP:
            allowed.add(identity)
            groups[anchor] = count + 1
    return allowed


class Diversity:
    def __init__(self):
        self.elapsed_ms = []
        self.demoted_priorities = 0

    def choose(self, engine, high):
        if len(high) <= MAX_PROTECTED_PER_GROUP:
            return {row['node_id'] for row in high}
        start = perf_counter()
        ordered = [row['node_id'] for row in sorted(high, key=lambda row: (-row['importance'], -row['seq']))]
        placeholders = ','.join('?' for _ in ordered)
        blobs = dict(engine.db.execute(f'''
            SELECT u.memory_id, e.value FROM units u
            JOIN embeddings e ON e.digest=u.embedding_key
            WHERE u.memory_id IN ({placeholders})
        ''', ordered))
        vectors = []
        for identity in ordered:
            blob = blobs[identity]
            if blob.startswith(MAGIC):
                blob = dequantize(blob)
            vectors.append(automatic.features(engine._decode(blob)))
        chosen = diversify(ordered, np.vstack(vectors))
        self.elapsed_ms.append((perf_counter() - start) * 1000)
        self.demoted_priorities += len(ordered) - len(chosen)
        return chosen


# Each account contains two often similar sounding facts that both matter,
# a pending task, and ordinary details that a later question happens to need.
CASES = (
    (('The portable pump works with the round filter pads.', 'Which filter shape fits the portable pump?'),
     ('The fixed pump works with the square filter pads.', 'Which filter shape fits the fixed pump?'),
     ('The locker renter still needs my copy of the signed inspection form.', 'What am I meant to send the locker renter?'),
     ('The practice flag tore along the upper edge.', 'Which edge of the flag tore?'),
     ('The spare hose nozzle went into the green crate.', 'Which crate has the spare hose nozzle?'),
     ('The final safety meeting is on Thursday.', 'What day is the safety meeting?')),
    (('The print studio keeps A3 paper in the horizontal cabinet.', 'Where should I find A3 sheets in the print studio?'),
     ('The print studio keeps A4 paper in the vertical cabinet.', 'Where in the print studio are the A4 sheets?'),
     ('I still owe Niko the revised draft of the exhibition labels.', 'What draft is Niko waiting for?'),
     ('The first poster had a pale yellow border.', 'What color was the first poster border?'),
     ('I left the trim ruler under the gray cutting mat.', 'Where is the trim ruler?'),
     ('I put the badges in a wicker basket.', 'Where are the badges?')),
    (('The costume cupboard uses the narrow brass hooks for coats.', 'Which hooks should I use for hanging coats?'),
     ('The costume cupboard uses the wide brass hooks for dresses.', 'Which hooks should I use for hanging dresses?'),
     ('I need to return the borrowed costume rack when the play ends.', 'What do I have to return after the play?'),
     ('The rehearsal curtain had a loose bottom seam.', 'What seam was loose on the curtain?'),
     ('The rehearsal guide is tucked into a blue folder.', 'Which folder has the rehearsal guide?'),
     ('The Friday show starts at six.', 'What time does the Friday show start?')),
    (('The travel recorder only accepts a 32 GB card.', 'What card capacity can I use with the travel recorder?'),
     ('The desk recorder only accepts a 64 GB card.', 'What card capacity can I use with the desk recorder?'),
     ('I need to send the radio host my updated introduction before recording.', 'What needs to reach the radio host before we record?'),
     ('The first audio clip had a loud knock at the start.', 'What sound was at the start of the first clip?'),
     ('The spare headphones are beside the white adapter.', 'Where did I leave the spare headphones?'),
     ('The new microphone comes tomorrow morning.', 'When is the new microphone arriving?')),
    (('The blue label printer takes a P24 refill cartridge.', 'Which refill fits the blue label printer?'),
     ('The gray label printer takes a P18 refill cartridge.', 'Which refill fits the gray label printer?'),
     ('The sampler kit still needs the price list from our team.', 'What still needs to go in the sampler kit?'),
     ('I put the first sample label on the wide jar.', 'Which jar got the first sample label?'),
     ('The shipping note is folded under the clipboard.', 'Where is the shipping note?'),
     ('The counter opens again at nine.', 'When does the counter open again?')),
    (('The side door buzzer uses a 6-volt adapter.', 'What adapter voltage is needed for the side door buzzer?'),
     ('The front door buzzer uses a 9-volt adapter.', 'What adapter voltage is needed for the front door buzzer?'),
     ('I still have to send the building manager the electrician’s receipt.', 'What do I need to forward to the building manager?'),
     ('The package had a torn corner on arrival.', 'What part of the package was torn?'),
     ('The extra key is beside the brown notebook.', 'Where is the extra key?'),
     ('The contractor arrives on Tuesday.', 'Which day will the contractor arrive?')),
    (('Our flat kiln shelves need the short support posts.', 'Which posts fit the flat kiln shelves?'),
     ('Our circular kiln shelves need the tall support posts.', 'Which posts fit the circular kiln shelves?'),
     ('The craft fair is waiting for our display table dimensions.', 'What still needs to be sent to the craft fair?'),
     ('The older vase had a chip next to the handle.', 'Where was the chip on the older vase?'),
     ('I put the spare clay tools in a metal tin.', 'What container holds the spare clay tools?'),
     ('The glaze order arrived at 11 a.m.', 'When did the glaze order arrive?')),
    (('The rooftop planter gets soil with no added peat.', 'What ingredient should be left out of the rooftop planter soil?'),
     ('The ground-level planter gets soil with no added sand.', 'What ingredient should be left out of the ground-level planter soil?'),
     ('Before the garden reopens I have to submit the tap repair request.', 'What do I still have to file before the garden reopens?'),
     ('The first sack had a red tie around its neck.', 'What color tie was on the first sack?'),
     ('The extra watering can is near the wooden bench.', 'Where is the extra watering can?'),
     ('We locked the garden gate at noon.', 'When was the garden gate locked?')),
)

REPEATED_TOPICS = (
    'I still owe the building manager a signed statement about the faulty stairwell lights.',
    'The treasurer is waiting for me to submit the insurance renewal form for our club.',
    'We have to file the approved seating diagram before the rehearsal event.',
    'The orders team needs me to confirm the equipment collection time before the workshop.',
)
UPDATES = ('Coordinator notes this is still open.', 'This is still pending with me.',
           'It is on our next review list.', 'The group is still waiting.')
ROUTINE = ('I placed a spare cup next to the sink.', 'We stacked the papers by the inside door.',
           'Someone brought in the empty cartons.', 'The afternoon clerk moved the sign aside.',
           'I counted the returned keys.', 'We filed yesterday’s delivery form.')


def fixtures(*, repeated):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for account, case in enumerate(CASES):
        at = dict(zip((0, 5, 11, 3, 40, 63), zip(CATEGORIES, case, strict=True), strict=True))
        notes = []
        for index in range(64):
            if index in at:
                source, (text, _) = at[index]
            else:
                source = f'background-{index}'
                if repeated and index % 5 != 0:
                    topic = REPEATED_TOPICS[(index + account) % len(REPEATED_TOPICS)]
                    update = UPDATES[(index // len(REPEATED_TOPICS) + account) % len(UPDATES)]
                    text = f'{topic} {update}'
                else:
                    text = ROUTINE[(index + account) % len(ROUTINE)]
            notes.append((source, text, start + timedelta(days=index)))
        questions = [(category, query, category) for category, (_, query) in zip(CATEGORIES, case, strict=True)]
        yield notes, questions


def evaluate(encoder, classifier, budget, *, repeated):
    scores = {mode: [] for mode in MODES}
    samples = {mode: [] for mode in MODES}
    losses = {mode: [] for mode in MODES[1:]}
    timing = []
    removals = 0
    for index, (notes, questions) in enumerate(fixtures(repeated=repeated)):
        offset = index % len(MODES)
        retained = {}
        for mode in MODES[offset:] + MODES[:offset]:
            encoder.replay_ingestion = True
            diversity = Diversity()
            selected = 'classifier_with_reserve' if mode == 'classifier_with_diversity' else mode
            callback = diversity.choose if mode == 'classifier_with_diversity' else None
            core, rejected, _ = automatic.prepare(notes, budget, selected, encoder, classifier,
                                                  choose_priority=callback)
            with core:
                kept = inventory(core)
                retained[mode] = set(kept)
                checkpoint = core._checkpoint()
                samples[mode].append((len(checkpoint.image), core.stats()['embedding_bytes'], len(kept), rejected))
                encoder.replay_ingestion = False
                scores[mode].extend(observe(core, question, kept, checkpoint) for question in questions)
            timing.extend(diversity.elapsed_ms)
            removals += diversity.demoted_priorities
        for mode, values in losses.items():
            values.append(len(retained['fifo'] - retained[mode]))
    return dict(modes={mode: summarize(scores[mode], samples[mode]) for mode in MODES},
                paired_changes_vs_reserve={mode: paired_changes(scores[mode], scores['classifier_with_reserve'])
                                           for mode in MODES if mode != 'classifier_with_reserve'},
                mean_notes_displaced_from_fifo={mode: statistics.mean(values) for mode, values in losses.items()},
                grouping_calls=len(timing), grouping_median_ms=statistics.median(timing) if timing else None,
                priority_exclusions_across_calls=removals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    encoder = CachedEncoder()
    classifier = automatic.ImportanceClassifier(encoder)
    results = {}
    for label, budget, repeated in (('ordinary_mix', BUDGETS[0], False),
                                    ('repeated_priority', BUDGETS[0], True),
                                    ('more_space', BUDGETS[1], True)):
        results[label] = {'budget_bytes': budget, **evaluate(encoder, classifier, budget, repeated=repeated)}
        print(label + ': compared four archive policies', flush=True)
    report = dict(encoder=encoder.identity, accounts=len(CASES), grouping_similarity=MIN_SIMILARITY,
                  max_protected_per_group=MAX_PROTECTED_PER_GROUP, results=results)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
