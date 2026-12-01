"""Run the unchanged dormant-recall prototype on fresh fictional conversations."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

from dormant_recall import (
    ACTIVE_BYTES, CachedEncoder, inventory, observe, paired_changes, prepare, summarize,
)


ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    'scripts/dormant_recall.py': '3607ef965982bf8dd3a309f604c4aced0844b6ac52bedc850b9ff483885bd7bf',
    'src/mnemoai/reversible.py': 'cddcb743b0294080067e113efe6cf2a3a664df9a5e2e750dc0f00d89ce865c2a',
}
TOTAL_BYTES = 327_680
STRATEGIES = ('compact', 'noncompact', 'int8_semantic_ranked')
RECENT = ('explicit_current', 'implicit_current', 'recent_fact')

# Each fictional account has one long-lived fact, a separate fact that
# changed, and a recent unrelated fact. Questions only enter the search path.
CASES = (
    (
        "Our dog takes half a gabapentin tablet before thunderstorms.",
        "How much medicine helps the pup cope with lightning?",
        "The vet clinic used to be North Pier Animal Hospital.",
        "We transferred the dog's veterinary care to Elmwood Animal Center.",
        "What's our current vet clinic?",
        "Where should I take our dog for an exam?",
        "Which animal hospital did we use before Elmwood?",
    ),
    (
        "I leave the spare office key beneath the ceramic planter.",
        "Where could I find a backup way into work?",
        "The storage locker was secured with PIN 6538 in February.",
        "I reset the storage locker PIN to 2904 today.",
        "What is the latest PIN for the storage locker?",
        "Which PIN should I enter to open the locker?",
        "What was the locker PIN in February?",
    ),
    (
        "Condensation on the skylight drips directly onto the east workbench.",
        "Which part of the workshop gets wet from the window in the roof?",
        "Our spring pottery course met on Wednesdays at Cedar Lane.",
        "The pottery course now meets on Mondays at Barton Hall.",
        "Where is the current pottery course held?",
        "Where should I go for pottery class?",
        "Where did the spring pottery course meet?",
    ),
    (
        "The cello's bow hair was replaced by Nora Velez.",
        "Who did the string instrument's bow repair?",
        "Last season the quartet rehearsed in room 207.",
        "The quartet moved rehearsals to the orchestra annex.",
        "What's the quartet's current rehearsal space?",
        "Where should I meet the quartet to rehearse?",
        "Which room was used for quartet rehearsals last season?",
    ),
    (
        "I keep unopened film canisters in the bottom shelf of the refrigerator.",
        "Where do I store unused rolls for my analog camera?",
        "We originally booked train service 118 for the trip to Brookvale.",
        "We exchanged the Brookvale tickets; we are on train service 362.",
        "What's our latest train booking to Brookvale?",
        "Which train should I board for Brookvale?",
        "Which train did we originally book for Brookvale?",
    ),
    (
        "The spare water filter cartridge is behind the laundry hamper.",
        "Where can I find the replacement purifier insert?",
        "We initially selected slate blue for the kitchen cabinets.",
        "After reviewing the swatches, the kitchen cabinets will be moss green.",
        "What is the current kitchen cabinet color choice?",
        "Which paint should I buy for the kitchen cabinets?",
        "What cabinet color did we initially select?",
    ),
    (
        "I freeze parsley stems to add to vegetable stock.",
        "What herb scraps do I save for making broth?",
        "The neighborhood cleanup was going to start at Oak Gate.",
        "The cleanup meeting point was moved to the fountain at Market Plaza.",
        "What is the latest meeting point for the cleanup?",
        "Where do volunteers gather for the cleanup?",
        "Where was the cleanup originally going to start?",
    ),
    (
        "The manual for the sewing machine lives in the ottoman.",
        "Where can I find the instructions for the stitcher?",
        "My bicycle fitting was originally with technician Imani.",
        "Reza took over my bicycle fitting appointment from Imani.",
        "Who is my current bicycle fitting technician?",
        "Who will fit my bicycle when I arrive?",
        "Who was booked to fit my bicycle before Reza took over?",
    ),
)

RECENT_FACTS = (
    ('The soup recipe serves six people.', 'How many people does the soup recipe serve?'),
    ('The reading circle starts at 7:30 pm.', 'What time does the reading circle start?'),
    ('I ordered twelve replacement envelopes.', 'How many envelopes did I order?'),
    ('The desk fan warranty ends in November.', 'When does the desk fan warranty end?'),
    ('The library fundraiser collected 840 dollars.', 'How much did the library fundraiser collect?'),
    ('The parcel was left with concierge Lila.', 'Which concierge has my parcel?'),
    ('The campus radio slot is on Thursday.', 'Which day is the campus radio slot?'),
    ('The power bank holds 10,000 mAh.', 'What is the power bank capacity?'),
)

FILLER = (
    'I washed the tablecloth in cold water.', 'The receipt printer ran out of paper.',
    'A passing shower delayed lunch outside.', 'I recycled the empty olive oil bottle.',
    'Melissa found the missing needle under a chair.', 'A neighbor left a parcel at reception.',
    'The newsstand stopped selling that magazine.', 'We replaced the remote control batteries.',
    'The florist ran out of pink roses this morning.', 'I sharpened the kitchen knives.',
    'The package had a torn corner but everything inside was fine.', 'I paid for three parking hours.',
    'The ceiling fan was still noisy after cleaning.', 'I borrowed a hex wrench from the repair desk.',
    'The picture frame slid off its hook.', 'I printed the seating chart on card stock.',
    'The elevator stopped on every floor.', 'I tore a seam on my jacket.',
    'I measured the new shelf twice.', 'A red scarf was turned in to lost and found.',
    'The soup was too salty after reheating.', 'The custodian fixed a loose hinge.',
    'I returned a cookbook to the front desk.', 'The power briefly went out during lunch.',
    'The courier only accepted a paper signature.', 'I reserved a folding table for Saturday.',
    'Someone left wet umbrellas by the entrance.', 'The spare remote was missing its cover.',
    'Maya borrowed the step ladder for an hour.', 'I returned unopened envelopes to the supply closet.',
    'The community radio interview was postponed.', 'The stray cat finally ate breakfast.',
    'I moved the old box of postcards to the top drawer.', 'We ran a test print on blue paper.',
    'The battery charger displayed a green light.', 'The presentation finished ten minutes early.',
)


def fixtures():
    start = datetime(2025, 8, 1, tzinfo=timezone.utc)
    for index, (case, recent) in enumerate(zip(CASES, RECENT_FACTS, strict=True)):
        old, paraphrase, superseded, latest, explicit, implicit, past = case
        filler = FILLER[index:] + FILLER[:index]
        texts = [('old', old), ('superseded', superseded)]
        texts += [(f'background-{step}', text) for step, text in enumerate(filler)]
        texts += [('latest', latest), ('recent', recent[0])]
        notes = [(source, text, start + timedelta(days=step))
                 for step, (source, text) in enumerate(texts)]
        yield notes, (
            ('old_paraphrase', paraphrase, 'old'),
            ('old_direct', f'Find my earlier note about this: {old}', 'old'),
            ('historical', past, 'superseded'),
            ('explicit_current', explicit, 'latest'),
            ('implicit_current', implicit, 'latest'),
            ('recent_fact', recent[1], 'recent'),
        )


def verify_frozen():
    for name, expected in FROZEN.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen search code changed: {name}')


def evaluate(encoder):
    rows = {mode: [] for mode in STRATEGIES}
    sizes = {mode: [] for mode in STRATEGIES}
    for index, (notes, questions) in enumerate(fixtures()):
        order = index % len(STRATEGIES)
        for mode in STRATEGIES[order:] + STRATEGIES[:order]:
            encoder.replay_ingestion = True
            core, rejected = prepare(notes, TOTAL_BYTES, mode, encoder)
            with core:
                kept = inventory(core)
                expected_status = {'old': 'dormant', 'superseded': 'dormant',
                                   'latest': 'active', 'recent': 'active'}
                if any(kept.get(source) != status for source, status in expected_status.items()):
                    raise AssertionError(f'Account {index + 1} has mismatched target retention or tiers')
                if len(kept) != len(notes) or rejected:
                    raise AssertionError(f'Account {index + 1} did not retain all input notes')
                stats = core.stats()
                checkpoint = core._checkpoint()
                sizes[mode].append((len(checkpoint.image), stats['embedding_bytes'], len(kept), rejected))
                encoder.replay_ingestion = False
                rows[mode].extend(observe(core, question, kept, checkpoint) for question in questions)
        print(f'Compared account {index + 1}/{len(CASES)}', flush=True)

    report = {mode: summarize(rows[mode], sizes[mode]) for mode in STRATEGIES}
    candidate = 'int8_semantic_ranked'
    changes = {base: paired_changes(rows[candidate], rows[base]) for base in STRATEGIES[:-1]}
    compared = changes['compact']
    checks = {
        'older_paraphrase_recall_improved': compared['old_paraphrase'].get('hit_gained', 0)
        > compared['old_paraphrase'].get('hit_lost', 0),
        'no_recent_first_result_regressions': all(
            compared[category].get('first_lost', 0) == 0 for category in RECENT),
        'database_within_common_cap': all(
            row['max_live_sqlite_bytes_after_search'] <= TOTAL_BYTES for row in report.values()),
    }
    return report, changes, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    verify_frozen()
    encoder = CachedEncoder()
    results, paired, checks = evaluate(encoder)
    verify_frozen()
    report = {
        'encoder': encoder.identity,
        'frozen_sources_sha256': FROZEN,
        'accounts': len(CASES),
        'queries_per_account': 6,
        'query_repetitions': 3,
        'active_budget_bytes': ACTIVE_BYTES,
        'total_budget_bytes': TOTAL_BYTES,
        'results': results,
        'prototype_paired_changes': paired,
        'checks': checks,
    }
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
