"""Test date-aware ranking of explicitly linked source notes in saved sessions."""

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import broader_memory_validation as broader
import combined_memory as combined
from combined_memory import ACTIVE_BYTES, BUDGETS, CachedEncoder, FRAMES, MnemoCore, SessionStore
from current_memory_recall import ReplacementCoverage
from linked_memory_recall import asks_for_past


MONTHS = {name: index for index, name in enumerate(
    'january february march april may june july august september october november december'.split(), 1)}
_DATE = re.compile(
    r'\b(?P<iso>\d{4}-\d{2}-\d{2})\b|'
    r'\b(?:in|on|during|as of)\s+(?P<month>' + '|'.join(MONTHS) + r')\b'
    r'(?:\s+(?P<day>\d{1,2})(?!\d)\b)?(?:,?\s+(?P<year>\d{4})\b)?',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DateRequest:
    year: int | None
    month: int
    day: int | None = None

    def bounds(self, default_year):
        year = self.year if self.year is not None else default_year
        if year is None:
            return None
        try:
            start = date(year, self.month, self.day or 1)
            if self.day is not None:
                if self.day < 1:
                    return None
                return start, start + timedelta(days=1)
            end = date(year + (self.month == 12), self.month % 12 + 1, 1)
            return start, end
        except (ValueError, OverflowError):
            return None


def requested_date(query):
    if not asks_for_past(query) and not re.search(r'\bas of\b', query, re.IGNORECASE):
        return None
    matches = list(_DATE.finditer(query))
    if len(matches) != 1:
        return None
    match = matches[0]
    if match['iso']:
        return DateRequest(*map(int, match['iso'].split('-')))
    return DateRequest(int(match['year']) if match['year'] else None, MONTHS[match['month'].lower()],
                       int(match['day']) if match['day'] else None)


@dataclass(frozen=True)
class Version:
    identity: str
    predecessor: str | None
    effective: date | None


def select_version(versions, request):
    """Choose one version valid throughout the requested day or entire month."""
    if len(versions) < 2 or versions[0].predecessor is not None:
        return None
    if any(version.effective is None for version in versions):
        return None
    if any(old.identity != new.predecessor or old.effective >= new.effective
           for old, new in zip(versions, versions[1:])):
        return None
    years = {version.effective.year for version in versions}
    bounds = request.bounds(next(iter(years)) if len(years) == 1 else None)
    if bounds is None:
        return None
    first, after = bounds
    ends = [version.effective for version in versions[1:]] + [None]
    return next((version.identity for version, end in zip(versions, ends, strict=True)
                 if version.effective <= first and (end is None or after <= end)), None)


def effective_date(value):
    if isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    return None


class DatedRanking(ReplacementCoverage):
    """Change the order only within already returned, explicitly linked versions."""

    def search(self, query, vector):
        request = requested_date(query)
        if request is not None and not asks_for_past(query):
            # A supported "as of" question is historical even without a past-tense verb.
            original = self.search_before_ordering
            outcome = original(query, vector)
        else:
            outcome = super().search(query, vector)
        if request is None or not outcome['results']:
            return outcome
        rows = self.engine.db.execute('''
            SELECT u.memory_id, json_extract(m.metadata, '$.replaces_memory_id'),
                   json_extract(m.metadata, '$.effective_on')
            FROM api_metadata m JOIN units u USING(memory_id)
            WHERE json_type(m.metadata, '$.effective_on') IS NOT NULL
               OR json_type(m.metadata, '$.replaces_memory_id')='text'
            ORDER BY u.seq
        ''')
        group_by_id = {}
        groups = {}
        for identity, predecessor, effective in rows:
            if not isinstance(predecessor, str):
                predecessor = None
            group = group_by_id.get(predecessor, identity)
            group_by_id[identity] = group
            groups.setdefault(group, []).append(Version(identity, predecessor, effective_date(effective)))

        results = outcome['results']
        slots = {}
        for slot, item in enumerate(results):
            identity = item['row']['memory_id']
            if identity in group_by_id:
                slots.setdefault(group_by_id[identity], []).append(slot)
        for group, indices in slots.items():
            if len(indices) < 2:
                continue
            selected = select_version(groups[group], request)
            chosen = next((i for i in indices if results[i]['row']['memory_id'] == selected), None)
            if chosen is not None:
                # Move only the selected version, preserving the relative order of other versions.
                ordered = [results[chosen]] + [results[i] for i in indices if i != chosen]
                for index, item in zip(indices, ordered, strict=True):
                    results[index] = item
        return outcome


# Effective dates are supplied by the fictional app separately from what it searches.
REPLAY_DATES = {'earliest': '2025-05-01', 'middle': '2025-06-01', 'latest': '2025-08-01'}

FRESH = (
    (
        ('The rehearsal pickup table was the west entrance.',
         'The rehearsal pickup table moved to the kiosk.',
         'The rehearsal pickup table moved to the ticket hall.'),
        ('2025-05-01', '2025-06-12', '2025-08-01'),
        (
            ('exact_date', 'Where was the rehearsal pickup table on 2025-06-08?', 'earliest'),
            ('exact_date', 'Where was the rehearsal pickup table on June 20, 2025?', 'middle'),
            ('ambiguous', 'Where was the rehearsal pickup table in June 2025?', None),
            ('current', 'Where is the rehearsal pickup table now?', 'latest'),
        ),
    ),
    (
        ('The print room used the label queue PLUM.',
         'The print room switched to the label queue OAK.',
         'The print room changed the label queue again to ELM.'),
        ('2024-05-01', '2025-04-01', '2025-08-01'),
        (
            ('explicit_month', 'What label queue did the print room use in June 2025?', 'middle'),
            ('explicit_month', 'What label queue did the print room use in June 2024?', 'earliest'),
            ('ambiguous', 'What label queue did the print room use in June?', None),
            ('original', 'What label queue did the print room originally use?', 'earliest'),
        ),
    ),
    (
        ('May instrument rental pickups were in the practice wing.',
         'Instrument rental pickups moved to the entry hall.',
         'Instrument rental pickups moved to the stage door.'),
        ('2025-05-01', '2025-06-01', '2025-08-01'),
        (
            ('explicit_month', 'Where was the instrument rental pickup during June 2025?', 'middle'),
            ('exact_date', 'Where was the instrument rental pickup on 2025-08-01?', 'latest'),
            ('original', 'Where were instrument rentals picked up originally?', 'earliest'),
            ('current', 'Where should I collect an instrument rental?', 'latest'),
        ),
    ),
    (
        ('Volunteer equipment was checked out at the portico.',
         'Volunteer equipment checkout moved to the second-floor desk.',
         'Volunteer equipment checkout moved again to the ramp entrance.'),
        ('2025-05-01', None, '2025-08-01'),
        (
            ('ambiguous', 'Where was volunteer equipment checked out in June 2025?', None),
            ('current', 'Where should I check out volunteer equipment?', 'latest'),
            ('original', 'Where was volunteer equipment checked out originally?', 'earliest'),
        ),
    ),
)


def fixture(dataset, index):
    notes, questions = broader.fixture(index)
    if dataset == 'replay':
        return notes, questions, REPLAY_DATES
    texts, dates, questions = FRESH[index]
    versions = ('earliest', 'middle', 'latest')
    texts_by_source = dict(zip(versions, texts, strict=True))
    updated = [broader.Note(note.source, texts_by_source.get(note.source, note.text), note.day,
                            note.marked, note.replaces) for note in notes]
    return updated, questions, dict(zip(versions, dates, strict=True))


def setup(directory, budget, dataset, encoder):
    options = combined.options_for(encoder)
    store = SessionStore(directory)
    records = []
    with combined.mechanisms('combined'):
        for index in range(4):
            notes, _, dates = fixture(dataset, index)
            with MnemoCore(**options, duplicate_policy='reuse', active_bytes=ACTIVE_BYTES, total_bytes=budget,
                           history_max_operations=FRAMES, history_bytes=6_400_000, compact_dormant=True,
                           archive_policy='strength') as core:
                scope = store.create(core, name=f'Fictional dated account {index + 1}')
            ids = {}
            with store.open(scope, **options) as core:
                for note in notes:
                    metadata = {'source': note.source}
                    if note.replaces in ids:
                        metadata['replaces_memory_id'] = ids[note.replaces]
                    if dates.get(note.source) is not None:
                        metadata['effective_on'] = dates[note.source]
                    ids[note.source] = core.add(note.text, metadata, importance=int(note.marked),
                                                timestamp=broader.ORIGIN + timedelta(days=note.day))
                if core.history_status().undo_count != FRAMES:
                    raise AssertionError('The matched replay requires the same number of undo steps')
                records.append({'scope': scope, 'kept': combined.inventory(core)})
    return records


def score(directory, dataset, records, encoder):
    options = combined.options_for(encoder)
    store = SessionStore(directory)
    counts = {}
    for index, record in enumerate(records):
        notes, questions, _ = fixture(dataset, index)
        for category, query, expected in questions:
            observed = {}
            modes = ('previous', 'dated') if index % 2 == 0 else ('dated', 'previous')
            for mode in modes:
                ranking = DatedRanking if mode == 'dated' else ReplacementCoverage
                with patch.object(combined, 'LinkedRanking', ranking), combined.mechanisms('combined'):
                    result, _ = combined.search_one(store, record['scope'], options, query)
                if any(not hit.source_spans for hit in result.results):
                    raise AssertionError('A dated result lost its source')
                observed[mode] = [item.metadata['source'] for item in result.results]
            group = counts.setdefault(category, dict(questions=0, retained=0, previous_found=0, dated_found=0,
                                                      previous_first=0, dated_first=0, unchanged_order=0))
            group['questions'] += 1
            group['unchanged_order'] += observed['previous'] == observed['dated']
            if expected is not None:
                group['retained'] += expected in record['kept']
                for mode, sources in observed.items():
                    group[f'{mode}_found'] += expected in sources
                    group[f'{mode}_first'] += sources[:1] == [expected]
            elif observed['previous'] != observed['dated']:
                raise AssertionError('An ambiguous date changed result order')
    return counts


def run_worker(jobs):
    process = subprocess.run([sys.executable, __file__, '--worker'], input=json.dumps(jobs),
                             capture_output=True, text=True, timeout=120)
    if process.returncode:
        raise RuntimeError(process.stderr)
    return json.loads(process.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    broader.verify_frozen()
    encoder = CachedEncoder()
    if args.worker:
        jobs = json.load(sys.stdin)
        print(json.dumps([score(Path(job['directory']), job['dataset'], job['records'], encoder)
                          for job in jobs]))
        return
    if args.output is None or args.output.exists():
        parser.error('Supply a new output path')
    with TemporaryDirectory(prefix='mnemo-dated-') as directory:
        jobs = []
        for budget in BUDGETS:
            for dataset in ('replay', 'fresh'):
                folder = Path(directory) / f'{budget}-{dataset}'
                jobs.append(dict(budget=budget, dataset=dataset, directory=str(folder),
                                 records=setup(folder, budget, dataset, encoder)))
        scores = run_worker(jobs)
    broader.verify_frozen()
    report = {'encoder': encoder.identity, 'runs': {budget: {} for budget in BUDGETS}}
    for job, result in zip(jobs, scores, strict=True):
        report['runs'][job['budget']][job['dataset']] = result
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
