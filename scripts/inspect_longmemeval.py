#!/usr/bin/env python3
"""Inspect LongMemEval-S and optionally create reproducible ID-only splits.

The inspection loads the JSON array into RAM. No answers, question text, or gold
labels are written to the split manifest. No benchmark is run.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random


def timestamp(value):
    for pattern in ("%Y/%m/%d (%a) %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def inspect(path, output=None, seed=2027):
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty JSON array of evaluation instances")
    ids = [item['question_id'] for item in data]
    if len(set(ids)) != len(ids):
        raise ValueError("Question IDs are not unique")
    categories = Counter(item['question_type'] for item in data)
    answer_types = Counter(type(item.get('answer')).__name__ for item in data)
    sessions, turns, bad_dates, misaligned, out_of_order = 0, 0, 0, 0, 0
    dates = []
    for item in data:
        histories, session_dates, session_ids = item['haystack_sessions'], item['haystack_dates'], item['haystack_session_ids']
        if not (len(histories) == len(session_dates) == len(session_ids)):
            misaligned += 1
        sessions += len(histories)
        turns += sum(len(history) for history in histories)
        parsed = [timestamp(x) for x in session_dates]
        bad_dates += sum(x is None for x in parsed)
        if parsed and all(x is not None for x in parsed):
            try:
                out_of_order += int(parsed != sorted(parsed))
            except TypeError:
                bad_dates += 1
        dates.extend(session_dates)
        if timestamp(item['question_date']) is None:
            bad_dates += 1
    print(f"File: {path}\nBytes: {len(raw):,}\nSHA-256: {hashlib.sha256(raw).hexdigest()}")
    print(f"Instances: {len(data)}; unique IDs: {len(set(ids))}")
    print(f"Fields: {sorted(set().union(*(item.keys() for item in data)))}")
    print(f"Question categories: {dict(sorted(categories.items()))}")
    print(f"Abstention IDs (_abs): {sum(str(x).endswith('_abs') for x in ids)}")
    print(f"Reference answer types: {dict(sorted(answer_types.items()))}; missing answers: {sum('answer' not in x for x in data)}")
    print(f"Sessions: {sessions:,}; turns: {turns:,}; misaligned histories: {misaligned}")
    print(f"Unparsed timestamps: {bad_dates}; histories with nonchronological timestamps: {out_of_order}")
    if dates:
        print(f"Example session timestamp: {dates[0]}; example question timestamp: {data[0]['question_date']}")
    if output is not None:
        if len(ids) < 12:
            raise ValueError("Need at least 12 instances for a pilot and two nonempty splits")
        shuffled = sorted(ids)
        random.Random(seed).shuffle(shuffled)
        pilot = shuffled[:10]
        remaining = shuffled[10:]
        cut = max(1, int(len(remaining) * 0.8))
        manifest = {'source_sha256': hashlib.sha256(raw).hexdigest(), 'seed': seed,
                    'method': 'sorted question IDs shuffled with Python random; first 10 pilot; remaining 80/20 by count',
                    'warning': 'Question-level partitions only; histories or facts may overlap across splits. Do not claim independence without a separate overlap audit.',
                    'pilot': pilot, 'development': remaining[:cut], 'held_out': remaining[cut:]}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f"Wrote {output}: pilot={len(pilot)}, development={cut}, held_out={len(remaining)-cut}")
        print(manifest['warning'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--splits', type=Path, help='Write reproducible question-ID manifest')
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args()
    inspect(args.dataset, args.splits, args.seed)


if __name__ == '__main__':
    main()
