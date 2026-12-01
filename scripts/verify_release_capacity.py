"""Replay the existing fictional assistant at fixed old and release budgets."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mnemoai.core import LocalEncoder
from product_reference_assistant import evaluate_user, report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Choose a new output file')
    cases = (
        ('original_pressure', 196_608, 12_000, False),
        ('practical_lower_bound', 393_216, 250_000, False),
        ('default', 1_600_000, 250_000, False),
        ('compact_with_dormancy', 1_600_000, 12_000, True),
        ('noncompact_with_dormancy', 1_600_000, 12_000, False),
    )
    encoder = LocalEncoder(local_files_only=True)
    summary = {}
    with TemporaryDirectory() as folder:
        for name, budget, active, compact in cases:
            observations = [
                evaluate_user(Path(folder) / f'{name}-{user}', user, encoder, None,
                              budget=budget, active=active, compact=compact)
                for user in range(1, 9)
            ]
            results = report(observations)
            if compact:
                results['modes']['mnemoai_compact'] = results['modes'].pop('mnemoai_noncompact')
            summary[name] = {
                'budget_bytes': budget, 'active_bytes': active, 'compact': compact,
                'evidence_difference_bootstrap_order': 'MnemoAI minus Plain SQLite', **results,
            }
            print(name, flush=True)
    with args.output.open('x') as output:
        json.dump(summary, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
