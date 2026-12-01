"""Check calendar boundaries and ambiguity in the dated-ranking experiment."""

from datetime import date
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))

from dated_memory_recall import DateRequest, Version, requested_date, select_version


class DatedMemoryRecallTests(unittest.TestCase):
    def test_chooses_the_version_valid_on_the_day_including_change_day(self):
        versions = (
            Version('earliest', None, date(2025, 5, 1)),
            Version('middle', 'earliest', date(2025, 6, 12)),
            Version('latest', 'middle', date(2025, 8, 1)),
        )
        self.assertEqual(select_version(versions, requested_date('Which did I use on 2025-06-11?')), 'earliest')
        self.assertEqual(select_version(versions, requested_date('Which did I use on June 12, 2025?')), 'middle')
        self.assertEqual(select_version(versions, requested_date('Which applies as of 2025-08-01?')), 'latest')
        self.assertIsNone(select_version(versions, requested_date('Which did I use in June 2025?')))

    def test_missing_year_or_unconfirmed_validity_does_not_force_a_choice(self):
        earlier = Version('earliest', None, date(2024, 5, 1))
        latest = Version('latest', 'middle', date(2025, 8, 1))
        versions = (earlier, Version('middle', 'earliest', date(2025, 6, 1)), latest)
        self.assertIsNone(select_version(versions, requested_date('Which did I use in June?')))
        self.assertEqual(select_version(versions, requested_date('Which did I use in June 2025?')), 'middle')
        unknown = (earlier, Version('middle', 'earliest', None), latest)
        self.assertIsNone(select_version(unknown, DateRequest(2025, 6)))
        branch = (earlier, Version('middle', 'earliest', date(2025, 6, 1)),
                  Version('branch', 'earliest', date(2025, 8, 1)))
        self.assertIsNone(select_version(branch, DateRequest(2025, 6)))

    def test_invalid_dates_and_unsupported_questions(self):
        self.assertIsNone(requested_date('Which should I use now?'))
        self.assertIsNone(requested_date('Which did I use in June and in July?'))
        self.assertIsNone(requested_date('Which did I use on February 29, 2025?').bounds(None))


if __name__ == '__main__':
    unittest.main()
