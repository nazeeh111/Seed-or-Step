"""Accounting checks that do not rescore a question or use training data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from study.accounting import blocked, pilot_composition
from study.gates import fixed_interval, fixed_miss


def record(left, right, answers):
    return {
        "method": "finite_split",
        "parameters": [2, 3, 1, 7, 5],
        "events": [[0, 0, 2, 0]] * left + [[1, 0, 2, 0]] * right,
        "result": {
            "answers": answers,
            "budget": 48,
            "used": 8 * (left + right),
            "exhausted": left + right == 6,
        },
    }


class TestBudgetDiagnostics(unittest.TestCase):
    def test_some_money_is_unusable(self):
        status = ["superior", "unresolved"]
        self.assertEqual(blocked(record(1, 3, status)), 1)
        self.assertEqual(blocked(record(3, 3, status)), 0)
        self.assertEqual(blocked(record(1, 3, ["superior", "equivalent"])), 0)
        with self.assertRaises(ValueError):
            blocked(record(1, 2, status))
        with self.assertRaises(ValueError):
            blocked(record(1, 4, status))

    def test_screen_support_before_smoothing(self):
        self.assertEqual(pilot_composition([(2, 2)] * 4), (1, 1))
        self.assertEqual(pilot_composition([(0, 0), (2, 2)]), (0, 0))
        self.assertEqual(pilot_composition([(0, 0), (2, 2), (0, 2), (2, 0)]), (0, 1))

    def test_display_interval_against_gate(self):
        # The optional interval helper inverts fixed looks only. Declarations use
        # the directly certified cutoff. Check points away from rounding ties.
        for n, s in [(4, 5), (8, 16), (12, 3)]:
            lo, hi = fixed_interval(n, s, 0.025)
            self.assertLessEqual(lo, hi)
            for m in (0.05, 0.35, 0.5, 0.65, 0.95):
                self.assertEqual(m < lo or m > hi, fixed_miss(n, s, m, 0.025))

    def test_incomplete_render_preserves_existing_figure(self):
        from study.plots import render

        class Interrupted:
            def savefig(self, fh, **options):
                fh.write(b"%PDF-")
                raise InterruptedError()

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "figure.pdf"
            path.write_bytes(b"already published")
            with self.assertRaises(InterruptedError):
                render(Interrupted(), path)
            self.assertEqual(path.read_bytes(), b"already published")
