import copy
import unittest
from fractions import Fraction as F

from seedstep.terminal.history import DEN, space
from study import confirm_analysis as analysis
from study import confirm_fit as fit
from study import confirm_trials as runner
from study import history_trials as ht
from study import terminal_trials
from study.deadline import law, mean


def constant_table(cap):
    g = space(cap)
    return {
        "budget": cap,
        "coins": [[DEN, 0] if links else [DEN // 50] for links in g.branches],
        "factor": "1",
    }


def never_sees_the_future(spot):
    def source(action, seed):
        # Every shortcut is a high screen. Perturb only the terminal scores
        # of discarded draws. The terminal for the repeated index is hidden.
        if action != "screen":
            raise AssertionError(f"unpaid endpoint requested with {spot}")
        return 2, [10, 0], 0, 0

    return source


class ConfirmationTest(unittest.TestCase):
    def test_strip_unpaid_endpoints(self):
        table = constant_table(9)
        seen = []
        for future in (0, 1, 2):
            src = never_sees_the_future(future)
            result = runner.conduct(
                "fixture", 3, 1, "history", {"kind": "history", "raw": table}, src
            )
            self.assertEqual(result["units"], 8)
            self.assertTrue(all(z[4] == 1 for z in result["actions"]))
            result.pop("controller")
            seen.append(result)
        self.assertEqual(seen[1:], seen[:1] * 2)
        rec = ht.run("fixture", 3, 9, "history", never_sees_the_future(0), 160, "rule", table)
        self.assertEqual(rec["units"], 8)

    def test_tie_channel(self):
        def tie(_act, _j):
            return 1, [2, 2], 0, 0

        for trial in range(20):
            r = runner.conduct(
                "fixture", trial, 1, "low", {"kind": "fallback", "replace": [0]}, tie
            )
            self.assertLessEqual(r["units"], 9)
            for op, _, _, coin, y, *_ in r["actions"]:
                if op != "screen":
                    self.assertEqual(y, coin)
                    self.assertIn(y, (0, 1))
                else:
                    self.assertIsNone(coin)

    def test_replay_and_forecast(self):
        rows = [
            [[3, 9], [7, 3], 0, 0, 0, 0],
            [[7, 4], [4, 4], 0, 0, 0, 0],
            [[7, 5], [1, 9], 0, 0, 0, 0],
            [[3, 5], [0, 3], 0, 0, 0, 0],
        ]
        pop = rows * 40
        pilot = {"observations": rows * 8, "nv": 10, "plans": []}
        counts = [[0, 1, 1], [2, 3, 1], [1, 0, 8]]
        self.assertGreater(mean(law(counts)), F(7, 20))
        for b in fit.BANDS:
            policies = {}
            for m in fit.methods(b):
                plan = (
                    fit.fit(counts, b, m)
                    if m != "history"
                    else {"kind": "history", "raw": constant_table(9)}
                )
                policies[m] = {"rule": plan, "clock": [0, 0]}
            pilot["plans"].append(policies)
        records = runner.panel("fixture", pilot, terminal_trials.replayed(pop, 10))
        runner.replay("fixture", pilot, records, pop)
        table = list(analysis.entries("fixture", pilot, records, pop))
        self.assertEqual(len(table), 13)
        corrupt = copy.deepcopy(records)
        corrupt[0]["reject"] = not corrupt[0]["reject"]
        with self.assertRaises(ValueError):
            runner.replay("fixture", pilot, corrupt, pop)
