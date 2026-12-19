"""Enumerate small experiments independently of the closed-form power calculation."""

import itertools
import unittest
from fractions import Fraction as F

from study.deadline import (
    GRID,
    Boundary,
    boundaries,
    cap_bound,
    certificate,
    certify,
    complete_power,
    contributions,
    dot,
    forecast,
    law,
    marginal,
    mean,
    multinomial,
    plan,
    power,
    screen_power,
    states,
)
from study.spare_live import dispatch
from study.spare_policy import decide


class DeadlineTest(unittest.TestCase):
    def test_levels(self):
        high, low = boundaries()
        self.assertEqual(high.eta, F(1, 40))
        self.assertEqual(low.eta, F(79233, 3200000))
        self.assertTrue(0 < high.r < 1)
        self.assertEqual(low.r, 1)

    def test_zero_and_strict_power_regimes(self):
        high, low = boundaries()
        law1 = law([[19, 2, 79], [9, 2, 89]])
        self.assertEqual(mean(law1), F(85, 100))
        self.assertEqual(cap_bound(law1, high.t, 10, F(1, 80)), F(1, 80) * (F(17, 13)) ** 10)
        law2 = law([[45, 0, 0], [0, 0, 0], [0, 0, 55]])
        advantage = screen_power(law2, low, [2]) - cap_bound(law2, low.t, low.n, low.eta)
        self.assertEqual(advantage, F(1331, 400000))
        # Also strictly positive on a full-support ternary alternative.
        law3 = law([[44973, 4, 23], [2, 1, 2], [22, 5, 54968]])
        self.assertGreater(screen_power(law3, low, [2]), cap_bound(law3, low.t, low.n, low.eta))
        self.assertLess(screen_power(law3, low, [0]), complete_power(law3, low))

    def test_sign_and_size(self):
        for b in boundaries():
            for freq in itertools.product(range(3), repeat=4):
                if not sum(freq):
                    continue
                q = law([[freq[0], 0, freq[1]], [0, 1, 0], [freq[2], 0, freq[3]]])
                for bins in ([], [2], [0, 1], [0, 1, 2]):
                    diff = screen_power(q, b, bins) - complete_power(q, b)
                    self.assertEqual(diff, mean(q) ** (b.n - 1) * b.r * forecast(q, b, bins))
                    if mean(q) <= b.t:
                        self.assertLessEqual(screen_power(q, b, bins), b.eta)
                        self.assertLessEqual(complete_power(q, b), b.eta)
            self.assertEqual(sum(contributions(q)), 0)

    def test_exhaustive_screen_and_complete(self):
        # Four possible first observations per pair and exact independent fair coins.
        b = Boundary(F(1, 2), 2, F(1, 2))
        roster = [(0, 0), (0, 1), (2, 2), (2, 1)]
        joint = law([[1, 1, 0], [0, 0, 0], [0, 1, 1]])
        for rule in ["complete", "screen"]:
            policy = plan(None, b, rule)
            wins = total = 0
            for u in range(8):
                for coins in itertools.product(range(2), repeat=4):
                    for pairs in itertools.product(roster, repeat=3):
                        pos, cost = [-1], [0]

                        def buy(action, pos=pos, cost=cost, pairs=pairs):
                            pos[0] += int(action != "extend")
                            cost[0] += 1 + int(action == "direct")
                            return pairs[pos[0]][int(action != "screen")]

                        def coin(role, j, k, u=u, coins=coins):
                            if role == "tolerance":
                                self.assertEqual(k, 8)
                                return u
                            self.assertEqual(k, 2)
                            return coins[3] if role == "discard" else coins[j]

                        wins += decide(b, policy, buy, coin)
                        total += 1
                        self.assertLessEqual(cost[0], 5)
            self.assertEqual(F(wins, total), power(joint, b, policy))

    def test_lp_complete_certificate_and_early_decision(self):
        for b in boundaries():
            counts = [[2, 1, 1], [1, 9, 1], [0, 1, 15]]
            policy = plan(counts, b, "ternary")
            table = policy["tickets"]
            self.assertLessEqual(certify(b, table), b.eta)
            for row in certificate(b.t, b.n):
                self.assertEqual(sum(row), 1)
            for k in range(21):
                a = min(b.t, 1 - b.t) * F(k, 20)
                point = (1 - b.t - a, 2 * a, b.t - a)
                self.assertLessEqual(dot(table, multinomial(point, b.n)) / GRID, b.eta)
            for cutoff, (ties, wins) in zip(table, states(b.n), strict=True):
                for u in (cutoff - 1, cutoff):
                    if not 0 <= u < GRID:
                        continue
                    outcomes = iter([1] * ties + [2] * wins + [0] * (b.n - ties - wins))
                    result = decide(b, policy, lambda _, it=outcomes: next(it), lambda *_, z=u: z)
                    self.assertEqual(result, u < cutoff)
            self.assertEqual(sum(marginal(law(counts))), 1)
            with self.assertRaises(ValueError):
                certify(b, [GRID] * len(table))

    def test_budget_and_disclosures(self):
        for b in boundaries():
            policy = plan(None, b, "screen")

            def execute(action, entry, state):
                if action == "screen":
                    return [0, 4], entry, 0, 0
                if action == "extend":
                    self.assertEqual(state, entry)
                return [4, 0], None, 0, 0

            run = dispatch(["fixture", 15, b.n], b, policy, 5, execute)
            self.assertTrue(run["reject"])
            if b.r == 1:
                self.assertEqual(run["units"], 2 * b.n + 1)
                self.assertEqual([x[0] for x in run["actions"]][-2:], ["screen", "direct"])
