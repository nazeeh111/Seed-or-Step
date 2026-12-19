"""Boundary and underflow cases from independent mathematical review."""

import math
import unittest

from seedstep.evidence import Bet, Decision, Evidence
from seedstep.solver import Law, program
from study.controller import Arm
from study.designs import CASH, Method
from study.fast import solve
from study.gates import fixed_cut
from study.theory import evaluate


class Review(unittest.TestCase):
    def test_thin_bin_realized_value(self):
        # Draw 225 of study.theory.verify(). Original loss reserve rounded to L(0).
        q = Law(
            (0.0937387266645711, 0.5642718190182071, 0.3419894543172217),
            (
                (0.9892798547970195, 0.0010281755973557656, 0.009691969605624668),
                (0.07512281613856725, 0.005729789390850514, 0.9191473944705822),
                (0.018606119625976116, 0.4653888663810055, 0.5160050139930183),
            ),
        )
        v, plans = program(q, 0.35, 1, 2, 48)
        for b, p in enumerate(plans):
            bet = Bet(0.35, p.stake, p.reserve)
            bet.validate(p.probability)
            self.assertAlmostEqual(v[b], evaluate(q, 0.35, plans[: b + 1], 1, 2), places=11)
        native = plans[:3]
        for b in range(3, 49):
            plan = solve(q, 0.35, 1, 2, b, "finite")
            Bet(0.35, plan.stake, plan.reserve).validate(plan.probability)
            native.append(plan)
            self.assertAlmostEqual(evaluate(q, 0.35, native, 1, 2), v[b], places=8)
        for b in (4, 5, 8, 11, 14):
            p = plans[b]
            self.assertGreater(p.probability[0], 0)
            self.assertLess(p.reserve[0], 1 - p.stake * 0.35)
        self.assertAlmostEqual(v[4], 0.5228982130937194, places=10)

    def test_touching_excluded_endpoints(self):
        for t, u in ((0.65, 0.35), (0.35, 0.65), (0.5, 0.5)):
            act = Decision((63 / 64,), Bet(t, 0.5, (0.625,)), Bet(u, 0.5, (0.625,)))
            e = Evidence(1)
            self.assertEqual(e.add(act, 0, None), (40.0, 40.0))
            self.assertFalse(e.covered(t))
            self.assertEqual(e.status, "conflict")
            self.assertIsNone(e.interval())

    def test_cash_no_purchase(self):
        b = Bet(0.65, 0.0, (1.0,))
        plan = Decision((0.0,), b, b)
        self.assertEqual(plan.observe(0, None), (1.0, 1.0))
        with self.assertRaises(ValueError):
            plan.observe(0, 1.0)

    def test_mixture_conflict_abstains(self):
        a = Arm(1, Method("mix", "mixture"), ())
        for i, y in enumerate([2] * 11 + [0] * 20):
            a.consume(1, y, CASH, 8)
            if a.status != "unresolved":
                a.finalize()
                self.assertEqual(i, 30)
        self.assertEqual(a.status, "conflict")

    def test_fixed_law_is_essential(self):
        # The fixed-sample guarantee explicitly requires iid ternary outcomes.
        # This non-iid example of equal means violates the putative weaker condition.
        tail = 0.65
        s = fixed_cut(96, tail, 1 / 120)
        self.assertEqual(s, 147)
        p = sum(
            math.comb(95, k)
            * tail**k
            * (1 - tail) ** (95 - k)
            * (0.7 * (2 * k + 1 >= s) + 0.3 * (2 * k + 2 >= s))
            for k in range(96)
        )
        self.assertGreater(p, 1 / 120)
