"""Check the optimizer against direct probabilities and universal power bounds."""

import itertools
import math
import random
import unittest
from fractions import Fraction as F

from seedstep.terminal import history as h
from seedstep.terminal.optimize import solve, verify


def bern(i, n, p):
    return math.comb(n, i) * p**i * (1 - p) ** (n - i)


def evaluate_tensor(matrix, point):
    n = len(matrix) - 1
    weights = [[bern(i, n, p) for i in range(n + 1)] for p in point]
    return sum(
        int(matrix[i, j, k]) * weights[0][i] * weights[1][j] * weights[2][k]
        for i, j, k in itertools.product(range(n + 1), repeat=3)
    )


class HistoryTest(unittest.TestCase):
    def test_independent_tensor_against_forward_probabilities(self):
        rng = random.Random(122)
        for cap, reserve, t in [
            (2, True, F(1, 3)),
            (4, False, F(2, 5)),
            (9, True, F(7, 20)),
            (9, False, F(45, 103)),
        ]:
            g = h.space(cap, reserve)

            def coin():
                return rng.randrange(h.DEN + 1)

            table = [
                [coin()] if not arcs else [coin(), coin()] if len(arcs[0]) == 3 else [0, 0]
                for arcs in g.branches
            ]
            poly, den = h.tensor(g, t, table)
            top, _ = h.bound_size(g, t, table, F(0), splits=4)
            self.assertLessEqual(top, 1)
            for coords in [(F(1), F(0), F(0)), (F(4, 5), F(7, 8), F(1, 3)), (F(0), F(1), F(1))]:
                p = h.joint(t * coords[0], *coords[1:])
                prob, cost, starts, finishes = h.evaluated(g, table, F(1), p)
                self.assertEqual(prob, evaluate_tensor(poly, coords) / den)
                self.assertEqual(cost, starts + finishes)
                self.assertLessEqual(prob, top)
                self.assertLessEqual(cost, cap)
            self.assertEqual(h.upper(g, p, t, F(1, 20), []), 1)

    def test_exact_subdivision_and_upper(self):
        g = h.space(5)
        table = [
            [h.DEN // 2] * 2 if br else [int(i % 2 == 1) * h.DEN] for i, br in enumerate(g.branches)
        ]
        poly, _den = h.tensor(g, F(7, 20), table)
        point = (F(5, 9), F(4, 9), F(1, 3))
        for j in range(3):
            for side, box in enumerate(h.bisect(poly, j)):
                q = list(point)
                q[j] = (q[j] + side) / 2
                self.assertEqual(
                    evaluate_tensor(box, point), evaluate_tensor(poly, q) * 2**g.degree
                )
        with self.assertRaises(ValueError):
            h.upper(g, h.law((1, 2, 3, 4)), F(7, 20), F(1, 20), [(F(1), F(0), F(2), F(1))])

    def test_masking_limit_and_tamper(self):
        t = F(7, 20)
        eta = t**2 / 2
        for cap in [4, 5]:
            out = solve([4, 0, 0, 6], cap, t, eta)
            size, low, high = verify(out)
            theoretical = eta * (F(3, 5) / t) ** 2
            self.assertLessEqual(size, eta)
            self.assertLessEqual(low, theoretical)
            self.assertGreaterEqual(high, theoretical)
            self.assertLess(high - low, F(1, 5000))
            with self.assertRaises(ValueError):
                verify({**out, "lower": "0"})
            with self.assertRaises(ValueError):
                verify({**out, "factor": "3/2"})

    def test_numpy_integer_boundaries(self):
        import warnings

        import numpy as np

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rows = [55, 5, 5, 35]
            reference = solve(rows, 9, F(7, 20), F(79233, 3200000), rounds=1)
            converted = solve(
                np.array(rows),
                9,
                F(np.int64(7), np.int64(20)),
                F(np.int64(79233), np.int64(3200000)),
                rounds=1,
            )
            self.assertEqual(verify(reference), verify(converted))
            self.assertEqual(converted, reference)

    def test_no_information_control(self):
        eta = F(1, 2) ** 2 * F(3, 2)
        exact = F(3, 4) ** 2 + F(3, 4) * F(1, 2) * F(1, 4)
        # A previous LP can leave a different HiGHS thread pool active.
        # Check the default proposal, then refine to the original width target
        # also when the search takes its interior-point fallback.
        previous = F(1)
        for rounds in (10, 32):
            data = solve([1, 3, 1, 3], 5, F(1, 2), eta, rounds=rounds)
            size, lower, upper = verify(data)
            self.assertLessEqual(size, eta)
            self.assertLessEqual(lower, exact)
            self.assertGreaterEqual(upper, exact)
            self.assertLessEqual(upper - lower, previous)
            previous = upper - lower
            if previous < F(1, 10000):
                break
        self.assertLess(previous, F(1, 10000))

    def test_observation_order(self):
        g = h.space(5)
        table = [[0, h.DEN] if arcs else [h.DEN] for arcs in g.branches]
        stages = []

        def buy(mode):
            stages.append(mode)
            return int(len(stages) > 1)

        self.assertTrue(h.test(g, table, F(1), buy, lambda n: 0))
        self.assertEqual(stages, ["screen", "screen", "extend", "screen", "extend"])
