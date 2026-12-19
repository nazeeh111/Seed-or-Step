"""The adversarial comparisons are fixed, randomized tests with no empty calls."""

import itertools
import unittest
from fractions import Fraction as F
from math import prod

from study import replicate as trial
from study import replication_results as results
from study.deadline import law, marginal
from study.sensitivity import tail


class ReplicationTest(unittest.TestCase):
    def test_analytic_branch(self):
        table = [[5, 3, 0], [1, 1, 1], [0, 1, 3]]
        probs = marginal(law(table))
        for b in trial.cf.BANDS:
            n = b.n
            self.assertLessEqual(trial.certify(b), b.eta)
            p = w = F(0)
            for k, rate in (
                ((0, F(1, 10)), (1, F(9, 10))) if n == 9 else ((1, F(1, 2)), (2, F(1, 2)))
            ):
                for j in range(n + 1):
                    prob = sum(
                        prod(probs[y] for y in outcomes)
                        for outcomes in itertools.product((1, 2), repeat=j)
                        if outcomes.count(1) <= k
                    )
                    if j == n:
                        p += rate * prob
                    else:
                        w += rate * 2 * prob
            self.assertEqual((p, w), results.raw(table, n))

    def test_boundary_size(self):
        for b in trial.cf.BANDS:
            t = b.t
            for i in range(11):
                p = min(t, 1 - t) * F(i, 10)
                row = [int(v * 200) for v in (1 - t - p, 2 * p, t - p)]
                table = [row, [0] * 3, [0] * 3]
                for m in trial.METHODS:
                    prob, work = results.value(table, b, m, {"learned": [0], "priced": []})
                    self.assertLessEqual(prob, b.eta)
                    self.assertGreaterEqual(work, 1)
                    self.assertLessEqual(work, 2 * b.n + 1)

    def test_raw_outcome_draw(self):
        def src(action, index):
            return [6, 4], 0, 0

        for i, m in itertools.product(range(2), trial.METHODS):
            r = trial.run("test", 0, i, m, {"learned": [0, 1], "priced": []}, 10, src)
            self.assertTrue(r["reject"])
            self.assertGreater(len(r["actions"]), 0)
            self.assertLessEqual(r["units"], 2 * trial.cf.BANDS[i].n + 1)

    def test_poisson_binomial(self):
        self.assertAlmostEqual(tail([0.5, 0.5, 0.5], 2), 0.5)
        self.assertAlmostEqual(tail([0.025] * 56, 5), 0.012974943987, places=8)
