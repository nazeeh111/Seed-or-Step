import itertools
import math
import unittest
from fractions import Fraction as F

from study.critical_values import exact_coefficients, size_bound, verify


class CriticalTests(unittest.TestCase):
    def test_nuisance(self):
        for t in (F(7, 20), F(13, 20)):
            for s in range(7):
                v, d = exact_coefficients(3, t, s)
                for z in [F(0), F(1, 2), F(1)]:
                    h = z * min(t, 1 - t)
                    probs = (1 - t - h, 2 * h, t - h)
                    direct = sum(
                        math.prod(probs[i] for i in path)
                        for path in itertools.product(range(3), repeat=3)
                        if sum(path) >= s
                    )
                    blend = sum(
                        F(mass, d) * math.comb(3, k) * z**k * (1 - z) ** (3 - k)
                        for k, mass in enumerate(v)
                    )
                    self.assertEqual(direct, blend)
                    self.assertLessEqual(direct, size_bound(v, d, F(0), 2))

    def test_published_case(self):
        row = verify(96, F(13, 20), F(1, 120))
        self.assertEqual(row["cutoff"], 147)
        self.assertLessEqual(F(row["exact_upper"]), F(1, 120))
