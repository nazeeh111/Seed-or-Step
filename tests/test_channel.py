"""An independent recursion over actions, including immediate stopping."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import product

from seedstep.terminal.ceiling import root_above, trades
from seedstep.terminal.fallback import Fallback
from study.channel import bounds
from study.deadline import Boundary


def penalized(p, q, price, c, d, cap, reserve):
    """Compute max power minus price times size. Each row holds miss and hit masses."""

    @cache
    def solve(cost, alt, dual):
        if not alt:
            return F(0)
        best = max(F(0), alt - dual)
        if cost < (c + d if reserve else c):
            return best
        value = F(0)
        for px, qx in zip(p, q, strict=True):
            skip = solve(cost - c, alt * sum(qx), dual * sum(px))
            pay = F(0)
            if cost >= c + d:
                pay = sum(
                    solve(cost - c - d, alt * y, dual * x) for x, y in zip(px, qx, strict=True)
                )
            value += max(pay, skip)
        return max(best, value)

    return solve(cap, F(1), price)


class TestScreenCeiling(unittest.TestCase):
    def test_costs_and_last_screen(self):
        for (c, d), reserve, n in product([(1, 1), (1, 3), (3, 1), (2, 3)], [True, False], [2, 4]):
            w, q = F(5, 4), F(3, 5)
            beta, _ = trades(n, c, d, reserve)
            t, a = q / w**beta.denominator, q / w**beta.numerator
            b = Boundary(t, n, F(3, 5))
            ell = (1 - q) / (1 - a)
            price = ell * (q / t) ** n
            upper = q**n * (1 - ell) + b.eta * price
            self.assertLessEqual(upper, bounds(q, b, c, d, reserve)[2])
            self.assertLess(bounds(q, b, c, d, reserve)[2] - upper, F(1, 10**26))
            for hit, miss in [(F(1), F(0)), (F(1, 5), F(3, 4)), (F(1, 2), F(1, 2))]:
                mapping = [(hit, miss), (1 - hit, 1 - miss)]
                alt = tuple(((1 - q) * v, q * u) for u, v in mapping)
                null = tuple(((1 - a) * v + (a - t) * u, t * u) for u, v in mapping)
                value = penalized(null, alt, price, c, d, n * (c + d) + c, reserve)
                self.assertLessEqual(value + b.eta * price, upper)
                if hit == 1:
                    self.assertEqual(value + b.eta * price, upper)

    def test_recovered_fraction(self):
        for n, t, r in product([2, 4, 9], [F(1, 4), F(3, 5)], [F(1, 3), F(1)]):
            b = Boundary(t, n, r)
            for k, j in product(range(5), repeat=2):
                table = [[k, 0, 2 * j], [4 - k, 0, 8 - 2 * j]]
                q = F(2, 3)
                base, one, _ = bounds(q, b)
                actual = Fallback.fit(b.n, b.t, b.eta, table).expectation(table)[0]
                self.assertEqual(actual, base + (one - base) * F(abs(k - j), 4))

    def test_round_outward(self):
        for n in (2, 5, 8):
            for x in [F(0), F(1), F(1, 2) ** n, F(331, 997)]:
                a = root_above(x, n)
                self.assertGreaterEqual(a**n, x)
                if x:
                    self.assertLess((a - F(1, 2**96)) ** n, x)
        b = Boundary(F(13, 20), 9, F(1, 3))
        self.assertEqual(bounds(F(1), b), (1, 1, 1))
        with self.assertRaises(ValueError):
            bounds(b.t, b)
        with self.assertRaises(ValueError):
            bounds(F(3, 4), b, -1, 2)
