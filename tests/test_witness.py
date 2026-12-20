"""Enumerate observable branches of a witness and compare with its certificate."""

import unittest
from fractions import Fraction as F
from itertools import product

from seedstep.terminal.ceiling import Witness, envelope, trades


class Next(Exception):
    pass


def enumerate_tree(witness, x, p):
    """Run real callbacks on every reachable prefix. Low labels are never paid for."""
    cap = witness.n * (witness.c + witness.d) + witness.c

    def walk(prefix):
        paid = step = 0
        opened = None

        def observed(prob):
            nonlocal step
            if len(prefix) == step:
                raise Next(prob)
            step += 1
            return prefix[step - 1]

        def buy(op):
            nonlocal paid, opened
            if op == "screen":
                paid += witness.c
                if paid + witness.d * witness.reserve > cap:
                    raise ValueError("insufficient starting balance")
                opened = observed(x)
                return opened
            if op != "extend" or opened != 1:
                raise ValueError("unfunded or unnecessary endpoint")
            opened = None
            paid += witness.d
            if paid > cap:
                raise ValueError("over cap")
            return observed(p / x)

        try:
            return F(witness.test(buy, observed)), paid
        except Next as waiting:
            prob = waiting.args[0]
        out, max_work = F(0), 0
        for bit, weight in enumerate((1 - prob, prob)):
            if weight:
                ans, work = walk(prefix + (bit,))
                out += weight * ans
                max_work = max(max_work, work)
        return out, max_work

    return walk(())


class TestExecutableWitness(unittest.TestCase):
    def test_observation_tree(self):
        for n, t, q, c, d, reserve in [
            (4, F(7, 20), F(2, 5), 1, 1, True),
            (9, F(13, 20), F(7, 10), 1, 1, True),
            (9, F(13, 20), F(79, 80), 1, 1, True),
            (2, F(1, 2), F(4, 5), 2, 1, False),
            (4, F(3, 5), F(2, 3), 1, 2, True),
        ]:
            r = F(1, 2)
            w = Witness.fit(n, t, r, q, c, d, reserve)
            self.assertIsNotNone(w)
            eta = t**n * (1 + r * (1 - t))
            for x, p in [(q, q), (w.a, t), (F(1, 4), F(1, 5)), (F(0), F(0))]:
                value, charge = enumerate_tree(w, x, p)
                self.assertEqual(value, w.rejection(x, p))
                if p <= t:
                    self.assertLessEqual(value, eta)
                if x == w.a and p == t:
                    self.assertEqual(value, eta)
                if x == q:
                    self.assertEqual(charge, n * (c + d) + c)
            gap = envelope(n, t, r, q, c, d, reserve)[2] - w.rejection(q, q)
            self.assertTrue(0 <= gap < F(1, 10**25))

    def test_binding_coin_at_nondyadic_tangent(self):
        t, q, r = F(1, 2), F(18, 25), F(96, 125)
        w = Witness.fit(2, t, r, q)
        self.assertEqual(w.a, F(3, 5))
        self.assertEqual(w.r * w.coefficients[1], 1)
        self.assertEqual(w.rejection(w.a, t), F(173, 500))
        self.assertEqual(w.rejection(q, q), F(256932, 390625))
        self.assertEqual(w.rejection(q, q), envelope(2, t, r, q)[2])
        # Just above this q, upper rounding pushes the coin above one.
        displaced = Witness.fit(2, t, r, q + F(1, 10**33))
        self.assertIsNotNone(displaced)
        self.assertLess(displaced.a, w.a)
        self.assertLessEqual(displaced.r * displaced.coefficients[1], 1)

    def test_last_screen_exception(self):
        t, q, r = F(1, 2), F(108, 125), F(1)
        for reserve, want in [(True, F("0.848019456")), (False, F("0.87340032"))]:
            w = Witness.fit(2, t, r, q, 2, 1, reserve)
            self.assertEqual(w.rejection(w.a, t), F(3, 8))
            self.assertEqual(enumerate_tree(w, q, q)[0], want)
            self.assertEqual(envelope(2, t, r, q, 2, 1, reserve)[2], want)
        _, one, upper = envelope(2, F(7, 20), r, q, 2, 1)
        self.assertEqual(one, upper)

    def test_integer_breaks(self):
        self.assertEqual(trades(3, 5, 3, True)[0], F(2, 3))
        self.assertEqual(trades(3, 5, 3, False)[0], F(2, 3))
        self.assertEqual(trades(2, 2, 1, True)[0], 1)
        self.assertEqual(trades(2, 2, 1, False)[0], F(2, 3))
        for c, d, n, reserve in product(range(1, 8), range(1, 8), range(2, 9), [True, False]):
            beta, choices = trades(n, c, d, reserve)
            self.assertLessEqual(F(c, c + d), beta)
            self.assertLessEqual(beta, 1)
            for low in (0, 1):
                for i in range(n + 1):
                    # Maximal number of high screens discarded given i high
                    # hits and 'low' discarded low screens. At i=0 the final
                    # start must retain the extension reserve if required.
                    remaining = (n - i) * (c + d) + (1 - low) * c - d * int(reserve and i == 0)
                    self.assertLessEqual(i + beta * (remaining // c), n + (1 - low) * beta)
            self.assertTrue(choices)

    def test_outside_region(self):
        self.assertIsNone(Witness.fit(2, F(1, 10), F(1, 2), F(1, 5)))
        with self.assertRaises(ValueError):
            Witness(2, F(1, 5), F(1), 1, 1, 2, F(1, 2))
        with self.assertRaises(ValueError):
            Witness.fit(3, F(1, 3), F(1), F(1, 2), c=0)
        w = Witness.fit(4, F(7, 20), F(1), F(11, 20))
        with self.assertRaises(ValueError):
            w.test(lambda op: 2)
