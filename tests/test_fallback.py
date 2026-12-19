"""Exhaustive prefix checks for the second-chance rule and its cost threshold."""

import unittest
from fractions import Fraction as F
from itertools import product

from seedstep.terminal.fallback import Fallback


def direct_sum(rule, counts, c=1, d=1):
    """Split a decision tree into all eventual outcomes without using the formula."""
    total = sum(map(sum, counts))
    weights = [(F(2 * x + y, 2 * total), F(2 * z + y, 2 * total)) for x, y, z in counts]
    power = cost = F(0)
    queue = [([], F(1))]
    while queue:
        tape, prob = queue.pop()
        state = iter(tape)
        last = None
        used = 0

        def outcome(pairs, tape=tape, prob=prob, state=state):
            value = next(state, None)
            if value is None:
                for value, weight in pairs:
                    if weight:
                        queue.append((tape + [value], prob * weight))
                raise StopIteration
            return value

        def buy(action, outcome=outcome):
            nonlocal last, used
            if action == "direct":
                used += c + d
                return outcome([(i, sum(row[i] for row in weights)) for i in (0, 1)])
            if action == "screen":
                used += c
                last = outcome([(i, sum(row)) for i, row in enumerate(weights)])
                return last
            if action != "extend" or last is None:
                raise ValueError("illegal draw")
            used += d
            row = weights[last]
            last = None
            return outcome([(i, v / sum(row)) for i, v in enumerate(row)])

        try:
            reject = rule.test(buy, lambda p, branch=outcome: branch([(False, 1 - p), (True, p)]))
        except StopIteration:
            continue
        if used > rule.n * (c + d) + c:
            raise ValueError("overspend")
        power += prob * reject
        cost += prob * used
    return power, cost


class FallbackTest(unittest.TestCase):
    def test_price_and_probability(self):
        populations = (
            [[55, 0, 5], [5, 0, 35]],
            [[2, 6, 1], [0, 5, 4]],
            [[0, 1, 0], [1, 0, 0]],
            [[1, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 0, 1]],
        )
        for counts, n, r, c, d in product(populations, (2, 3, 4), [F(1), F(3, 7)], [1, 2], [1, 3]):
            t = F(7, 20)
            eta = t**n * (1 + r * (1 - t))

            def policy(bins, n=n, t=t, r=r):
                return Fallback(n, t, r, frozenset(bins))

            alternatives = []
            for selected in ([], [0], [1], [0, 1]):
                x = policy(selected)
                actual = direct_sum(x, counts, c, d)
                self.assertEqual(actual, x.expectation(counts, c, d))
                alternatives.append(actual)
            for price in [F(0), F(1, 200), F(7, 50)]:
                rule = Fallback.fit(n, t, eta, counts, screen_cost=c, extension_cost=d, price=price)
                p, w = rule.expectation(counts, c, d)
                from seedstep.terminal.fallback import profile

                q, _ = profile(counts)
                if q > t:
                    self.assertEqual(p - price * w, max(a - price * b for a, b in alternatives))
                else:
                    self.assertFalse(rule.replace)
                    self.assertLessEqual(p, eta)

    def test_reviewer_example(self):
        counts = [[55, 0, 5], [5, 0, 35]]
        b = Fallback.fit(4, F(7, 20), F(79233, 3200000), counts)
        self.assertEqual(b.replace, frozenset({0}))
        self.assertEqual(direct_sum(b, counts)[0], F(507, 12500))
        self.assertEqual(b.expectation(counts), direct_sum(b, counts))

    def test_null_grid(self):
        rule = Fallback(4, F(7, 20), F(1), frozenset({0}))
        for low_hit, low_miss, hit in product(range(6), range(6), range(8)):
            counts = [
                [low_miss * (20 - hit), 0, low_hit * hit],
                [(5 - low_miss) * (20 - hit), 0, (5 - low_hit) * hit],
            ]
            p, _ = rule.expectation(counts)
            self.assertLessEqual(p, rule.level)
            if hit == 7:
                self.assertEqual(p, rule.level)
