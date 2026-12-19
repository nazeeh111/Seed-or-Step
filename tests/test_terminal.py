import itertools
import unittest
from collections import deque
from fractions import Fraction as F

from seedstep.terminal import Rule
from study.deadline import boundaries


class TerminalTest(unittest.TestCase):
    def test_fresh_trigger(self):
        rule = Rule.fit(4, F(7, 20), F(79233, 3200000), [[15, 0, 5], [0, 0, 0], [3, 0, 17]])
        self.assertEqual(rule.replace, frozenset({0}))
        for x, coin, answer, last in (
            (0, True, 1, "direct"),
            (2, True, 0, "screen"),
            (2, False, 1, "extend"),
        ):
            tape = deque([1, 1, 1, x, answer])
            actions = []

            def buy(action, tape=tape, actions=actions):
                actions.append(action)
                return tape.popleft()

            self.assertTrue(rule.test(buy, lambda p, k=coin: k))
            self.assertEqual(actions[-1], last)
        self.assertFalse(rule.test(lambda _: 0, lambda _: True))

    def test_power_and_price_enumeration(self):
        for b in boundaries():
            # n=2 enumeration with the same band parameters.
            for u, v in itertools.product(range(5), repeat=2):
                population = [(0, int(i < u)) for i in range(4)] + [
                    (1, int(i < v)) for i in range(4)
                ]
                q = F(u + v, 8)
                for selected in (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})):
                    rule = Rule(2, b.t, b.r, selected)
                    power = cost = F(0)
                    for pairs in itertools.product(population, repeat=3):
                        for coin in (True, False):
                            amount = [0]
                            pos = [-1]
                            p = [None]

                            def buy(op, amount=amount, pos=pos, pairs=pairs):
                                amount[0] += 1 + int(op == "direct")
                                pos[0] += int(op != "extend")
                                return pairs[pos[0]][int(op != "screen")]

                            def branch(prob, p=p, coin=coin):
                                self.assertIsNone(p[0])
                                p[0] = prob
                                return coin

                            decision = rule.test(buy, branch)
                            mass = F(1, 512) * (
                                F(1, 2) if p[0] is None else (p[0] if coin else 1 - p[0])
                            )
                            power += mass * decision
                            cost += mass * amount[0]
                            self.assertLessEqual(amount[0], 5)
                    credit = sum(
                        (q - b.t - (1 - b.t) * F(x, 4)) / 2
                        for i, x in enumerate((u, v))
                        if i in selected
                    )
                    self.assertEqual(power, q * (q + b.r * b.t * (1 - q) + b.r * credit))
                    expected = 2 * (1 + q * (1 - b.r * b.t))
                    if selected:
                        expected += b.r * q * (b.t + (1 + b.t) * len(selected) / 2)
                    self.assertEqual(cost, expected)
                    if q <= b.t:
                        self.assertLessEqual(power, rule.level)

    def test_reject_bad_input(self):
        for bad in (F(0), F(1), F(-1, 10)):
            with self.assertRaises(ValueError):
                Rule.fit(4, F(7, 20), bad)
        with self.assertRaises(ValueError):
            Rule.fit(4, F(7, 20), F(79233, 3200000), [[0, 1, -1]])
        with self.assertRaises(TypeError):
            Rule.fit(4, 0.35, F(79233, 3200000))
        rule = Rule.fit(4, F(7, 20), F(79233, 3200000))
        with self.assertRaises(ValueError):
            rule.test(lambda _: 2, lambda _: False)
