from fractions import Fraction as F
from unittest import TestCase

from seedstep.terminal import history
from study.pruning import expected


class PruningTest(TestCase):
    def test_enumerate_uniform(self):
        for budget in (3, 4, 5):
            g = history.space(budget)
            coins = [
                [history.DEN // 2, history.DEN] if a else [history.DEN * (i % 5) // 4]
                for i, a in enumerate(g.branches)
            ]
            law = history.law([17, 3, 1, 14])
            p, w = expected(
                {"budget": budget, "reserve": True, "factor": "1/2", "coins": coins}, law
            )
            actions, labels = g.branches, coins

            def enumerate_at(i, u, actions=actions, labels=labels, law=law):
                if not actions[i]:
                    return (
                        {int(u < F(labels[i][0], 2 * history.DEN))},
                        F(0),
                        F(int(u < F(labels[i][0], 2 * history.DEN))),
                    )
                outcomes = set()
                work = power = F(0)
                for x, row in enumerate(actions[i]):
                    discard, cost, rate = enumerate_at(row[0], u)
                    a = F(labels[i][x], history.DEN)
                    px = law[2 * x] + law[2 * x + 1]
                    if a < 1:
                        outcomes |= discard
                        work += (1 - a) * px * cost
                        power += (1 - a) * px * rate
                    if a:
                        child = set()
                        for j, k in enumerate(row[1:]):
                            mask, cost, rate = enumerate_at(k, u)
                            child |= mask
                            work += a * law[2 * x + j] * cost
                            power += a * law[2 * x + j] * rate
                        work += a * px * int(len(child) > 1)
                        outcomes |= child
                return outcomes, work + int(len(outcomes) > 1), power

            runs = [enumerate_at(0, F(i, 8)) for i in range(8)]
            self.assertEqual(w, sum(r[1] for r in runs) / 8)
            self.assertEqual(p, sum(r[2] for r in runs) / 8)

    def test_certain_abstention_is_free(self):
        g = history.space(8)
        table = [[0, 0] if x else [0] for x in g.branches]
        self.assertEqual(
            expected({"budget": 8, "reserve": True, "factor": "1", "coins": table}, [1, 1, 1, 1]),
            (0, 0),
        )
