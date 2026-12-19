"""Analytic and constructed-input checks for the deadline challenger."""

import itertools
import math
import random
import unittest
from types import SimpleNamespace

from seedstep.evidence import Bet, Decision, Evidence
from seedstep.policy import Counts, proposal
from seedstep.solver import YS, Law, stage
from study.challenger import _growth, _last_block, _projection, _stake, plan

METHOD = SimpleNamespace(tuning=(), block=8)
PERSISTENT = Law(
    (0.4, 0.2, 0.4),
    ((0.98, 0.01, 0.01), (0.01, 0.98, 0.01), (0.01, 0.01, 0.98)),
)


def choose(law, evidence, b=480, counts=None, method=METHOD, nonce=9):
    return plan(law, evidence, *proposal(law, evidence), 1, 7, b, method, nonce, counts)


class ChallengerTests(unittest.TestCase):
    def test_projection_and_binary_threshold(self):
        for t in (0.35, 0.65):
            for q in ((0.02, 0.95, 0.03), (0.95, 0.04, 0.01), (0.02, 0.08, 0.9)):
                k, ratios = _projection(q, t)
                r = tuple(p * u for p, u in zip(q, ratios))
                self.assertAlmostEqual(sum(r), 1.0)
                self.assertAlmostEqual(r[1] / 2 + r[2], t)
                for y, p, v in zip(YS, q, r):
                    self.assertAlmostEqual(p, v * (1 + k * (y - t)))
            r = (1 - t, 0.0, t)
            target = 0.071
            s = _stake(r, t, target, 0.0, 0.0)
            self.assertAlmostEqual(_growth(r, t, s), target, delta=3e-6)

            def required_fraction(bet, t=t, target=target):
                win = math.log(1 + bet * (1 - t))
                loss = math.log(1 - bet * t)
                return (target - loss) / (win - loss)

            grid = (required_fraction(i / (1000 * t)) for i in range(1, 1000))
            self.assertLessEqual(required_fraction(s), min(grid) + 1e-10)

    def test_pointwise_identity_after_rounding(self):
        # Include both unobserved endpoints and genuine zeros in the prefix.
        counts = Counts(3)
        for x, y in [(0, 0.0), (1, 0.5), (2, 1.0), (2, None)] * 10:
            counts.add(x, y)
        for law, history in [(PERSISTENT, None), (counts.forecast(), counts)]:
            for tuning in [(), (0.7, 0.35), (1.15, 0.7)]:
                e = Evidence(2)
                method = SimpleNamespace(tuning=tuning, block=8)
                dec = choose(law, e, counts=history, method=method)
                self.assertLess(min(dec.propensity), 1)
                self.assertEqual(dec, choose(law, e, counts=history, method=method, nonce=83))
                for x, p in enumerate(dec.propensity):
                    self.assertGreater(p, 0)
                    self.assertTrue((p * 65536).is_integer())
                    skip = dec.observe(x, None) if p < 1 else (1, 1)
                    for y in YS:
                        paid = dec.observe(x, y)
                        for j, bet in enumerate((dec.up, dec.down)):
                            self.assertGreater(min(skip[j], paid[j]), 0)
                            u = 1 - y if j else y
                            self.assertAlmostEqual(
                                p * paid[j] + (1 - p) * skip[j],
                                1 + bet.stake * (u - bet.target),
                                places=12,
                            )
        self.assertEqual(counts.n, 40)
        self.assertEqual(sum(map(sum, counts.paid)), 30)

    def test_information_and_deadline_change_actions(self):
        e = Evidence(2)
        flat = Law(PERSISTENT.mass, ((0.4, 0.2, 0.4),) * 3)
        self.assertEqual(choose(flat, e).propensity, (1.0,) * 3)
        base = choose(PERSISTENT, e)
        self.assertLess(min(base.propensity), 0.95)
        self.assertGreater(choose(PERSISTENT, e, b=88).up.stake, base.up.stake)
        e.up.current[0] = -1.5
        self.assertGreater(choose(PERSISTENT, e).up.stake, base.up.stake)
        e.up.peak[0] = e.cut
        self.assertEqual(choose(PERSISTENT, e).up.target, e.targets[1])
        self.assertEqual(choose(PERSISTENT, e, b=8).propensity, (1.0,) * 3)
        with self.assertRaises(ValueError):
            choose(PERSISTENT, e, b=7)

    def test_selective_price_on_tilt_and_reflection(self):
        law = Law((0.1, 0.1, 0.8), PERSISTENT.conditional)
        e = Evidence(1)
        dec = choose(law, e)
        mirrored = choose(law.reflected(), e)
        self.assertEqual(dec.propensity, mirrored.propensity)
        self.assertEqual((dec.up, dec.down), (mirrored.down, mirrored.up))
        bet = dec.up
        self.assertEqual(bet.target, e.targets[1])
        q = tuple(sum(v * w for v, w in zip(col, law.mass)) for col in zip(*law.conditional))
        _, ratios = _projection(q, bet.target)
        full = active = cost = prob = 0.0
        for x, p in enumerate(dec.propensity):
            for i, y in enumerate(YS):
                w = 1 + bet.stake * (y - bet.target)
                mass = law.mass[x] * law.conditional[x][i] * ratios[i] * w
                prob += mass
                full += mass * math.log(w)
                active += mass * p * math.log(dec.observe(x, y)[0])
                if p < 1:
                    active += mass * (1 - p) * math.log(dec.observe(x, None)[0])
                cost += mass * (1 + 7 * p)
        self.assertAlmostEqual(prob, 1.0)
        self.assertLess(cost, 8.0)
        self.assertGreater(active / cost, full / 8)

    def test_last_block_first_passage_by_path_enumeration(self):
        q, t, gap, n, base = (0.14, 0.28, 0.58), 0.35, 1.2, 4, 0.48

        def exact(s):
            prob = 0.0
            for path in itertools.product(range(3), repeat=n):
                value = 0.0
                for y in path:
                    value += math.log(1 + s * (YS[y] - t))
                    if value >= gap:
                        prob += math.prod(q[i] for i in path)
                        break
            return prob

        choice = _last_block(q, t, gap, n, base)
        grid = (base, base * 0.75, base * 0.5, base * 1.25, 0.999999 / t)
        self.assertAlmostEqual(exact(choice), max(map(exact, grid)))
        self.assertGreater(exact(choice), exact(base))

    def test_settled_histories_resolve_deterministic_laws(self):
        for y, status in zip(YS, ("inferior", "equivalent", "superior")):
            rng = random.Random(1011)
            counts, e, b = Counts(3), Evidence(2), 512
            s = round(stage(counts.forecast(), 0.35, 0).stake, 9)
            warm = Bet(0.35, s, (0.0,) * 3)
            dec = Decision((1.0,) * 3, warm, warm)
            while b >= 8 and e.status == "unresolved":
                if counts.n % 8 == 4:
                    dec = choose(counts.forecast(), e, b, counts)
                x = counts.n % 3
                paid = rng.getrandbits(16) < dec.propensity[x] * 65536
                observed = y if paid else None
                b -= 1 + 7 * paid
                counts.add(x, observed)
                e.add(dec, x, observed)
                self.assertTrue(e.covered(y))
            self.assertEqual(e.status, status)
            self.assertGreaterEqual(b, 0)


if __name__ == "__main__":
    unittest.main()
