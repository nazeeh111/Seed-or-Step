"""Reference vs native calculations, blind-policy invariance and source tests."""

import copy
import itertools
import random
import unittest

import numpy as np

from seedstep.solver import Law, fixed, program, stationary
from study.controller import Controller, pack
from study.designs import Method, variance_design
from study.fast import solve
from study.gates import fixed_cut
from study.theory import examples
from study.training import RECIPES, Dataset, Pair
from study.trial import conduct, replay, run, score
from study.worlds import Synthetic


class Numeric(unittest.TestCase):
    def test_compiled_against_reference(self):
        rng = random.Random(73)

        def row():
            xs = [rng.random() ** 2 + 0.01 for _ in range(3)]
            return tuple(v / sum(xs) for v in xs)

        for _ in range(12):
            q = Law(row(), (row(), row(), row()))
            for t in (0.35, 0.65):
                if q.mean <= t:
                    continue
                _, p = program(q, t, 1, 7, 21)
                for mode, expected, args in [
                    ("stationary", stationary(q, t, 1, 7), ()),
                    ("fixed", fixed(q, t, (0.13, 0.94, 1.0)), (0.13, 0.94, 1.0, -1.0)),
                    ("finite", p[-1], ()),
                ]:
                    actual = solve(q, t, 1, 7, 21, mode, args)
                    self.assertAlmostEqual(actual.growth, expected.growth, places=7)
                    if expected.stake > 1e-6:
                        self.assertAlmostEqual(actual.stake, expected.stake, places=6)
                        np.testing.assert_allclose(
                            actual.probability, expected.probability, atol=1e-6
                        )
                        np.testing.assert_allclose(actual.reserve, expected.reserve, atol=1e-6)

    def test_full_control_handles_tie_nuisance(self):
        for t in (0.35, 0.65):
            for n in (2, 7, 13, 37, 64):
                s = fixed_cut(n, t, 0.025)
                for a in np.linspace(0, 2 * min(t, 1 - t), 81):
                    q = [1 - t - 0.5 * a, a, t - 0.5 * a]
                    dist = np.array([1.0])
                    for _ in range(n):
                        dist = np.convolve(dist, q)
                    self.assertLessEqual(sum(dist[s:]), 0.025 + 1e-12)

    def test_variance_optimum(self):
        q = Law((0.3, 0.3, 0.4), ((0.01, 0.01, 0.98), (0.4, 0.2, 0.4), (0.8, 0.1, 0.1)))
        p = variance_design(q, 1, 7)

        def target(x):
            means = [r[1] / 2 + r[2] for r in q.conditional]
            within = sum(
                w * (r[1] / 4 + r[2] - m * m) / u
                for u, w, r, m in zip(x, q.mass, q.conditional, means)
            )
            between = sum(w * (m - q.mean) ** 2 for w, m in zip(q.mass, means))
            return (1 + 7 * sum(u * w for u, w in zip(x, q.mass))) * (within + between)

        grid = itertools.product([0.05, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0], repeat=3)
        self.assertLessEqual(target(p), min(map(target, grid)) + 1e-12)

    def test_adversarial_power(self):
        table = examples()
        r = table["crossing"]
        self.assertGreater(r["finite"], r["full"])
        self.assertLess(r["finite_power"], r["full_power"])
        self.assertAlmostEqual(r["full_power"], 0.51612927, places=6)
        self.assertAlmostEqual(r["finite_power"], 0.34593333, places=6)
        self.assertLess(table["shift"]["swap"], 0)
        self.assertEqual(table["stake"]["optimal_power"], 0)
        self.assertGreater(table["shape"]["optimal"], table["shape"]["common"])


class InUse(unittest.TestCase):
    def test_resume_real_network(self):
        def example():
            rng = np.random.default_rng(3)
            x = rng.normal(size=(64, 6))
            y = (x[:, 0] * x[:, 1] > 0).astype(np.int32)
            return Dataset(x, y, 48, 2, "fixture", "")

        data = example()
        ref = Pair(data, 0, RECIPES[1])
        endpoint = ref.advance(64)
        staged = Pair(data, 0, RECIPES[1])
        staged.advance(8)
        early = staged.weights.copy()
        restored = Pair.restore(data, RECIPES[1], staged.checkpoint())
        self.assertEqual(restored.advance(64), endpoint)
        self.assertFalse(np.array_equal(early, restored.weights))
        np.testing.assert_array_equal(ref.weights, restored.weights)
        np.testing.assert_array_equal(ref.velocity, restored.velocity)

    def test_logged_schedule_and_no_lookahead(self):
        class Masked:
            key = ("development", "noisy", 2)

            def __init__(self, replace):
                self.asked = []
                self.hidden = []
                self.replace = replace

            def start(self, i, n):
                self.asked.append((i, n))
                self.hidden.append(self.replace)
                return (n + i) % 3

            def finish(self):
                self.hidden[-1] = None
                return int((sum(self.asked[-1]) % 3) > 0) * 2

            def __getattr__(self, k):
                raise AssertionError(k)

        method = Method("constant", "constant", tuning=(0.25,), warm=0)
        worlds = [Masked(v) for v in (0, 2)]
        records = [conduct(method, w, (2, 9, 1, 7, 404))[0] for w in worlds]
        self.assertNotEqual(worlds[0].hidden, worlds[1].hidden)
        for k in ("events", "plans", "result"):
            self.assertEqual(records[0][k], records[1][k])
        r = copy.deepcopy(records[0])
        pos = next(j for j, row in enumerate(r["events"]) if row[2] == -1)
        r["events"][pos][2] = 2
        if pos > 0:
            self.assertEqual(replay(r, method, until=pos).steps, pos)
        with self.assertRaisesRegex(ValueError, "false disclosure"):
            replay(r, method)
        r = copy.deepcopy(records[0])
        r["plans"][0][2] = 65536
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            replay(r, method)

    def test_change_unseen_suffix(self):
        for kind in (
            "finite",
            "stationary",
            "variance",
            "agent",
            "mixture",
            "group",
            "fixed",
            "rollout",
        ):
            opts = {"agent": (4, 0.12), "fixed": (1.0, 1.0), "group": (0.5, 1.0)}
            m = Method(kind, kind, tuning=opts.get(kind, ()))

            def history(changed, m=m):
                c = Controller(m, 2, 10, 1, 7, 42)
                source = Synthetic(("development", "noisy", 3))
                trace = []
                for step in range(15):
                    launch = c.launch()
                    if not launch:
                        break
                    i, n, plan, _ = launch
                    x = source.start(i, n)
                    if changed and step >= 9:
                        x = (x + 1) % 3
                    buy, ticket = c.screen(x)
                    trace.append((i, pack(plan), x, buy, ticket))
                    c.settle(source.finish() if buy else -1)
                return trace

            original, alternative = history(False), history(True)
            self.assertEqual(original[:9], alternative[:9])
            self.assertEqual(original[9][:2], alternative[9][:2])
            self.assertNotEqual(original[9][2], alternative[9][2])

    def test_stop_audit(self):
        key = ("development", "reversal", 0)
        for kind in (
            "stationary",
            "finite",
            "mixture",
            "full",
            "agent",
            "constant",
            "variance",
            "group",
        ):
            m = Method(
                kind,
                kind,
                tuning={"agent": (4, 0.12), "constant": (0.25,), "group": (0.5, 1.0)}.get(kind, ()),
            )
            r, c = run(key, m)
            self.assertTrue(0 <= c.left <= c.budget)
            self.assertEqual(r["result"], replay(r, m).finish())
            self.assertEqual(r["result"], replay(r, m, verify_plans=False).finish())
            self.assertIn(score(r, c)["coverage"], (0, 1))
            edited = copy.deepcopy(r)
            edited["result"]["used"] -= 1
            with self.assertRaises(ValueError):
                replay(edited, m, verify_plans=False)
