import itertools
import json
import math
import random
import unittest
import uuid
from pathlib import Path

from seedstep.cli import Demonstration
from seedstep.evidence import Bet, Decision, Evidence
from seedstep.policy import Counts, action, choose
from seedstep.session import Controller, Design, audit, canonical, run, seal
from seedstep.solver import YS, Law, fixed, program, stage, stationary, threshold

Q = Law((0.5, 0.5), ((0.01, 0.01, 0.98), (0.40, 0.01, 0.59)))


class Optimization(unittest.TestCase):
    def test_three_units(self):
        values, plans = program(Q, 0.65, 1, 1, 3)
        self.assertAlmostEqual(values[2], 0.0474436, places=6)
        self.assertAlmostEqual(values[3], 0.0556186, places=6)
        self.assertAlmostEqual(plans[3].stake, 0.543517, places=5)
        self.assertAlmostEqual(plans[3].probability[0], 0.504503, places=5)
        self.assertAlmostEqual(plans[3].probability[1], 0.979205, places=5)
        self.assertAlmostEqual(
            fixed(Q, 0.65, plans[3].probability).growth, plans[3].growth, places=8
        )

    def test_independent_screens_have_no_value(self):
        q = Law((0.4, 0.6), ((0.18, 0.08, 0.74),) * 2)
        for c, d in ((1, 1), (1, 7), (3, 2)):
            values, _ = program(q, 0.65, c, d, 33)
            for b, v in enumerate(values):
                self.assertAlmostEqual(v, values[c + d] * (b // (c + d)), places=9)

    def test_exhaustive_null_dominance(self):
        for t in (0.35, 0.65):
            _, plans = program(Q, t, 1, 4, 30)
            for pl in plans[5:]:
                dec = action(Q, (t, 0.35), 0, pl)
                for x, p in enumerate(dec.propensity):
                    for y in YS:
                        full = dec.observe(x, y)
                        skip = dec.observe(x, None) if p < 1 else (0, 0)
                        for b, v, f, g in zip((dec.up, dec.down), (y, 1 - y), full, skip):
                            self.assertGreater(f, 0)
                            self.assertAlmostEqual(
                                p * f + (1 - p) * g, 1 + b.stake * (v - b.target), places=12
                            )
                            if p < 1 and b.stake:
                                prediction = b.target + (g - 1) / b.stake
                                self.assertAlmostEqual(
                                    f, 1 + b.stake * (prediction - b.target + (v - prediction) / p)
                                )

    def test_rate_bound_and_price(self):
        rr = random.Random(0)
        for _ in range(18):
            rows = [tuple(rr.uniform(0.01, 1.0) for _ in YS) for i in range(3)]
            law = Law((0.2, 0.3, 0.5), tuple(tuple(k / sum(r) for k in r) for r in rows))
            t = 0.35
            c, d = rr.randint(1, 4), rr.randint(1, 7)
            v, plans = program(law, t, c, d, 38)
            full = stage(law, t, 0)
            rate = stationary(law, t, c, d).rate(law, c, d)
            for b, x in enumerate(v):
                self.assertLessEqual(x, rate * b + 1e-9)
                self.assertGreaterEqual(x, rate * (b - c - d) - 1e-9)
                if b >= c + d and full.stake:
                    h = v[b - c] - v[b - c - d]
                    edge = min(threshold(r, full.stake, t) for r in law.conditional)
                    if h < edge - 1e-9:
                        self.assertEqual(plans[b].probability, (1.0,) * 3)
                    if h > edge + 1e-9:
                        self.assertLess(min(plans[b].probability), 1.0)

    def test_boundaries_and_equivalence(self):
        e = Evidence(1)
        law = Law((1.0,), ((0.01, 0.98, 0.01),))
        d = choose(law, e, 1, 1, 100, "full")
        for _ in range(40):
            e.add(d, 0, 0.5)
            if e.status != "unresolved":
                break
        self.assertEqual(e.status, "equivalent")
        self.assertTrue(e.covered(0.5))
        self.assertFalse(e.covered(0.35))
        self.assertFalse(e.covered(0.65))
        self.assertTrue(0.35 < e.interval()[0] < e.interval()[1] < 0.65)

    def test_exact_null_crossing_small_tree(self):
        # Arbitrary adverse relation of screen to endpoint. Include all coin branches.
        t = 0.65
        forecast = stage(Q, t, 0.025)
        null = (((0, 1.0), 0.15), ((1, 1.0), 0.5), ((0, 0.0), 0.35))
        branches = []
        for (x, y), mass in null:
            p, z = forecast.probability[x], forecast.reserve[x]
            branches.append((mass * p, (1 + forecast.stake * (y - t) - z) / p))
            if p < 1:
                branches.append((mass * (1 - p), z / (1 - p)))
        self.assertAlmostEqual(sum(w * f for w, f in branches), 1)
        rejected = 0
        for path in itertools.product(branches, repeat=5):
            w = stake = 1.0
            peak = 1.0
            for prob, factor in path:
                w *= prob
                stake *= factor
                peak = max(peak, stake)
            rejected += w * (peak >= 2)
        self.assertGreater(rejected, 0.0)
        self.assertLessEqual(rejected, 0.5)

    def test_fail_closed(self):
        for q in (0.0, 1.0, math.nan):
            with self.assertRaises(ValueError):
                program(Q, q, 1, 1, 3)
        with self.assertRaises(ValueError):
            Decision((0.25,), Bet(0.65, 1.0, (0.6,)), Bet(0.35, 0.0, (0.75,)))
        with self.assertRaises(ValueError):
            Decision((0.0,), Bet(0.65, 1.0, (0.0,)), Bet(0.35, 0.0, (1.0,)))
        c = Counts(2)
        c.add(1, 1.0)
        d = choose(c.forecast(), Evidence(1), 1, 7, 40)
        self.assertEqual(d.down.stake, 0)
        self.assertEqual(d.down.reserve, tuple(1 - p for p in d.propensity))


class Visibility(unittest.TestCase):
    def test_protocol(self):
        c = Controller(Design(budget=8))
        with self.assertRaises(RuntimeError):
            c.settle(1.0)
        self.assertEqual(c.start()["comparison"], 0)
        with self.assertRaises(RuntimeError):
            c.start()
        self.assertTrue(c.screen(1)["extend"])
        with self.assertRaises(RuntimeError):
            c.screen(0)
        with self.assertRaises(ValueError):
            c.settle(None)
        c.settle(0.5)
        with self.assertRaises(StopIteration):
            c.start()
        self.assertEqual(c.report()["spent"], 8)
        self.assertEqual(c.report()["reason"], "budget")

    def test_reconstruct_or_reject(self):
        path = Path(f".test-{uuid.uuid4().hex}.jsonl")
        self.addCleanup(path.unlink, missing_ok=True)
        result = run(Design(budget=70), Demonstration(), path)
        replay = audit(path, expected=result["sha256"])
        self.assertEqual(replay["report"], result["report"])
        with self.assertRaises(FileExistsError):
            run(Design(), Demonstration(), path)
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:4] + ["not even JSON"]) + "\n")
        self.assertEqual(audit(path, 1)["rounds"], 1)
        with self.assertRaises(ValueError):
            audit(path)
        # Re-seal a forged choice. Replay must still reject.
        events = [json.loads(row)["event"] for row in lines]
        events[4]["comparison"] = 0
        head = ""
        with path.open("w") as stream:
            for event in events:
                head = seal(head, event)
                print(canonical({"event": event, "sha256": head}), file=stream)
        with self.assertRaisesRegex(ValueError, "invalid transition"):
            audit(path)
        path.write_text("\n".join(lines[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit(path)
