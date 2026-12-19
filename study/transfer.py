"""A disjoint fit/test check of the one-sided continuation prediction.

No simulator is queried. Sum over the held-out empirical distribution only
after freezing the law, side, target, propensity and stakes on the fit set.
"""

import csv
import io
import math
from typing import NamedTuple

from seedstep.solver import Law, fixed, program, stage, stationary, threshold

from .common import RESULTS, atomic
from .designs import variance_design
from .theory import branches, evaluate
from .worlds import games, live_keys, live_population, zoo_cell


class Empirical(NamedTuple):
    mass: tuple
    conditional: tuple

    def reflected(self):
        return Empirical(self.mass, tuple(q[::-1] for q in self.conditional))


def joint(rows, smooth):
    m = [[smooth] * 3 for _ in range(3)]
    for x, y, *_ in rows:
        m[x][y] += 1

    def normalize(a):
        if sum(a) == 0:
            return (1 / 3,) * 3  # weight zero, no contribution
        return tuple(k / sum(a) for k in a)

    cls = Law if smooth else Empirical
    # Separate Dirichlet priors on screen probabilities and conditional rows.
    return cls(normalize([sum(row) - 2 * smooth for row in m]), tuple(map(normalize, m)))


def train(rows):
    law = joint(rows, 0.5)
    target = 0.65 if abs(law.mean - 0.5) >= 0.15 - 1e-12 else 0.35
    flip = (law.mean < 0.5) if target == 0.65 else (law.mean > 0.5)
    return (law.reflected() if flip else law), target, flip


def measured(empirical, target, plan, c, d):
    gain = cost = 0.0
    for q, f, buy in branches(empirical, target, plan):
        gain += q * math.log(f)
        cost += q * (c + d * buy)
    return gain / cost


def assessment(fit, held):
    law, t, flip = train(fit)
    base = stage(law, t, 0.0)
    c, d = 1, 7
    b = 2 * c + d
    v, policy = program(law, t, c, d, b)
    stat = stationary(law, t, c, d)
    variance = fixed(law, t, variance_design(law, c, d))
    # Freeze all alternative price designs before touching the test rows.
    sweep = {extra: stationary(law, t, c, extra) for extra in (1, 3, 7, 15)}
    horizon = (c + d) * 64
    fitted, finite = program(law, t, c, d, horizon)
    test = joint(held, 0)
    if flip:
        test = test.reflected()
    realized = evaluate(test, t, policy, c, d)
    full = evaluate(test, t, [base] * (b + 1), c, d)
    realised_full_horizon = evaluate(test, t, [base] * (horizon + 1), c, d)
    realized_finite = evaluate(test, t, finite, c, d)
    after_pilot = horizon - len(fit) * (c + d)
    charged = evaluate(test, t, finite[: after_pilot + 1], c, d)
    thresholds = [threshold(r, base.stake, t) for r in law.conditional]
    row = {
        "n_fit": len(fit),
        "n_test": len(held),
        "reflected": int(flip),
        "target": t,
        "fit_oriented_m": law.mean,
        "held_oriented_m": sum(w * (r[1] / 2 + r[2]) for w, r in zip(test.mass, test.conditional)),
        "price": base.growth,
        "min_threshold": min(thresholds),
        "predict_mix": int(min(thresholds) < base.growth - 1e-10),
        "predicted": v[b] - base.growth,
        "observed": realized - full,
        "predicted_long": fitted[-1] - 64 * base.growth,
        "observed_long": realized_finite - realised_full_horizon,
        "long_full": realised_full_horizon,
        "long_finite": realized_finite,
        "long_stationary": evaluate(test, t, [stat] * (horizon + 1), c, d),
        "long_variance": evaluate(test, t, [variance] * (horizon + 1), c, d),
        "with_calibration": charged - realised_full_horizon,
        "test_full_rate": measured(test, t, base, c, d),
        "test_variance_rate": measured(test, t, variance, c, d),
    }
    for x in range(3):
        row[f"p{x}"] = policy[b].probability[x]
        row[f"cut{x}"] = thresholds[x]
    for extra, p in sweep.items():
        row[f"pred_rate_{extra}"] = p.rate(law, c, extra) - base.growth / (c + extra)
        row[f"test_rate_{extra}"] = measured(test, t, p, c, extra) - measured(
            test, t, base, c, extra
        )
    return row


def transfer():
    for game in games():
        for i in range(2):
            train_rows = [zoo_cell(game, i, a, b) for a in (1, 2) for b in (1, 2)]
            held = [zoo_cell(game, i, a, b) for a in (3, 4, 5) for b in (3, 4, 5)]
            yield {"suite": "zoo", "task": game, "arm": i, **assessment(train_rows, held)}
    for _, name, _ in live_keys():
        rows = live_population(name)
        yield {"suite": "live", "task": name, "arm": 0, **assessment(rows[:32], rows[32:])}


if __name__ == "__main__":
    out = io.StringIO()
    for i, row in enumerate(transfer()):
        if i == 0:
            w = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        if (i + 1) % 10 == 0:
            print(i + 1, flush=True)
    atomic(RESULTS / "transfer.csv", out.getvalue().encode())
