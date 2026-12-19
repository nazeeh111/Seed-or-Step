"""Falsification examples and independent numerical certificates for the log theorem."""

from __future__ import annotations

import json
import math
import random

from seedstep.evidence import Bet
from seedstep.solver import YS, Law, Plan, fixed, program, stage, stationary, threshold

from .common import RESULTS, atomic


def branches(law, t, policy):
    """All possible next observations with probability, factor and purchase flag."""
    for w, row, p, z in zip(law.mass, law.conditional, policy.probability, policy.reserve):
        if p < 1:
            yield w * (1 - p), z / (1 - p), False
        if p > 0:
            for y, q in zip(YS, row):
                yield w * p * q, (1 + policy.stake * (y - t) - z) / p, True


def evaluate(law, t, policies, c, d):
    """Expected wealth on the log scale, possibly under a different true law."""
    vals = [0.0] * len(policies)
    for b in range(c + d, len(vals)):
        vals[b] = sum(
            q * (math.log(f) + vals[b - c - d * buy]) for q, f, buy in branches(law, t, policies[b])
        )
    return vals[-1]


def crossing(law, t, policies, c, d, level):
    """Enumerate exact path probabilities, pruning only provably unreachable nodes."""
    top = [1.0] * len(policies)
    choices = [()] * (c + d)
    for b in range(c + d, len(policies)):
        choices.append(tuple(branches(law, t, policies[b])))
        top[b] = max(1.0, max(f * top[b - c - d * pay] for _, f, pay in choices[b]))

    def visit(b, wealth):
        if wealth >= level:
            return 1.0
        if b < c + d or wealth * top[b] < level * (1 - 1e-12):
            return 0.0
        return sum(q * visit(b - c - d * pay, wealth * f) for q, f, pay in choices[b])

    return visit(len(policies) - 1, 1.0)


def power_ceiling(value, error):
    """From betting a fraction on the stopped process, kl(P(hit), error) <= V."""
    if value >= math.log(1 / error):
        return 1.0
    lo, hi = error, 1.0
    for _ in range(45):
        p = (lo + hi) / 2
        kl = p * math.log(p / error) + (1 - p) * math.log((1 - p) / (1 - error))
        if kl > value:
            hi = p
        else:
            lo = p
    return hi


def check_dual(law, t, h):
    """Derive an upper bound by building a least favorable null from the full branch.

    Unlike the root equations, this checks the joint law sums to 1, hits the
    null boundary, and bounds every possible propensity vector by KL.
    """
    s = stage(law, t, h)
    if not s.stake or min(s.probability) < 1e-7:
        return None
    mass = mean = upper = 0.0
    for w, row, p, z in zip(law.mass, law.conditional, s.probability, s.reserve):
        joint = [w * q * p / (1 + s.stake * (y - t) - z) for q, y in zip(row, YS)]
        m = sum(joint)
        mass += m
        mean += sum(a * y for a, y in zip(joint, YS))
        divergence = sum(q * math.log(q * m / a) for q, a in zip(row, joint))
        upper += w * (math.log(w / m) + max(0.0, divergence - h))
    value = sum(q * (math.log(f) - h * pay) for q, f, pay in branches(law, t, s))
    return max(abs(mass - 1), abs(mean - t), abs(value - upper))


def independent(law, t, h):
    """Direct constrained optimization in probability/reserve coordinates.

    This method never calls the analytic price or stake optimizer.
    """
    import numpy as np
    from scipy.optimize import minimize

    k = len(law.mass)

    def neg(v):
        bet = v[0]
        total = 0.0
        for w, row, p, z in zip(law.mass, law.conditional, v[1 : 1 + k], v[1 + k :]):
            total += w * ((1 - p) * math.log(z / (1 - p)) - p * h)
            total += (
                w
                * p
                * sum(
                    q * math.log(max(1e-30, (1 + bet * (y - t) - z) / p)) for y, q in zip(YS, row)
                )
            )
        return -total

    fit = minimize(
        neg,
        [0.25] + [0.7] * k + [0.2] * k,
        method="SLSQP",
        bounds=[(0.0, 0.999999 / t)] + [(1e-8, 1 - 1e-8)] * k + [(1e-9, 1 - 1e-9)] * k,
        constraints=[
            {"type": "ineq", "fun": lambda v: 1 - t * v[0] - np.array(v[k + 1 :]) - 1e-10}
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return {"value": float(-fit.fun), "converged": bool(fit.success), "solution": fit.x.tolist()}


def examples():
    from scipy.optimize import minimize_scalar

    t = 0.65
    q = Law((0.5, 0.5), ((0.01, 0.01, 0.98), (0.40, 0.01, 0.59)))
    values, ps = program(q, t, 1, 1, 3)
    swapped = Law(q.mass, q.conditional[::-1])
    shuffled = Law(q.mass, ((0.205, 0.01, 0.785),) * 2)
    primal = independent(q, t, values[2])
    if not primal["converged"] or abs(primal["value"] + values[2] - values[3]) > 1e-6:
        raise ValueError("independent primal failed")
    out = {
        "shift": {
            "mean": q.mean,
            "full": values[2],
            "mixed": values[3],
            "swap": evaluate(swapped, t, ps, 1, 1),
            "shuffle": evaluate(shuffled, t, ps, 1, 1),
            "first": ps[3]._asdict(),
            "direct_increment": primal,
        }
    }
    # Conditional variances agree exactly. A variance-proportional plan must pool.
    law = Law((0.9, 0.1), ((0.01, 0.19, 0.8), (0.8, 0.19, 0.01)))
    v, p = program(law, t, 1, 1, 3)

    def common(prob):
        return fixed(law, t, (prob, prob)).growth + (1 - prob) * v[2]

    alt = minimize_scalar(lambda x: -common(x), bounds=(1e-4, 1.0), method="bounded")
    out["shape"] = {
        "optimal": v[-1],
        "full": v[2],
        "common": -alt.fun,
        "p_common": alt.x,
        "probabilities": p[-1].probability,
    }
    for name, row0, row1 in (
        ("slack", (0.04, 0.02, 0.94), (0.14, 0.02, 0.84)),
        ("weaker_signal", (0.085, 0.02, 0.895), (0.095, 0.02, 0.885)),
    ):
        weak = Law((0.5, 0.5), (row0, row1))
        base = stage(weak, t, 0.0)
        vals, _ = program(weak, t, 1, 1, 18)
        out[name] = {
            "rows": weak.conditional,
            "full_growth": base.growth,
            "values": vals,
            "thresholds": [threshold(row, base.stake, t) for row in weak.conditional],
        }
    # Two deadline counterexamples supplied in the independent design review.
    law = Law((0.5, 0.5), ((0.05, 0.005, 0.945), (0.068, 0.005, 0.927)))
    vals, policies = program(law, t, 1, 1, 21)
    full = [stage(law, t, 0.0)] * 22
    out["crossing"] = {
        "finite": vals[-1],
        "full": evaluate(law, t, full, 1, 1),
        "finite_power": crossing(law, t, policies, 1, 1, 40.0),
        "full_power": crossing(law, t, full, 1, 1, 40.0),
        "power_ceiling": power_ceiling(vals[-1], 0.025),
        "plan": policies[-1]._asdict(),
    }
    base = Law((1.0,), ((0.09, 0.02, 0.89),))
    _, ps = program(base, t, 1, 1, 20)
    aggressive = [Plan(1.4, (1.0,), (0.0,), 0.0, 0.0)] * 21
    out["stake"] = {
        "optimal": evaluate(base, t, ps, 1, 1),
        "aggressive": evaluate(base, t, aggressive, 1, 1),
        "optimal_power": crossing(base, t, ps, 1, 1, 40.0),
        "aggressive_power": crossing(base, t, aggressive, 1, 1, 40.0),
    }
    return out


def verify():
    result = examples()
    rng = random.Random(20261219)
    residuals = []
    checks = 0
    largest = 0.0
    max_error = 0.0
    for _ in range(250):

        def vector():
            p = [rng.uniform(0.01, 1.0) ** 2 for _ in range(3)]
            return tuple(x / sum(p) for x in p)

        law = Law(vector(), tuple(vector() for _ in range(3)))
        target = 0.35 if law.mean < 0.65 else 0.65
        if law.mean <= target:
            law = law.reflected()
        full = stage(law, target, 0.0)
        for proportion in (0.1, 0.5, 0.95, 1.0):
            gap = check_dual(law, target, full.growth * proportion)
            if gap is not None:
                residuals.append(gap)
        c, d = rng.randint(1, 4), rng.randint(1, 10)
        v, ps = program(law, target, c, d, 48)
        optimal = stationary(law, target, c, d)
        rho = optimal.rate(law, c, d)
        estimate = evaluate(law, target, [optimal] * 49, c, d)
        if estimate - v[-1] > 1e-7 or v[-1] - estimate >= rho * (c + d) + 1e-7:
            raise ArithmeticError("one-pair ceiling failed")
        largest = max(largest, (v[-1] - estimate) / (rho * (c + d)))
        for b in range(c + d, len(v)):
            plan = ps[b]
            Bet(target, plan.stake, plan.reserve).validate(plan.probability)
            realized = sum(
                q * (math.log(f) + v[b - c - d * paid])
                for q, f, paid in branches(law, target, plan)
            )
            max_error = max(max_error, abs(realized - v[b]))
            status = min(threshold(row, full.stake, target) for row in law.conditional)
            h = v[b - c] - v[b - c - d]
            if abs(h - status) > 1e-8 and ((h > status) != (min(ps[b].probability) < 1)):
                raise ArithmeticError("incorrect full-continuation threshold")
            checks += 1
    result["checks"] = {
        "max_dual_error": max(residuals),
        "max_value_error": max_error,
        "null_reconstructions": len(residuals),
        "threshold_checks": checks,
        "largest_fraction_of_ceiling": largest,
    }
    if max(residuals) > 1e-6 or max_error > 1e-10:
        raise ArithmeticError(result["checks"])
    return result


if __name__ == "__main__":
    report = verify()
    raw = json.dumps(report, sort_keys=True, indent=2) + "\n"
    atomic(RESULTS / "theory.json", raw.encode())
    print(raw)
