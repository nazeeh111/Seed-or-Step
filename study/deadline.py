"""Directional decisions with one spare screen. Only the pilot enters planning."""

import json
import math
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import product

from .common import ROOT

SPEC = json.loads((ROOT / "study/spare.json").read_text())
GRID = 2**32


@dataclass(frozen=True)
class Boundary:
    t: F
    n: int
    r: F

    @property
    def eta(self):
        return self.t**self.n * (1 + self.r * (1 - self.t))


def boundaries():
    for row in SPEC["budget_grid"]:
        t, n, level = F(row["t"]), row["n"], row["eta"]
        r = F(1) if level == "max_split" else (F(level) / t**n - 1) / (1 - t)
        if not 0 < r <= 1:
            raise ValueError("outside the one-screen band")
        yield Boundary(t, n, r)


def law(counts):
    total = sum(map(sum, counts))
    if total <= 0 or any(c < 0 for row in counts for c in row):
        raise ValueError("invalid frequencies")
    return tuple(tuple(F(int(c), int(total)) for c in row) for row in counts)


def marginal(joint):
    return tuple(map(sum, zip(*joint)))


def mean(joint):
    _, ties, wins = marginal(joint)
    return wins + ties / 2


def contributions(joint):
    q = mean(joint)
    return tuple(win + tie / 2 - (loss + tie + win) * q for loss, tie, win in joint)


def forecast(joint, b, bins):
    """Sign of the power difference against the optimal complete binary test."""
    c = contributions(joint)
    return sum(c[i] for i in bins) - b.t * (1 - mean(joint))


def complete_power(joint, b):
    q = mean(joint)
    return q ** (b.n - 1) * (q + b.r * b.t * (1 - q))


def screen_power(joint, b, bins):
    q = mean(joint)
    c = contributions(joint)
    return q ** (b.n - 1) * (q + b.r * sum(c[i] for i in bins))


def cap_bound(joint, t, n, eta):
    """Upper bound over all tests at budget nC, including adaptive purchases."""
    q = mean(joint)
    if q <= t:
        return eta
    positive = 1 - marginal(joint)[0]
    return min(F(1), eta * (q / t) ** n, eta * (q / t) ** (n - 1) + (1 - t / q) * positive**n)


@cache
def states(n):
    # Each state is (number of ties, number of wins).
    return tuple((i, j) for j in range(n + 1) for i in range(n - j + 1))


def multinomial(probs, n):
    a, b, c = probs
    return tuple(
        math.comb(n, i) * math.comb(n - i, j) * a ** (n - i - j) * b**i * c**j for i, j in states(n)
    )


def _coefficient(n, k, a, b):
    """Count distribution with n-k draws at vertex a and k at vertex b."""
    v = {(0, 0): F(1)}
    for row in (a,) * (n - k) + (b,) * k:
        d = {}
        for ((i, j), p), (di, dj) in product(v.items(), [(0, 0), (1, 0), (0, 1)]):
            new = (i + di, j + dj)
            d[new] = d.get(new, F(0)) + p * row[di + 2 * dj]
        v = d
    return tuple(v[s] for s in states(n))


@cache
def certificate(t, n, cells=8):
    """Bernstein control points for every subinterval of the ternary null edge.

    At the boundary, ties range from zero to 2 min(t,1-t). Within each
    subinterval, a sample is a mixture of its endpoints. Conditioning on
    the number of draws from the right endpoint gives a convex hull bound.
    """

    def point(k):
        half = min(t, 1 - t) * F(k, cells)
        return (1 - t - half, 2 * half, t - half)

    vectors = []
    for j in range(cells):
        a, b = point(j), point(j + 1)
        for k in range(n + 1):
            vectors.append(_coefficient(n, k, a, b))
    return tuple(vectors)


@cache
def upgrades(n):
    index = {s: k for k, s in enumerate(states(n))}
    pairs = []
    for (i, j), a in index.items():
        if i + j < n:
            pairs.append((a, index[i + 1, j]))
        if i:
            pairs.append((a, index[i - 1, j + 1]))
    return tuple(pairs)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def certify(b, tickets):
    if len(tickets) != len(states(b.n)) or any(
        type(z) is not int or not 0 <= z <= GRID for z in tickets
    ):
        raise ValueError("invalid randomization")
    if any(tickets[i] > tickets[j] for i, j in upgrades(b.n)):
        raise ValueError("nonmonotone test")
    bound = max(dot(row, tickets) for row in certificate(b.t, b.n)) / GRID
    if bound > b.eta:
        raise ValueError("level violation")
    return bound


def raw_rule(counts, b):
    """Optimize once per pilot, then check monotonicity and size in exact arithmetic."""
    import numpy as np
    from scipy.optimize import linprog

    pilot = marginal(counts)
    smoothed = tuple(F(int(2 * z + 1), int(2 * sum(pilot) + 3)) for z in pilot)
    w = multinomial(smoothed, b.n)
    hull = np.asarray(certificate(b.t, b.n), dtype=float)
    monotone = np.zeros((len(upgrades(b.n)), len(w)))
    for k, (i, j) in enumerate(upgrades(b.n)):
        monotone[k, i] = 1
        monotone[k, j] = -1
    result = linprog(
        -np.asarray(w, dtype=float),
        np.vstack([hull, monotone]),
        np.r_[np.full(len(hull), float(b.eta)), np.zeros(len(monotone))],
        bounds=(0, 1),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    tickets = [max(0, min(GRID, math.floor(float(x) * GRID))) for x in result.x]
    # Propagate down from better to worse outcomes to correct any LP residual.
    for i, j in reversed(upgrades(b.n)):
        tickets[i] = min(tickets[i], tickets[j])
    bound = max(dot(row, tickets) for row in certificate(b.t, b.n)) / GRID
    if bound > b.eta:
        tickets = [int(z * b.eta / bound) for z in tickets]
    certify(b, tickets)
    return tickets


def plan(counts, b, method):
    if method == "complete":
        return {"rule": method}
    if method == "screen":
        return {"rule": method, "bins": [2]}
    if method == "calibrated":
        joint = law(counts)
        bins = [i for i, z in enumerate(contributions(joint)) if z > 0]
        if mean(joint) > b.t and forecast(joint, b, bins) > 0:
            return {"rule": "screen", "bins": bins}
        return {"rule": "complete"}
    if method == "ternary":
        tickets = raw_rule(counts, b)
        return {"rule": method, "tickets": tickets, "upper": str(certify(b, tickets))}
    raise ValueError(method)


def power(joint, b, policy):
    if policy["rule"] == "screen":
        return screen_power(joint, b, policy["bins"])
    if policy["rule"] == "complete":
        return complete_power(joint, b)
    if policy["rule"] != "ternary":
        raise ValueError("bad policy")
    return dot(multinomial(marginal(joint), b.n), policy["tickets"]) / GRID
