"""Verify the fixed and group critical values using integers throughout."""

from fractions import Fraction as F
from functools import cache
from itertools import pairwise
from math import comb

from .common import RESULTS, SPEC, atomic
from .controller import looks
from .deadline import boundaries
from .gates import fixed_cut
from .score import csv_bytes
from .tune import lineup


@cache
def binomial(draws, success, base):
    return tuple(
        comb(draws, j) * success**j * (base - success) ** (draws - j) for j in range(draws + 1)
    )


def exact_coefficients(n, t, s):
    """Power numerator of P(S>=s), given k draws from the maximum-tie vertex."""
    d = t.denominator
    a = t.numerator
    # At the maximum-tie endpoint, the doubled outcome is either Bernoulli
    # or one plus a Bernoulli, with a common denominator d in both cases.
    offset = int(2 * a > d)
    b = 2 * a - offset * d
    weights = []
    for k in range(n + 1):
        probs = binomial(k, b, d)
        suffix = [0] * (k + 2)
        for j in reversed(range(k + 1)):
            suffix[j] = suffix[j + 1] + probs[j]
        weights.append(
            sum(
                mass * suffix[max(0, min(k + 1, s - 2 * w - offset * k))]
                for w, mass in enumerate(binomial(n - k, a, d))
            )
        )
    return weights, d**n


def size_bound(weights, den, level, depth=5):
    value = F(max(weights), den)
    if value <= level or not depth:
        return value
    left, right = [], []
    n = len(weights) - 1
    for i in range(n + 1):
        left.append(weights[0] << (n - i))
        right.append(weights[-1] << (n - i))
        weights = [a + b for a, b in pairwise(weights)]
    return max(size_bound(branch, den << n, level, depth - 1) for branch in [left, right[::-1]])


def verify(n, t, eta):
    s = fixed_cut(n, float(t), float(eta))
    weights, den = exact_coefficients(n, t, s)
    bound = size_bound(weights, den, eta)
    if bound > eta:
        raise ArithmeticError("fixed threshold exceeds allowance")
    return {
        "n": n,
        "t": str(t),
        "tail_allowance": str(eta),
        "cutoff": s,
        "upper": float(bound),
        "exact_upper": str(bound),
    }


def main():
    rows = []
    for method in lineup():
        if method.kind not in ("fixed", "group"):
            continue
        for k in (1, 2):
            grid = looks(method, SPEC["full_pairs_per_comparison"], k, 0)
            if any(looks(method, 64, k, i) != grid for i in range(k)):
                raise ValueError("heterogeneous grid needs a separate certificate")
            eta = F(1, 40 * k * len(grid))
            for n in grid:
                for t in (F(7, 20), F(13, 20)):
                    rows.append({"method": method.name, "comparisons": k, **verify(n, t, eta)})
    for b in boundaries():
        rows.append({"method": "sum_sensitivity", "comparisons": 1, **verify(b.n, b.t, b.eta)})
    atomic(RESULTS / "critical-values.csv", csv_bytes(rows))
    print("Certified", len(rows), "registered directional cutoffs with integer arithmetic")


if __name__ == "__main__":
    main()
