"""Full-run controls with a two-sided familywise confidence contract."""

from functools import lru_cache
from math import exp, log, log1p

import numpy as np


@lru_cache(maxsize=1024)
def fixed_cut(n, t, error):
    """Smallest loss/tie/win total (0/1/2 per seed) whose tail is certified.

    Under the boundary mean, write the law as a mixture of a no-tie law A
    and a maximum-tie law B. Conditional on k draws using B, the distribution
    is a convolution of two binomials. The unconditional tail is a Bernstein
    polynomial. Its largest coefficient bounds the worst tail for all mixing
    weights. De Casteljau subdivision tightens the bound without a grid gap.
    """
    if n < 1 or not 0 < t < 1 or not 0 < error < 1:
        raise ValueError("bad fixed look")
    # Distributions are indexed by twice the payoff.
    first = np.array([1 - t, 0.0, t])
    second = np.array([max(0.0, 1 - 2 * t), 2 * min(t, 1 - t), max(0.0, 2 * t - 1)])
    a = [np.ones(1)]
    b = [np.ones(1)]
    for _ in range(n):
        a.append(np.convolve(a[-1], first))
        b.append(np.convolve(b[-1], second))
    coefficient = np.array([np.convolve(a[n - k], b[k]) for k in range(n + 1)])
    tails = np.cumsum(coefficient[:, ::-1], axis=1)[:, ::-1]
    # Only refine the first cutoff potentially admissible by the endpoint laws.
    for s in range(2 * n + 1):
        if max(tails[0, s], tails[-1, s]) > error:
            continue
        if _certify(tails[:, s], error - 1e-11, 5):
            return s
    return 2 * n + 1


def _certify(row, limit, depth):
    if row.max() <= limit:
        return True
    if depth == 0 or max(row[0], row[-1]) > limit:
        return False
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = (row[:-1] + row[1:]) / 2
        left.append(row[0])
        right.append(row[-1])
    return _certify(np.array(left), limit, depth - 1) and _certify(
        np.array(right[::-1]), limit, depth - 1
    )


def fixed_interval(n, total, error):
    """Binary-search the same family of fixed-look tests, rounding outward."""

    def lower(s):
        left, right = 0.0, 1.0
        for _ in range(30):
            mid = (left + right) / 2
            if s >= fixed_cut(n, mid, error):
                left = mid
            else:
                right = mid
        return left

    return lower(total), 1 - lower(2 * n - total)


def fixed_miss(n, s, true, error):
    def miss(total, m):
        if m == 1:
            return False
        if m == 0:
            return total > 0
        return total >= fixed_cut(n, m, error)

    return miss(s, true) or miss(2 * n - s, 1 - true)


def fixed_hits(n, total, error, low):
    return [s >= fixed_cut(n, t, error) for s in (total, 2 * n - total) for t in (low, 1 - low)]


FRACTIONS = (0.1, 0.2, 0.35, 0.55, 0.75, 0.9, 0.99)


def mixture(counts, t):
    """Mixture over constant fractions of the largest safe upward bet."""
    if t <= 0:
        return float("inf") if counts[1] + counts[2] > 0 else 0.0
    scores = [
        counts[0] * log1p(-f)
        + counts[1] * log1p(f * (0.5 / t - 1))
        + counts[2] * log1p(f * (1 / t - 1))
        for f in FRACTIONS
    ]
    top = max(scores)
    return top + log(sum(exp(s - top) for s in scores) / len(scores))


def mixture_peak(history, u):
    counts = [0] * 3
    ans = 0.0
    for y in history:
        counts[y] += 1
        ans = max(ans, mixture(counts, u))
    return ans


def declaration(hits):
    # Directional crossings ordered as up at low, up at high, down at low, down at high.
    u, v, r, s = hits
    if (v and r) or (s and u):
        return "conflict"
    if v:
        return "superior"
    if s:
        return "inferior"
    if u and r:
        return "equivalent"
    return "unresolved"
