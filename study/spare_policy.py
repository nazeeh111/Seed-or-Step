"""No trainer or evaluation traces are available to this policy."""

from fractions import Fraction as F

from .deadline import GRID, states


def decide(b, policy, purchase, uniform):
    """One observation at a time. Each uniform draw is an integer in [0, stop).

    A direct purchase costs two units and discloses only the endpoint.
    A screen costs one and may be followed by exactly one extension.
    """
    n = b.n

    def hit(y, index):
        return y == 2 or (y == 1 and uniform("tie", index, 2) == 1)

    if policy["rule"] == "complete":
        # Pre-randomize how many misses are tolerated, so futility is symmetric.
        p = b.r * b.t / n
        tolerance = int(uniform("tolerance", 0, p.denominator) < p.numerator)
        hits = 0
        for j in range(n):
            hits += hit(purchase("direct"), j)
            if hits >= n - tolerance:
                return True
            if j + 1 - hits > tolerance:
                return False
        raise AssertionError("decision missing")

    if policy["rule"] == "ternary":
        u = uniform("raw", 0, GRID)
        counts = dict(zip(states(n), policy["tickets"], strict=True))
        ties = wins = 0
        for j in range(n + 1):
            if u < counts[ties, wins]:
                return True
            if u >= counts[ties, wins + n - j]:
                return False
            end = purchase("direct")
            ties += end == 1
            wins += end == 2
        raise AssertionError("decision missing")

    if policy["rule"] != "screen":
        raise ValueError("unsupported policy")
    for j in range(n - 1):
        if not hit(purchase("direct"), j):
            return False
    if purchase("screen") not in policy["bins"]:
        r = F(b.r)
        if uniform("discard", n - 1, r.denominator) < r.numerator:
            return hit(purchase("direct"), n)
    return hit(purchase("extend"), n - 1)
