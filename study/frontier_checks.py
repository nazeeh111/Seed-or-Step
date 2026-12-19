"""Rational checks of the level classification, sharp examples and scope limits."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb

from .check_limits import earlier_check
from .common import RESULTS, atomic
from .history_analysis import perfect


def pmf(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def tails(n, p):
    return [sum((pmf(n, j, p) for j in range(k, n + 1)), F(0)) for k in range(n + 2)]


def classification():
    tests = 0
    for n, t in product((2, 3, 5, 9), (F(1, 5), F(7, 20), F(13, 20))):
        null = tails(n, t)
        plus = tails(n + 1, t)
        for k in range(1, n + 1):
            # Ignoring one of n+1 labels implements the randomized
            # n+1-label optimum at every n-label tail knot.
            for p in (t, (t + 1) / 2):
                expected = tails(n + 1, p)[k + 1] + pmf(n + 1, k, p) * (
                    null[k] - plus[k + 1]
                ) / pmf(n + 1, k, t)
                if expected != tails(n, p)[k]:
                    raise ArithmeticError("binomial knot")
                tests += 1
        for k, a in product(range(1, n), (F(1, 10), F(1, 2), F(3, 4))):
            eps = min(a, 1 - a)
            eta = null[k + 1] + a * pmf(n, k, t)
            for j in range(9):
                m = t * F(j, 8)
                worst = tails(n, m)[k + 1] + (a + eps * (t - m)) * pmf(n, k, m)
                if worst > eta:
                    raise ArithmeticError("interior null")
                tests += 1
            q = (1 + t) / 2
            # Integrate the actual three indicators conditional on k.
            for v, z in ((F(4, 5), F(1, 5)), (F(3, 4), F(3, 4))):
                chance = q * z + (1 - q) * v
                value = F(0)
                for hit, miss, spare in product(range(2), repeat=3):
                    prob = (
                        (z if hit else 1 - z)
                        * (v if miss else 1 - v)
                        * (chance if spare else 1 - chance)
                    )
                    value += prob * (a + eps * (t * hit + (1 - t) * miss - spare))
                if value - a != eps * (q - t) * (v - z):
                    raise ArithmeticError("wrong conditional power")
                tests += 1
    return tests


def knot_example():
    # Four starts are possible, compared with the three-start theorem.
    def reject(x, b, e):
        y = x * (1 - x)
        return b * (1 + y) + e * (1 - x) ** 2 + 2 * y * y

    q = F(9, 10)
    top = F(0)
    for i, j, k in product(range(11), repeat=3):
        b, e, x = F(i, 10), F(j, 10), F(k, 10)
        if b + e <= F(1, 2) and b <= x and e <= 1 - x:
            top = max(top, reject(x, b, e))
    if top != F(3, 4):
        raise ArithmeticError("bad knot null bound")
    return {"three_starts": 1 - (1 - q) ** 2, "four_starts": reject(q, q, F(0)), "grid_size": top}


def memory_example():
    t = r = delta = F(1, 2)

    def paths(m, z, v):
        # Return original and modified probabilities by ordered path.
        ans = [F(0), F(0)]
        pop = [(1 - m) * v, m * z, (1 - m) * (1 - v), m * (1 - z)]
        for i, j in product(range(4), repeat=2):
            w = pop[i] * pop[j]
            for k in range(2):
                if i % 2:
                    if j < 2:
                        discard = r + k * delta * int(i < 2)
                        prob = (1 - discard) * (j % 2) + discard * m
                    else:
                        prob = r * t + (1 - r * t) * (j % 2)
                else:
                    prob = (r - k * delta * int(i < 2)) * t * int(j == 1)
                ans[k] += w * prob
        return ans

    for a, b, c in product(range(6), repeat=3):
        m, z, v = F(a, 10), F(b, 5), F(c, 5)
        x, y = paths(m, z, v)
        if y > x or x > F(5, 16) or y - x != delta * m * (1 - m) * z * ((m - t) * v - m * z):
            raise ArithmeticError("memory counterexample")
    x, y = paths(F(3, 4), F(1, 10), F(1))
    return {"fixed": x, "uses_prior": y, "improvement": y - x}


def perfect_checks():
    q, t, n, r = F(11, 20), F(7, 20), 4, F(1)
    a = perfect(q, t, n, r, 8)
    b = perfect(q, t, n, r, 9)
    if b[0] <= a[1]:
        raise ArithmeticError("no gain")
    return {
        "even": a[0],
        "odd_low": b[0],
        "odd_high": b[1],
        "gain_low": b[0] - a[1],
        "gain_high": b[1] - a[0],
    }


def main():
    from seedstep.terminal.fallback import Fallback

    test = Fallback(4, F(7, 20), F(1), frozenset({0}))
    p, cost = test.expectation([[55, 0, 5], [5, 0, 35]])
    cases = {
        "start_limit": knot_example(),
        "prior_screen": memory_example(),
        "analytic": perfect_checks(),
        "earlier": {**earlier_check(), "fallback": p, "fallback_work": cost},
    }
    outputs = {
        k: {n: {"exact": str(d), "approx": float(d)} for n, d in table.items()}
        for k, table in cases.items()
    }
    result = {"checks": classification(), "examples": outputs}
    atomic(RESULTS / "frontier.json", (json.dumps(result, indent=2) + "\n").encode())
    print(result["checks"], "level checks", p, cost)


if __name__ == "__main__":
    main()
