"""Exact paired bootstrap diagnostics for the two small empirical test rosters.

Count ordered resamples by splitting the tasks into two groups. Half-sample
count vectors are sufficient, so the full set of n**n bootstrap draws is never
materialized. No random seeds or numerical quadrature enter these diagnostics.
"""

import csv
import json
from bisect import bisect_right
from fractions import Fraction as F
from math import comb, lcm

from verify_channel import BANDS, GRID, RESULTS, check, power, sources


def atom_sums(values, count):
    if len(values) == 1:
        yield values[0] * count, 1
        return
    first, *rest = values
    for n in range(count + 1):
        ways = comb(count, n)
        for subtotal, mult in atom_sums(rest, count - n):
            yield first * n + subtotal, ways * mult


def diagnostics(values):
    n = len(values)
    den = lcm(*(v.denominator for v in values))
    ints = [v.numerator * (den // v.denominator) for v in values]
    table = []
    for k in range(n + 1):
        a = list(atom_sums(ints[: n // 2], k))
        b = sorted(atom_sums(ints[n // 2 :], n - k))
        support, partial = [], [0]
        for v, j in b:
            support.append(v)
            partial.append(partial[-1] + j)
        table.append((comb(n, k), a, support, partial))

    def cdf(limit):
        return sum(
            ways * sum(cnt * partial[bisect_right(support, limit - x)] for x, cnt in a)
            for ways, a, support, partial in table
        )

    check(cdf(n * max(ints)) == n**n and cdf(n * min(ints) - 1) == 0, "bad mass")
    pos = sum(x > 0 for x in ints)
    nz = sum(x != 0 for x in ints)
    sign = F(sum(comb(nz, j) for j in range(pos, nz + 1)), 2**nz)
    tail = F(cdf(0), n**n)
    return {
        "tasks": n,
        "positive": pos,
        "negative": nz - pos,
        "unchanged": n - nz,
        "mean": float(sum(values) / n),
        "positive_sign_tail": float(sign),
        "bootstrap_nonpositive": float(tail),
        "exact_bootstrap_tail": str(tail),
        "without_two_largest": float(sum(sorted(values)[:-2]) / (n - 2)),
    }


def main():
    data = {}
    with (RESULTS / "channel.csv").open() as stream:
        for z in csv.DictReader(stream):
            if z["suite"] in ("final", "fresh") and int(z["alternative"]):
                data[z["suite"], z["task"], int(z["n"])] = F(z["many_upper_rational"])
    diff = {}
    for key, roster, controls in sources():
        if key[0] not in ("final", "fresh"):
            continue
        for (n, t, _), p in zip(BANDS, controls, strict=True):
            if F(2 * roster[2] + roster[1], 2 * sum(roster.values())) <= t:
                continue
            tickets = p["tickets"]
            raw = power(roster, n, tickets, GRID) - F(tickets[0], GRID)
            delta = raw - data.pop((key[0], key[1], n))
            diff.setdefault(f"{key[0]}-{n}", []).append(delta)
    check(not data and len(diff) == 4, "missing rows")
    out = {k: diagnostics(v) for k, v in diff.items()}
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
