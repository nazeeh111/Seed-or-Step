"""Independent standard-library check of a small-budget decision certificate.

Integrate over *latent* cell counts, including every discarded and padded label.
The optimizer works with observed counts and convolves multi-affine factors.
No training traces, statistics package or LP solver are used here.
"""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import pairwise
from math import comb, lcm, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCALE = 2**28
CASES = {
    "perfect": "45_0_0_55",
    "earlier": "55_5_5_35",
    "independent": "45_55_45_55",
    "reversed": "0_55_45_0",
}
ORIGIN = (0,) * 6


def check(ok, what):
    if not ok:
        raise ValueError(what)


def fingerprint(obj):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((text + "\n").encode()).hexdigest()


def load(path):
    outer = json.loads(gzip.decompress(path.read_bytes()))
    check(fingerprint(outer["record"]) == outer["sha256"], "changed envelope")
    return outer["record"]


def step(v, j):
    return v[:j] + (v[j] + 1,) + v[j + 1 :]


def remaining(v, cap):
    return cap - sum(v) - sum(v[:4])


@cache
def number(cap, reserve):
    """Canonical serialized order, by layer, then first path to a count state."""
    ids = {ORIGIN: 0}
    layer = [ORIGIN]
    while layer:
        nxt = []
        for v in layer:
            b = remaining(v, cap)
            order = (4, 0, 1, 5, 2, 3) if b >= 2 else (4, 5) if b and not reserve else ()
            for j in order:
                dest = step(v, j)
                if dest not in ids:
                    ids[dest] = len(ids)
                    nxt.append(dest)
        layer = nxt
    return ids


def latent(cap, reserve, n, table):
    """For each length-n multiset return total acceptance weight over its orderings."""
    pending = {(ORIGIN, (0,) * 4): 1}
    for _ in range(n):
        following = defaultdict(int)
        for (v, bins), weight in pending.items():
            left = remaining(v, cap)
            for cell in range(4):
                full = step(bins, cell)
                if left <= int(reserve):
                    following[v, full] += weight * SCALE
                    continue
                x = cell // 2
                p = table[v][x]
                if p:
                    check(left >= 2, "overspent")
                    following[step(v, cell), full] += weight * p
                if p != SCALE:
                    following[step(v, 4 + x), full] += weight * (SCALE - p)
        pending = following
    sums = defaultdict(int)
    for (v, hist), w in pending.items():
        check(remaining(v, cap) <= int(reserve), "premature leaf")
        sums[hist] += w * table[v][0]
    return sums, SCALE ** (n + 1)


def coefficients(weights, scale, n, t):
    """Condition on counts in three independent Bernoulli tapes.

    Draw n eligibility bits at parameter u, thin them by t to give hits,
    then assign independent screens at parameters a on hits and b on misses.
    Conditional on tape totals the used positions are hypergeometric.
    """
    choose = [comb(n, j) for j in range(n + 1)]
    common = lcm(*choose)
    k = [common // d for d in choose]
    w = n + 1
    data = [0] * w**3
    d = t.denominator
    for (_, low_hit, high_miss, high_hit), freq in weights.items():
        if not freq:
            continue
        hits = low_hit + high_hit
        for j in range(hits, n + 1):
            eligible = (
                comb(j, hits)
                * t.numerator**hits
                * (d - t.numerator) ** (j - hits)
                * d ** (n - j)
                * k[hits]
            )
            for i in range(high_hit, n - hits + high_hit + 1):
                good = comb(n - hits, i - high_hit) * k[i]
                for z in range(high_miss, hits + high_miss + 1):
                    bad = comb(hits, z - high_miss) * k[z]
                    data[(j * w + i) * w + z] += freq * eligible * good * bad
    return data, scale * d**n * common**3


@cache
def lines(n, axis):
    width = n + 1
    stride = width ** (2 - axis)
    return [
        [i + j * stride for j in range(width)]
        for i in range(width**3)
        if (i // stride) % width == 0
    ]


def curve(data, n, axis):
    peak = None
    rises = falls = False
    for idx in lines(n, axis):
        row = [data[z] for z in idx]
        diffs = [b - a for a, b in pairwise(row)]
        rises |= max(diffs) > 0
        falls |= min(diffs) < 0
        top = max(a - b for a, b in pairwise(diffs))
        peak = top if peak is None else max(peak, top)
    return peak if rises and falls else 0


def hull(data, den, n, limit):
    stack = [(data, den)]
    splits = 0
    while stack:
        values, q = stack.pop()
        if max(values) * limit.denominator <= limit.numerator * q:
            continue
        splits += 1
        check(splits <= 128, "size bound unconfirmed")
        axis = max(range(3), key=lambda d, values=values: curve(values, n, d))
        low = [0] * len(values)
        high = [0] * len(values)
        for idx in lines(n, axis):
            row = [values[z] for z in idx]
            for i in range(n + 1):
                low[idx[i]] = row[0] << (n - i)
                high[idx[n - i]] = row[-1] << (n - i)
                row = [a + b for a, b in pairwise(row)]
        stack.extend(((low, q << n), (high, q << n)))
    return splits


def dual(cap, reserve, t, eta, q, mix):
    laws = [(F(1), q)]
    for u, a, b, mult in mix:
        check(min(u, a, b, mult) >= 0 and max(u, a, b) <= 1, "infeasible multiplier")
        m = t * u
        laws.append((-mult, ((1 - m) * (1 - b), m * (1 - a), (1 - m) * b, m * a)))

    def term(v, p):
        cell = (*p, p[0] + p[1], p[2] + p[3])
        return prod(x**k for x, k in zip(cell, v, strict=True) if k)

    @cache
    def best(v):
        # Early declaration and abstention are allowed explicitly.
        out = max(F(0), sum(weight * term(v, p) for weight, p in laws))
        balance = remaining(v, cap)
        if balance > int(reserve):
            stay = F(0)
            for x in (0, 1):
                screen = best(step(v, 4 + x))
                full = best(step(v, 2 * x)) + best(step(v, 2 * x + 1)) if balance >= 2 else 0
                stay += max(full, screen)
            out = max(out, stay)
        return out

    result = min(F(1), best(ORIGIN) + eta * sum(row[-1] for row in mix))
    best.cache_clear()
    return result


def verify(entry):
    name = entry["key"]
    obj = entry["rule"]
    check(fingerprint(obj) == entry["hash"], "changed proposal")
    *counts, cap, res = map(int, name.split("_"))
    q = tuple(F(x, sum(counts)) for x in counts)
    check(
        len(counts) == 4 and min(counts) >= 0 and cap in (8, 9) and res in (0, 1),
        "wrong experiment",
    )
    check(obj["budget"] == cap and obj["reserve"] is bool(res), "wrong cap")
    check(tuple(map(F, obj["forecast"])) == q, "wrong alternative")
    t, eta = F(obj["t"]), F(obj["eta"])
    check(t == F(7, 20) and eta == t**4 * (2 - t), "wrong size contract")
    n = cap - res
    table = dict(zip(number(cap, res), obj["coins"], strict=True))
    for state, row in table.items():
        check(len(row) == 1 + int(remaining(state, cap) > res), "bad action width")
        check(all(type(x) is int and 0 <= x <= SCALE for x in row), "bad coin")
        if not res and remaining(state, cap) == 1:
            check(not any(row), "unaffordable extension")
    weights, scale = latent(cap, res, n, table)
    factor = F(obj["factor"])
    check(0 <= factor <= 1, "bad thinning")
    limit = F(obj["size_before"])
    check(0 <= limit and limit * factor <= eta, "level exceeded")
    data, den = coefficients(weights, scale, n, t)
    splits = hull(data, den, n, limit)
    p = (
        sum(v * prod(x**j for x, j in zip(q, h, strict=True)) for h, v in weights.items())
        * factor
        / scale
    )
    top = dual(cap, res, t, eta, q, [tuple(map(F, z)) for z in obj["dual"]])
    check(p == F(obj["lower"]) and top == F(obj["upper"]) and p <= top, "power interval failed")
    return p, top, splits


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--case", choices=CASES, default="perfect")
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.checkpoint:
        item = load(args.checkpoint)
        records = {item["key"]: item}
    else:
        data = load(ROOT / "results/raw/history/policies.json.gz")
        if args.all:
            check(len(data) == 92, "missing policies")
            records = data
        else:
            keys = [CASES[args.case] + f"_{b}_1" for b in (8, 9)]
            records = {k: data[k] for k in keys}
    for k, entry in records.items():
        check(k == entry["key"], "misidentified policy")
        lower, upper, count = verify(entry)
        print(
            f"{k}   power in [{float(lower):.10f}, {float(upper):.10f}]   {count} subdivisions",
            flush=True,
        )
    print("Verified", len(records), "size and power certificates")


if __name__ == "__main__":
    main()
