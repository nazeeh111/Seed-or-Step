"""Standard-library cross-check for the binary envelope against retaining raw ties.

Rebuild endpoints directly from the three training ledgers and the Atari records.
Use power-basis polynomials and exact subdivision to check the complete tests.
This imports neither controller code nor the optimization or analysis programs.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import pairwise, product
from math import comb, isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRID = 1 << 32
LOW = F(7, 20)
HIGH = F(13, 20)
BANDS = ((9, HIGH, F(1, 40)), (4, LOW, LOW**4 * (2 - LOW)))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def unpack(path):
    obj = json.loads(gzip.decompress((ROOT / path).read_bytes()))
    raw = (json.dumps(obj["record"], sort_keys=True, separators=(",", ":")) + "\n").encode()
    check(hashlib.sha256(raw).hexdigest() == obj["sha256"], f"bad receipt {path}")
    return obj["record"]


def outcomes(rows, size):
    labels = Counter()
    for _, (a, b), *_ in rows:
        check(0 <= a <= size and 0 <= b <= size, "invalid validation count")
        delta = 50 * (a - b)
        labels[2 if delta > size else int(delta >= -size)] += 1
    check(sum(labels.values()) == 160, "missing assessment seed")
    return labels


def sources():
    first = json.loads((ROOT / "data/spare-pilots.json").read_text())
    for task, case in unpack("results/raw/spare/live.json.gz")["cases"].items():
        _, nv, _, rows = first["live"][task]
        yield ("live", task, 0), outcomes(case["truth"], nv), [r["ternary"] for r in rows]

    with (ROOT / "data/spare-zoo.csv").open() as f:
        terminal = {
            (r["game"], r["recipe"], int(r["seed"])): float(r["terminal"])
            for r in csv.DictReader(f)
        }
    check(len(terminal) == 1140, "archive roster")
    games = {g for g, _, _ in terminal}
    for g, ix in product(sorted(games), (0, 1)):
        left, right = [("c51", "prioritized"), ("iqn", "qrdqn")][ix]
        counts = Counter()
        for u, v in product((3, 4, 5), repeat=2):
            delta = terminal[g, left, u] - terminal[g, right, v]
            counts[2 if delta > 0.05 else int(delta >= -0.05)] += 1
        rows = first["archive"][f"{g}/{ix}"][1]
        yield ("archive", g, ix), counts, [r["ternary"] for r in rows]

    frozen = unpack("data/confirmation-pilots.json.gz")["roster"]
    rosters = {
        "final": unpack("results/raw/confirmation/census.json.gz")["items"],
        "fresh": unpack("results/raw/replication/census.json.gz")["data"],
    }
    for panel, group in rosters.items():
        check(set(group) == set(frozen) and len(group) == 12, "roster drift")
        for task, rows in group.items():
            plans = frozen[task]["plans"]
            policies = [v["ternary"]["rule"]["raw"] for v in plans]
            yield (panel, task, 0), outcomes(rows, frozen[task]["nv"]), policies


@cache
def states(n):
    return tuple((ties, wins) for wins in range(n + 1) for ties in range(n + 1 - wins))


@cache
def monomials(n, t):
    # Parameter z interpolates the two boundary laws. Expand cell products
    # directly as integer polynomials in z, dividing by denominator^n later.
    scale, w = t.denominator, t.numerator
    v = min(w, scale - w)
    result = []
    for ties, wins in states(n):
        losses = n - ties - wins
        coeff = [comb(n, ties) * comb(n - ties, wins)]
        factors = [(scale - w, -v)] * losses + [(0, 2 * v)] * ties + [(w, -v)] * wins
        for c, d in factors:
            nxt = [0] * (len(coeff) + 1)
            for j, a in enumerate(coeff):
                nxt[j] += c * a
                nxt[j + 1] += d * a
            coeff = nxt
        result.append(coeff)
    return list(zip(*result, strict=True))


def subdivide(row, depth):
    if not depth:
        return max(row)
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = [(a + b) / 2 for a, b in pairwise(row)]
        left.append(row[0])
        right.append(row[-1])
    return max(subdivide(left, depth - 1), subdivide(right[::-1], depth - 1))


@cache
def size(n, t, tickets, den):
    check(len(tickets) == len(states(n)), "wrong ticket count")
    mapping = dict(zip(states(n), tickets, strict=True))
    for (tie, win), val in mapping.items():
        check(type(val) is int and 0 <= val <= den, "invalid probability")
        if tie + win < n:
            check(val <= mapping[tie + 1, win], "loss upgrade")
        if tie:
            check(val <= mapping[tie - 1, win + 1], "tie upgrade")
    poly = [sum(x * y for x, y in zip(row, tickets, strict=True)) for row in monomials(n, t)]
    # Change power basis to degree n Bernstein basis on the whole interval.
    row = [sum(F(poly[i] * comb(k, i), comb(n, i)) for i in range(k + 1)) for k in range(n + 1)]
    return subdivide(row, 3) / (den * t.denominator**n)


def power(counts, n, tickets, den):
    total = 0
    for (i, j), v in zip(states(n), tickets, strict=True):
        total += (
            v
            * comb(n, i)
            * comb(n - i, j)
            * counts[0] ** (n - i - j)
            * counts[1] ** i
            * counts[2] ** j
        )
    return F(total, den * sum(counts.values()) ** n)


def check_witness(row, n, t, eta, q):
    # Check rational feasibility and attained power against an independent
    # integer square root upper bound. Both cases use equal stage costs.
    a = F(row["tangent"])
    k = int(row["trade"])
    r = (eta / t**n - 1) / (1 - t)
    m = 2 * k
    s = (1 - t) * (m - (m + 1) * a) / (m * (1 - a) ** 2)
    w = (1 - t) * t**k / (m * a ** (m - 1) * (1 - a) ** 2)
    check(0 < k < n and t <= a and F(m - 1, m + 1) <= a <= F(m, m + 1), "tangent range")
    check(0 <= r * s <= 1 and 0 <= r * w / (n - k) <= 1 and s + w * t**k <= 1, "infeasible witness")
    check((1 - a) * (s + w * a**m / t**k) == 1 - t, "wrong size at tangent")
    check(w * a ** (m - 1) * (m - (m + 1) * a) == s * t**k, "no stationarity")
    attained = q**n + r * (1 - q) * (s * q**n + w * q ** (n + k))
    check(attained == F(row["attained_rational"]), "lower certificate")
    u = t * q
    hi = F(isqrt(((u.numerator << 192) - 1) // u.denominator) + 1, 1 << 96)
    check(hi**2 >= u and (hi - F(1, 1 << 96)) ** 2 < u, "bad root rounding")
    exact = F(isqrt(u.numerator), isqrt(u.denominator))
    if exact * exact == u:
        hi = exact
    upper = q**n * (1 + r * (1 - t) * (1 - q) / (1 - hi))
    check(upper == F(row["many_upper_rational"]), "upper certificate")
    check(0 <= upper - attained < F(1, 10**25), "inconclusive power gap")
    return upper


def main():
    by = {}
    with (RESULTS / "channel.csv").open() as f:
        for row in csv.DictReader(f):
            ident = (row["suite"], row["task"], int(row["comparison"]), int(row["n"]))
            check(ident not in by, "duplicate comparison")
            by[ident] = row
    check(len(by) == 308, "incomplete panel")
    labels = (
        "frozen_minus_upper",
        "plain_minus_upper",
        "fast",
        "one",
        "many_upper",
        "frozen",
        "plain",
    )
    means = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for key, roster, policies in sources():
        q = F(2 * roster[2] + roster[1], 2 * sum(roster.values()))
        for (n, t, eta), p in zip(BANDS, policies, strict=True):
            entry = by.pop((*key, n))
            check(
                float(q) == float(entry["q"]) and int(entry["alternative"]) == int(q > t), "wrong q"
            )
            tickets = tuple(p["tickets"])
            lim = size(n, t, tickets, GRID)
            check(lim == F(p["upper"]) and lim <= eta, "invalid full test")
            frozen = power(roster, n, tickets, GRID) - F(tickets[0], GRID)
            raw = [(10, 9), (10, 10, 5)][n == 4]
            plain = tuple(raw[i] if i + j == n and i < len(raw) else 0 for i, j in states(n))
            check(size(n, t, plain, 10) <= eta, "invalid pilot-free test")
            standalone = power(roster, n, plain, 10)
            check(
                float(frozen) == float(entry["frozen"])
                and float(standalone) == float(entry["plain"]),
                "wrong power",
            )
            counts["comparisons"] += 1
            if q <= t:
                check(max(frozen, standalone) <= eta, "over-level null")
                continue
            upper = check_witness(entry, n, t, eta, q)
            check((frozen > upper) == bool(int(entry["frozen_exceeds"])), "wrong order")
            check((standalone > upper) == bool(int(entry["plain_exceeds"])), "wrong plain order")
            r = (eta / t**n - 1) / (1 - t)
            fast = q ** (n - 1) * (q + r * t * (1 - q))
            one = q**n * (1 + r * (1 - q))
            values = (frozen - upper, standalone - upper, fast, one, upper, frozen, standalone)
            for v, label in zip(values, labels, strict=True):
                check(float(v) == float(entry[label]), "wrong " + label)
            means[key[0], n][key[1]].append(values)
            counts["alternatives"] += 1
    check(not by and len(means) == 8, "unpaired inputs")
    panels = json.loads((RESULTS / "channel.json").read_text())
    check(len(panels) == 8, "missing summary")
    for p in panels:
        groups = means.pop((p["suite"], p["n"]))
        check(len(groups) == p["clusters"], "incorrect cluster count")
        for i, name in enumerate(("frozen_exceeds", "plain_exceeds")):
            check(sum(v[i] > 0 for g in groups.values() for v in g) == p[name], "wrong wins")
        for i, metric in enumerate(labels):
            mean = sum(sum(v[i] for v in g) / len(g) for g in groups.values()) / len(groups)
            check(abs(float(mean) - p[metric]["mean"]) < 1e-14, "aggregate mismatch")
        print(
            p["suite"],
            p["n"],
            len(groups),
            "clusters, frozen minus upper",
            f"{100 * p['frozen_minus_upper']['mean']:+.3f} pp",
        )
    check(not means, "unused summaries")
    print(
        "Verified",
        counts["comparisons"],
        "cases,",
        counts["alternatives"],
        "ideal-screen witnesses",
    )


if __name__ == "__main__":
    main()
