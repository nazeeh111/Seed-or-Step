"""Rational, outcome-by-outcome checks suggested by the adversarial review."""

import json
from fractions import Fraction as F
from itertools import product
from math import prod

from seedstep.terminal import Rule
from seedstep.terminal.history import joint

from .common import RESULTS, atomic
from .deadline import Boundary, cap_bound, complete_power, law, mean
from .terminal_analysis import value


def earlier(table, t, high_coin=True):
    """Integrate every prefix, the final screen and a replacement draw."""
    q = sum(table[1::2])
    mass = F(0)
    work = F(0)
    for path in product(range(4), repeat=3):
        prob = prod(table[i] for i in path)
        first_miss = next((i + 1 for i, x in enumerate(path) if x % 2 == 0), None)
        work += 2 * (first_miss or 3) * prob
        if first_miss:
            continue
        position = next((i + 1 for i, x in enumerate(path) if x < 2), None)
        coin = t**position if position else F(0)
        mass += coin * prob
        for x, p in enumerate(table):
            if x < 2:
                outcome, units = q, 3
            else:
                immediate = t if high_coin else F(0)
                outcome = immediate + (1 - immediate) * (x % 2)
                units = 2 - immediate
            mass += prob * (1 - coin) * p * outcome
            work += prob * (1 - coin) * p * units
    return mass, work


def earlier_check():
    t = F(7, 20)
    b = Boundary(t, 4, F(1))
    joint_q = law([[55, 0, 5], [5, 0, 35]])
    table = [z for row in joint_q for z in (row[0], row[2])]
    q = mean(joint_q)
    fast = Rule(b.n, t, b.r, frozenset())
    rate, cost = value(joint_q, fast)
    bound = cap_bound(joint_q, t, b.n, b.eta)
    power, spent = earlier(table, t)
    missing = earlier(table, t, False)[0]
    if not missing < bound < power or not rate == complete_power(joint_q, b):
        raise ArithmeticError("earlier-screen comparison failed")
    if not all(row[2] >= (q - t) / (1 - t) * sum(row) for row in joint_q):
        raise ArithmeticError("trigger did fire")
    # Highest rejection for any null is controlled analytically. Here also
    # enumerate a grid of null laws to catch a wrong branch or index.
    largest = F(0)
    for a, d in product(range(11), range(4)):
        null = joint(t, F(a, 10), F(d, 3))
        hit, _ = earlier(null, t)
        largest = max(largest, hit)
    if largest != b.eta:
        raise ArithmeticError("null witness mismatch")
    return {
        "q": q,
        "complete": rate,
        "complete_cost": cost,
        "smaller_cap_bound": bound,
        "with_earlier_screens": power,
        "cost": spent,
        "without_high_rejection": missing,
        "max_on_boundary_grid": largest,
        "eta": b.eta,
    }


def replacement_check():
    t = F(7, 20)
    b = Boundary(t, 4, F(1, 2))
    counts = [[19, 0, 1], [60, 0, 20], [11, 0, 89]]
    q = law(counts)
    m = mean(q)
    rule = Rule.fit(b.n, t, b.eta, counts)
    if rule.replace != frozenset((0, 1)):
        raise ArithmeticError("wrong bins")
    base = value(q, rule)[0]
    # Exchange 1/4 probability of original completion in bin zero for
    # replacing and requiring a success whose screen is also in {0,1}.
    delta = m**3 * F(1, 4) * (sum(q[0]) * (q[0][2] + q[1][2]) - q[0][2])
    if delta <= 0 or F(1, 4) > b.r * (1 - t):
        raise ArithmeticError("invalid larger class")
    return {"terminal": base, "with_replacement_screen": base + delta, "gain": delta}


def blind_check():
    t = F(7, 20)
    b = Boundary(t, 4, F(1))
    ties = law([[0, 1, 0]])
    return {"complete_binary": complete_power(ties, b), "all_at_least_tie": b.eta / (2 * t) ** b.n}


def main():
    raw = {
        "earlier": earlier_check(),
        "fresh_screen": replacement_check(),
        "coarsening": blind_check(),
    }
    rows = {
        k: {name: {"exact": str(v), "approx": float(v)} for name, v in block.items()}
        for k, block in raw.items()
    }
    atomic(RESULTS / "counterexamples.json", (json.dumps(rows, indent=2) + "\n").encode())
    for k, d in rows.items():
        print(k, {name: p["approx"] for name, p in d.items()})


if __name__ == "__main__":
    main()
