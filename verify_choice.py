"""Reconstruct a fresh-or-extend decision from a frozen pilot and paid prefix.

The census, raw training datasets and numerical optimization packages are not
needed. Try python3 -B verify_choice.py --through 5, then the complete prefix.
"""

import argparse
import random
from fractions import Fraction as F

from scripts.verify_channel import check, unpack
from seedstep.terminal import Rule
from seedstep.terminal.fallback import Fallback
from study.common import seed

METHODS = ("fast", "low", "terminal", "learned", "priced")


def inputs():
    pilots = unpack("data/confirmation-pilots.json.gz")["roster"]
    runs = unpack("results/raw/confirmation/decisions.json.gz")["items"]
    check(set(pilots) == set(runs) and len(pilots) == 12, "wrong tasks")
    return pilots, runs


def category(scores, n):
    a, b = scores
    check(all(type(s) is int and 0 <= s <= n for s in scores), "invalid count")
    return 2 if 50 * (a - b) > n else int(50 * (a - b) >= -n)


def plan(pilot, n, method):
    check(n in (4, 9) and method in METHODS, "unknown design")
    t = F(7, 20) if n == 4 else F(13, 20)
    eta = t**4 * (2 - t) if n == 4 else F(1, 40)
    table = [[0] * 3 for _ in range(3)]
    nv = pilot["nv"]
    check(len(pilot["observations"]) == 32, "wrong pilot length")
    for early, last, *_ in pilot["observations"]:
        table[category(early, nv)][category(last, nv)] += 1
    r = (eta / t**n - 1) / (1 - t)
    if method == "fast":
        rule = Rule(n, t, r, frozenset())
    elif method == "terminal":
        rule = Rule.fit(n, t, eta, table)
    elif method == "low":
        rule = Fallback(n, t, r, frozenset({0}))
    else:
        rule = Fallback.fit(n, t, eta, table, price=F(1, 200) if method == "priced" else F(0))
    kind = method if method in ("fast", "terminal") else "fallback"
    recorded = pilot["plans"][int(n == 4)][method]["rule"]
    check(recorded == {"kind": kind, "replace": sorted(rule.replace)}, "pilot decision mismatch")
    return rule, table


class NextPurchase(Exception):
    """Stop before accessing the next observation."""


def replay(name, pilot, run, through=None, show=True):
    check(through is None or type(through) is int and through >= 0, "bad prefix")
    method = run["method"]
    bi = run["boundary"]
    key = [name, run["stream"], bi]
    check(
        pilot["task"] == name and bi in (0, 1) and 0 <= run["stream"] < 8, "invalid task or stream"
    )
    n = 4 if bi else 9
    rule, table = plan(pilot, n, method)
    if show:
        print(name, method, "stream", run["stream"], "n", n, "t", rule.t, "level", rule.level)
        print("pilot rows [loss,tie,win]", table, "replacement bins", sorted(rule.replace))
    used = seen = randomizations = 0
    position = -1
    opened = False

    def draw(label, j, limit):
        return random.Random(seed(758964, "final", key, label, j)).randrange(limit)

    def coin(p):
        nonlocal randomizations
        u = draw("decision", randomizations, p.denominator)
        check(run["coins"][randomizations] == [p.denominator, u], "wrong decision draw")
        randomizations += 1
        if show:
            print(f"   ticket {u} < {p.numerator} of {p.denominator} -> {u < p.numerator}")
        return u < p.numerator

    def buy(op):
        nonlocal used, seen, position, opened
        check(op in ("direct", "screen", "extend") and (op != "extend" or opened), "order")
        price = 1 if op != "direct" else 2
        check(used + price + int(op == "screen") <= 2 * n + 1, "insufficient budget")
        if seen == through:
            raise NextPurchase(op)
        action, j, scores, tie, visible, *_ = run["actions"][seen]
        position += int(op != "extend")
        check(
            action == op and j == draw("roster", position, 160), "wrong action or roster position"
        )
        opened = op == "screen"
        x = category(scores, pilot["nv"])
        expected_coin = draw("tie", position, 2) if not opened and x == 1 else None
        expected = x if opened else (expected_coin if x == 1 else int(x == 2))
        check(expected_coin == tie and visible == expected, "invalid tie conversion or disclosure")
        seen += 1
        used += price
        if show:
            print(
                f"{seen:2}  {op:<6}  pair {j:3}  correct {scores}  tie {tie}  visible {visible}  spent {used}"
            )
        return visible

    try:
        reject = rule.test(buy, coin)
    except NextPurchase as stop:
        if show:
            print("unresolved at cost", used, "next purchase", stop.args[0])
        return None, used, stop.args[0]
    check(through is None or through == seen, "prefix exceeds the final action")
    if through is None:
        check(seen == len(run["actions"]) and randomizations == len(run["coins"]), "unused entry")
        check(reject == run["reject"] and used == run["units"], "wrong verdict or cost")
    if show:
        print(
            f"exclude mean <= {rule.t}" if reject else "unresolved",
            "at cost",
            used,
            "of",
            2 * n + 1,
        )
    return reject, used, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="optdigits")
    p.add_argument("--stream", type=int, choices=range(8), default=0)
    p.add_argument("--n", type=int, choices=(4, 9), default=4)
    p.add_argument("--method", choices=METHODS, default="learned")
    p.add_argument("--through", type=int)
    p.add_argument("--all", action="store_true", help="verify all five non-history binary rules")
    args = p.parse_args()
    pilots, runs = inputs()
    if args.all and args.through is not None:
        p.error("select one run to inspect a prefix")
    keys = set()
    for name, group in runs.items():
        for run in group:
            tag = (name, run["method"], run["stream"], run["boundary"])
            if run["method"] not in METHODS:
                continue
            if args.all or tag == (args.task, args.method, args.stream, int(args.n == 4)):
                check(tag not in keys, "duplicate decision")
                keys.add(tag)
                replay(name, pilots[name], run, args.through, not args.all)
    check(len(keys) == (960 if args.all else 1), "missing decision")
    if args.all:
        print("Verified", len(keys), "directional decisions without the census")


if __name__ == "__main__":
    main()
