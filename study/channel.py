"""Post hoc upper bounds for every binary controller, compared with retaining raw ties.

No new observations. Inputs are frozen assessment rosters and registered ternary
tests. A second complete test uses just the raw part of the reviewer's mixture.
"""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction as F

import numpy as np

from seedstep.terminal.ceiling import Witness, envelope
from seedstep.terminal.fallback import Fallback, complete

from . import confirm_fit, confirm_trials, replicate, spare_analysis, spare_live
from . import deadline as dl
from .common import RESULTS, atomic, seed
from .confirm_data import NAMES
from .replication_results import raw
from .score import csv_bytes


def bounds(q: F, b: dl.Boundary, c=1, d=1, reserve=True):
    fast, one, many = envelope(b.n, b.t, b.r, q, c, d, reserve)
    if not fast <= one <= many <= b.eta * (q / b.t) ** b.n:
        raise ArithmeticError("inconsistent bounds")
    return fast, one, many


def populations():
    """All eligible and null workloads. No fitting with any test observation."""
    for panel, task, i, _, table, plans, *_ in spare_analysis.inputs():
        yield panel, task, i, table, [p["ternary"]["policy"] for p in plans]
    fitted = confirm_fit.load(full=False)
    census = spare_live.read(confirm_trials.PUBLIC / "census.json.gz")["items"]
    again = replicate.load("census", replicate.DEST)
    for task in NAMES:
        record = fitted[task]
        rules = [p["ternary"]["rule"]["raw"] for p in record["plans"]]
        for suite, roster in (("final", census), ("fresh", again)):
            # Reuse the original registered test even on the second census.
            # This integration is an unregistered transport check, not a timed trial.
            table = spare_live.matrix(roster[task], record["nv"])
            yield suite, task, 0, table, rules


def evaluate(panel, task, i, table, b, control):
    joint = dl.law(table)
    q = dl.mean(joint)
    _, tie, win = dl.marginal(joint)
    tickets = control["tickets"]
    if str(dl.certify(b, tickets)) != control["upper"]:
        raise ValueError("uncertified raw test")
    # Convert the no-purchase branch into abstention. The raw power
    # left over is a lower bound on what a valid full-data test can do.
    floor = F(tickets[0], dl.GRID)
    reduced = [k - tickets[0] for k in tickets]
    dl.certify(b, reduced)
    frozen = dl.power(joint, b, control) - floor
    if frozen != dl.dot(dl.multinomial(dl.marginal(joint), b.n), reduced) / dl.GRID:
        raise ArithmeticError("unconditional component mismatch")
    frozen_work = spare_analysis.control_points(joint, b, control)
    plain, plain_work = raw(table, b.n)
    fast, fast_work = complete(q, b.n, b.t, b.r)
    if q <= b.t:
        one = many = b.eta
        oracle = dist = witness = attained = None
        if max(frozen, plain, fast) > b.eta:
            raise ArithmeticError("false-positive allowance exceeded")
    else:
        p, one, many = bounds(q, b)
        witness = Witness.fit(b.n, b.t, b.r, q)
        if witness is None:
            raise ArithmeticError("missing matching policy")
        attained = witness.rejection(q, q)
        if not 0 <= many - attained < F(1, 10**25):
            raise ArithmeticError("unclosed ideal-screen bound")
        dist = sum(max(0, z) for z in dl.contributions(joint)) / (q * (1 - q)) if q < 1 else F(0)
        oracle = Fallback.fit(b.n, b.t, b.eta, table).expectation(table)[0]
        if fast != p or oracle - p != (one - p) * dist:
            raise ArithmeticError("wrong recovered fraction")
    return {
        "suite": panel,
        "task": task,
        "comparison": i,
        "n": b.n,
        "q": float(q),
        "ties": float(tie),
        "wins": float(win),
        "alternative": int(q > b.t),
        "tv": float(dist) if dist is not None else None,
        "fast": float(fast),
        "fallback_oracle": float(oracle) if oracle is not None else None,
        "one": float(one),
        "many_upper": float(many),
        "many_upper_rational": str(many),
        "attained_rational": str(attained) if witness else None,
        "tangent": str(witness.a) if witness else None,
        "trade": witness.k if witness else None,
        "frozen": float(frozen),
        "removed": float(floor),
        "plain": float(plain),
        "frozen_minus_upper": float(frozen - many),
        "plain_minus_upper": float(plain - many),
        "frozen_exceeds": int(frozen > many),
        "plain_exceeds": int(plain > many),
        "fast_units": float(fast_work),
        "frozen_units": float(frozen_work),
        "plain_units": float(plain_work),
    }


def summarize(panel, b, records):
    rows = [x for x in records if x["suite"] == panel and x["n"] == b.n]
    alts = [x for x in rows if x["alternative"]]
    nulls = [x for x in rows if not x["alternative"]]
    out = {
        "suite": panel,
        "n": b.n,
        "alternatives": len(alts),
        "clusters": len({r["task"] for r in alts}),
        "nulls": len(nulls),
        "frozen_exceeds": sum(r["frozen_exceeds"] for r in alts),
        "plain_exceeds": sum(r["plain_exceeds"] for r in alts),
        "plain_size_bound": str(replicate.certify(b)),
    }

    def paired(subset, cols, tag):
        by = defaultdict(list)
        for row in subset:
            by[row["task"]].append([row[z] for z in cols])
        means = np.array([np.mean(by[k], axis=0) for k in sorted(by)])
        n = len(means)
        rng = np.random.default_rng(seed("channel-ceiling", panel, b.n, tag))
        idx = rng.integers(n, size=(10000, n))
        lo, hi = np.quantile(means[idx].mean(axis=1), [0.025, 0.975], axis=0)
        for col, m, l, h in zip(cols, means.mean(axis=0), lo, hi, strict=True):
            out[col] = {"mean": float(m), "lo": float(l), "hi": float(h)}

    paired(
        alts,
        [
            "fast",
            "fallback_oracle",
            "one",
            "many_upper",
            "frozen",
            "removed",
            "plain",
            "frozen_minus_upper",
            "plain_minus_upper",
        ],
        "power",
    )
    paired(rows, ["fast_units", "frozen_units", "plain_units"], "units")
    return out


def main():
    bands = list(dl.boundaries())
    for b in bands:
        replicate.certify(b)
    rows = [
        evaluate(panel, task, i, table, b, rule)
        for panel, task, i, table, plans in populations()
        for b, rule in zip(bands, plans, strict=True)
    ]
    if len({(r["suite"], r["task"], r["comparison"], r["n"]) for r in rows}) != 308:
        raise ValueError("incomplete study")
    panels = [
        summarize(panel, b, rows) for panel in ("live", "archive", "final", "fresh") for b in bands
    ]
    atomic(RESULTS / "channel.csv", csv_bytes(rows))
    atomic(
        RESULTS / "channel.json",
        (json.dumps(panels, indent=2, allow_nan=False) + "\n").encode(),
    )
    for z in panels:
        print(
            z["suite"],
            z["n"],
            z["alternatives"],
            [round(100 * z[m]["mean"], 4) for m in ("one", "many_upper", "frozen", "plain")],
            flush=True,
        )


if __name__ == "__main__":
    main()
