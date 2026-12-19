"""Post hoc opponent choices, fresh-pilot diagnostic and independently scored test sets."""

import argparse
import json
import math

import numpy as np

from seedstep.terminal.fallback import Fallback, complete

from . import confirm_fit as cf
from . import confirm_trials as ct
from . import deadline as dl
from . import replicate as trial
from . import spare_live as live
from .common import RESULTS, atomic, seed
from .confirm_data import NAMES
from .score import csv_bytes


def raw(table, n):
    """Tie tolerance is drawn once before opening the first pair."""
    _, tie, win = dl.marginal(dl.law(table))

    def survive(j):
        return sum(
            math.comb(j, i) * tie**i * win ** (j - i) * trial.raw_prob(i, n) for i in range(j + 1)
        )

    return survive(n), 2 * sum(survive(k) for k in range(n))


def value(table, b, method, plan):
    q = dl.mean(dl.law(table))
    p, w = complete(q, b.n, b.t, b.r)
    if method == "fast":
        return p, w
    if method == "mixture":
        a, c = raw(table, b.n)
        return (1 - trial.PORTION) * p + trial.PORTION * a, (
            1 - trial.PORTION
        ) * w + trial.PORTION * c
    chosen = [0, 1] if method == "nonwin" else plan[method]
    return Fallback(b.n, b.t, b.r, frozenset(chosen)).expectation(table)


def assess(task, bi, block, plan, table):
    b = cf.BANDS[bi]
    q = dl.mean(dl.law(table))
    row = {
        "task": task,
        "n": b.n,
        "t": float(b.t),
        "block": block,
        "mean": float(q),
        "alt": int(q > b.t),
    }
    for m in trial.METHODS:
        p, w = value(table, b, m, plan)
        if not (0 <= p <= 1 and 0 <= w <= 2 * b.n + 1) or (q <= b.t and p > b.eta):
            raise ArithmeticError("invalid size or work")
        row[m + "_power"] = float(p)
        row[m + "_units"] = float(w)
        row[m + "_charged"] = float(w) + trial.WIDTH * 2 * int(m in ("learned", "priced"))
    return row


def observed(row, entries, block):
    i = 0 if row["n"] == 9 else 1
    for m in trial.METHODS:
        r = entries[row["block"], i, m]
        take = r["actions"]
        if not take:
            raise ArithmeticError("no assessment draw")
        training = sum(z[5] for z in take) * 1e-9
        running = sum(z[6] for z in take) * 1e-9
        ct, wall = [n * 1e-9 for n in r["controller"]]
        pilot = plan = 0.0
        if m in ("learned", "priced"):
            pilot = sum(z[2] + z[4] for z in block["rows"]) * 1e-9
            # Charge the entire joint calculation to either deployed rule.
            plan = block["clock"][0] * 1e-9
        row.update(
            {
                m + "_observed": r["units"],
                m + "_reject": int(r["reject"]),
                m + "_exhausted": int(r["units"] >= 2 * row["n"]),
                m + "_device": training,
                m + "_controller": ct,
                m + "_elapsed": running + wall,
                m + "_cpu": ct + training,
                m + "_single": ct + training + pilot + plan,
                m + "_pilot": pilot,
                m + "_fit": plan,
            }
        )


def summarize(rows, b):
    rows = [r for r in rows if r["n"] == b.n]
    by = {name: [r for r in rows if r["task"] == name] for name in NAMES}
    rcount = len(by[NAMES[0]])
    if any(len(group) != rcount or len({z["alt"] for z in group}) != 1 for group in by.values()):
        raise ValueError("incorrect resampling group")
    alt = [task for task, group in by.items() if group[0]["alt"]]
    null = [k for k in by if k not in alt]
    rng = np.random.default_rng(seed(trial.BASE, "paired-replication", b.n))
    ix_a = rng.integers(0, len(alt), size=(10000, len(alt)))
    ix_c = rng.integers(0, len(by), size=(10000, len(by)))

    def estimate(metric, method, other=None):
        tasks, sample = (alt, ix_a) if metric == "power" else (NAMES, ix_c)
        data = np.array(
            [
                [
                    r[method + "_" + metric] - (r[other + "_" + metric] if other else 0)
                    for r in by[k]
                ]
                for k in tasks
            ]
        )
        means = data.mean(axis=1)
        lo, hi = np.quantile(means[sample].mean(axis=1), [0.025, 0.975])
        return {
            "mean": float(means.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "positive_tasks": int((means > 1e-13).sum()),
            "negative_tasks": int((means < -1e-13).sum()),
            "positive_blocks": int((data.mean(axis=0) > 1e-13).sum()),
        }

    panel = {
        "t": float(b.t),
        "n": b.n,
        "alt": len(alt),
        "null": len(null),
        "replications": rcount,
        "raw_size_bound": str(trial.certify(b)),
        "methods": {},
        "paired": {},
    }
    metrics = ["power", "units", "charged"]
    actual = "fast_cpu" in rows[0]
    if actual:
        metrics += ["observed", "cpu", "device", "controller", "elapsed", "single", "pilot", "fit"]
    for method in trial.METHODS:
        z = {k: estimate(k, method) for k in metrics}
        z["max_null"] = max((r[method + "_power"] for k in null for r in by[k]), default=None)
        if actual:
            z["observed_true"] = sum(r[method + "_reject"] for k in alt for r in by[k])
            z["observed_false"] = sum(r[method + "_reject"] for k in null for r in by[k])
            z["exhausted"] = sum(r[method + "_exhausted"] for r in rows)
        panel["methods"][method] = z
    for m, j in [
        ("learned", "fast"),
        ("learned", "nonwin"),
        ("learned", "mixture"),
        ("priced", "fast"),
        ("nonwin", "fast"),
        ("mixture", "fast"),
    ]:
        panel["paired"][m + "-" + j] = {k: estimate(k, m, j) for k in metrics}
    return panel


def original(plans, census):
    rows = []
    for task in NAMES:
        entry = plans[task]
        table = live.matrix(census[task], entry["nv"])
        for i, b in enumerate(cf.BANDS):
            prior = {m: entry["plans"][i][m]["rule"]["replace"] for m in ("learned", "priced")}
            rows.append(assess(task, i, 0, prior, table))
    arrow = plans["ArrowHead"]
    before = live.matrix(arrow["observations"], arrow["nv"])
    if before != [[1, 1, 1], [0, 0, 0], [0, 1, 28]]:
        raise ValueError("pilot example changed")
    changed = [[0, 0, 3], *before[1:]]
    rule = Fallback.fit(cf.BANDS[0].n, cf.BANDS[0].t, cf.BANDS[0].eta, changed)
    alt = [z for z in rows if z["n"] == 9 and z["alt"]]
    modified = rule.expectation(live.matrix(census["ArrowHead"], arrow["nv"]))[0]
    adversarial = np.mean(
        [
            float(modified if z["task"] == "ArrowHead" else z["learned_power"]) - z["fast_power"]
            for z in alt
        ]
    )
    return [summarize(rows, b) for b in cf.BANDS], {
        "original": before,
        "changed": changed,
        "changed_low": sorted(rule.replace),
        "changed_mean_gain": float(adversarial),
    }


def main(previous_only=False):
    plans = cf.load(full=False)
    census = live.read(ct.PUBLIC / "census.json.gz")["items"]
    first, attack = original(plans, census)
    payload = {"original": first, "perturbation": attack}
    if not previous_only:
        frozen, runs, truth = trial.verify()
        rows = []
        for task in NAMES:
            nv = frozen[task]["nv"]
            table = live.matrix(truth[task], nv)
            prior = live.matrix(census[task], nv)
            log = {(r["block"], r["boundary"], r["method"]): r for r in runs[task]}
            for j, block in enumerate(frozen[task]["blocks"]):
                for i, option in enumerate(block["plans"]):
                    for label, counts in (("original", prior), ("fresh", table)):
                        row = assess(task, i, j, option, counts)
                        if label == "fresh":
                            observed(row, log, block)
                        rows.append({"roster": label, **row})
        for label in ("original", "fresh"):
            panel = [r for r in rows if r["roster"] == label]
            payload["new_pilots_" + label] = [summarize(panel, b) for b in cf.BANDS]
        fresh = [r for r in rows if r["roster"] == "fresh"]
        original_rows = [r for r in rows if r["roster"] == "original"]
        atomic(RESULTS / "replication.csv", csv_bytes(fresh))
        atomic(RESULTS / "replication-original.csv", csv_bytes(original_rows))
        atomic(
            RESULTS / "replication.json",
            (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode(),
        )
    print(attack)
    for name, panels in payload.items():
        if isinstance(panels, list):
            for p in panels:
                print(
                    name,
                    p["n"],
                    p["alt"],
                    {m: round(r["power"]["mean"], 7) for m, r in p["methods"].items()},
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-only", action="store_true")
    main(parser.parse_args().previous_only)
