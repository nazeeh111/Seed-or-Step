"""Audit the prospective follow-up and reduce paired results by game or dataset."""

import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from . import spare_archive as archive
from . import spare_live as live
from .benchmark import payload
from .common import DATA, RESULTS, atomic, digest, seed
from .deadline import (
    GRID,
    SPEC,
    boundaries,
    cap_bound,
    certify,
    contributions,
    forecast,
    law,
    marginal,
    mean,
    multinomial,
    plan,
    power,
    states,
)
from .score import csv_bytes

METHODS = SPEC["methods"]
BANDS = list(boundaries())
REPS = SPEC["paired_streams"]


def control_points(joint, b, policy):
    """Exact expected resource use under the registered early exits."""
    n = b.n
    q = mean(joint)
    if policy["rule"] == "screen":
        outside = 1 - sum(sum(joint[i]) for i in policy["bins"])
        return 2 * sum(q**j for j in range(n)) + q ** (n - 1) * b.r * outside
    if policy["rule"] == "complete":
        a = b.r * b.t / n
        none = sum(q**j for j in range(n))
        one = sum(q**j for j in range(n - 1)) + sum(j * q ** (j - 1) * (1 - q) for j in range(1, n))
        return 2 * ((1 - a) * none + a * one)
    # A fixed uniform ticket is still undecided exactly between the
    # all-loss and all-win continuations of this prefix.
    curve = dict(zip(states(n), policy["tickets"], strict=True))
    prefix = F(0)
    for j in range(n):
        for (ties, wins), prob in zip(states(j), multinomial(marginal(joint), j), strict=True):
            prefix += prob * (curve[ties, wins + n - j] - curve[ties, wins])
    return 2 * prefix / GRID


def inputs():
    """Verify all pilots against the commitment published before the new trials."""
    root = live.PUBLIC
    lock = json.loads((DATA / "spare-pilots.json").read_text())
    if lock["acquisition"] != live.contract() or lock["archive_code"] != digest(
        Path(archive.__file__)
    ):
        raise ValueError("fitted code changed")
    cohorts = live.read(root / "live.json.gz")["cases"]
    old = archive.read(root / "archive.json.gz")
    source = archive.load()
    if old["summary"] != digest(archive.SUMMARY):
        raise ValueError("archive summary drift")
    seen = {"live": {}, "archive": {}}
    for task in SPEC["live_datasets"]:
        src = cohorts[task]
        fit = src["pilot"]
        rows = fit["pilot"]
        nv = fit["nv"]
        cpu, wall = (
            np.asarray([z[2:] for z in rows], dtype=float).sum(axis=0).reshape(2, 2).sum(axis=0)
            * 1e-9
        )
        seen["live"][task] = [fit["sha256"], nv, [z[:2] for z in rows], strip(fit["plans"])]
        yield (
            "live",
            task,
            0,
            live.matrix(rows, nv),
            live.matrix(src["truth"], nv),
            fit["plans"],
            src["logs"],
            cpu,
            wall,
            2 * len(rows),
        )
    for game, i in archive.cases(source):
        cid = archive.case_id(game, i)
        fit = old["pilots"][cid]
        left = archive.cells(source, game, i, archive.PILOT)
        right = archive.cells(source, game, i, archive.TEST)
        if fit["counts"] != archive.counts(left):
            raise ValueError("archive fit rows changed")
        seen["archive"][cid] = [fit["counts"], strip(fit["plans"])]
        # Each individual recorded trajectory occurs in two Cartesian pairs.
        bill = sum(c + d for _, _, c, d in left) / len(archive.PILOT)
        yield (
            "archive",
            game,
            i,
            fit["counts"],
            archive.counts(right),
            fit["plans"],
            old["runs"][cid],
            bill,
            bill,
            2 * len(archive.PILOT),
        )
    if payload({**lock, **seen}) != (DATA / "spare-pilots.json").read_bytes():
        raise ValueError("fitted rules differ from the pre-assessment commitment")


def strip(plans):
    return [{m: row[m]["policy"] for m in METHODS} for row in plans]


def account(phase, logs, one, pilot_cpu, pilot_wall, pilot_units, method):
    """Pilot cost for a single decision and an eight-decision amortization."""
    if len(logs) != REPS or {z["stream"] for z in logs} != set(range(REPS)):
        raise ValueError("unpaired follow-up")
    lengths = np.mean([z["units"] for z in logs])
    spent = [a for z in logs for a in z["actions"]]
    if phase == "live":
        device = sum(z[3] for z in spent) * 1e-9 / REPS
        serial = sum(z[4] for z in spent) * 1e-9 / REPS
    else:
        device = serial = sum(z[3] for z in spent) / REPS
    ctl, wall = np.mean([z["controller"] for z in logs], axis=0) * 1e-9
    needs_pilot = method in ("calibrated", "ternary")
    fitting = one["cpu"] * 1e-9
    cpu_bill = fitting + pilot_cpu * needs_pilot
    time_bill = one["wall"] * 1e-9 + pilot_wall * needs_pilot
    return {
        "reject": sum(z["reject"] for z in logs) / REPS,
        "observed_units": lengths,
        "device_s": device,
        "elapsed_s": serial + wall,
        "controller_s": ctl,
        "controller_wall_s": wall,
        "total_s": device + ctl,
        "pilot_units": pilot_units * int(needs_pilot),
        "pilot_s": pilot_cpu * needs_pilot,
        "fit_s": fitting,
        "single_s": device + ctl + cpu_bill,
        "amortized_s": device + ctl + cpu_bill / REPS,
        "single_elapsed_s": serial + wall + time_bill,
        "starts": sum(z[0] != "extend" for z in spent) / REPS,
        "screen_rate": sum(z[0] == "screen" for z in spent) / REPS,
        "replace_rate": sum(z[0] == "screen" for z in spent) / REPS
        - sum(z[0] == "extend" for z in spent) / REPS,
    }


def evaluate(phase, task, i, pilot, truth, policies, records, cpu, wall, units):
    train, test = law(pilot), law(truth)
    q = mean(test)
    for bi, b in enumerate(BANDS):
        fitted = policies[bi]
        oracle_bins = [j for j, x in enumerate(contributions(test)) if x > 0]
        oracle = {"rule": "screen", "bins": oracle_bins}
        base = power(test, b, {"rule": "complete"})
        best_screen = power(test, b, oracle)
        best = max(base, best_screen)
        threshold = forecast(test, b, [2])
        predicted = forecast(train, b, [2])
        bound = cap_bound(test, b.t, b.n, b.eta)
        row = {
            "suite": phase,
            "task": task,
            "pair": i,
            "t": float(b.t),
            "n": b.n,
            "eta": float(b.eta),
            "r": float(b.r),
            "q_pilot": float(mean(train)),
            "q": float(q),
            "alternative": int(q > b.t),
            "pilot_gap": float(predicted),
            "gap": float(threshold),
            "pilot_positive": int(predicted > 0),
            "screen_positive": int(threshold > 0),
            "optimal_positive": int(best_screen > base),
            "oracle_power": float(best),
            "oracle_gain": float(best - base),
            "smaller_cap_bound": float(bound),
            "oracle_certified": int(best_screen > bound),
            "ties": float(marginal(test)[1]),
        }
        for method in METHODS:
            one = fitted[method]
            policy = one["policy"]
            if method == "ternary":
                if str(certify(b, policy["tickets"])) != policy["upper"]:
                    raise ValueError("invalid raw test certificate")
            elif policy != plan(pilot, b, method):
                raise ValueError("wrong pilot rule")
            exact = power(test, b, policy)
            if q <= b.t and exact > b.eta:
                raise ValueError("null rejection above level")
            if method == "screen" and exact - base != q ** (b.n - 1) * b.r * threshold:
                raise ValueError("forecast identity failed")
            if method != "ternary" and exact > best:
                raise ValueError("binary envelope exceeded")
            data = [z for z in records if z["method"] == method and z["boundary"] == bi]
            metric = account(phase, data, one, cpu, wall, units, method)
            metric.update(
                power=float(exact),
                expected_units=float(control_points(test, b, policy)),
                gain=float(exact - base),
                certified=int(exact > bound),
                choose_screen=int(policy["rule"] == "screen"),
            )
            row.update({f"{method}_{k}": v for k, v in metric.items()})
        yield row


def interval(rows, phase, b):
    # First average over eligible contrasts within a game. Report the contrast-
    # weighted mean separately. A game with no eligible contrast is absent.
    keys = sorted({r["task"] for r in rows})
    draws = np.random.default_rng(seed(SPEC["seed"], "spare-bootstrap", phase, b.n, len(rows)))
    ids = draws.integers(0, len(keys), (SPEC["bootstrap"], len(keys)))

    def summarize(values):
        theta = np.array(
            [
                np.mean([v for v, r in zip(values, rows, strict=True) if r["task"] == task])
                for task in keys
            ]
        )
        lo, hi = np.quantile(theta[ids].mean(axis=1), [0.025, 0.975])
        return {
            "mean": float(theta.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "pair_mean": float(np.mean(values)),
        }

    return summarize


def panel(phase, b, rows):
    alt = [r for r in rows if r["alternative"]]
    null = [r for r in rows if not r["alternative"]]

    def sizes(a):
        return {"tasks": len({r["task"] for r in a}), "contrasts": len(a)}

    a = interval(alt, phase, b)
    all_tasks = interval(rows, phase, b)
    direction = Counter((r["pilot_positive"], r["screen_positive"]) for r in alt)
    cal = [r for r in alt if r["calibrated_choose_screen"]]
    report = {
        "suite": phase,
        "t": float(b.t),
        "n": b.n,
        "eta": float(b.eta),
        "r": float(b.r),
        "alt": sizes(alt),
        "null": sizes(null),
        "pilot_confusion": {
            k: direction[v]
            for k, v in {"TP": (1, 1), "FP": (1, 0), "FN": (0, 1), "TN": (0, 0)}.items()
        },
        "calibrated_screen_count": len(cal),
        "calibrated_improvements": sum(r["calibrated_gain"] > 0 for r in cal),
        "oracle_improvements": sum(r["optimal_positive"] for r in alt),
        "oracle_certified": sum(r["oracle_certified"] for r in alt),
        "oracle_gain": a([r["oracle_gain"] for r in alt]),
        "power": {},
        "differences": {},
        "size": {},
        "costs": {},
    }
    for m in METHODS:
        report["power"][m] = a([r[m + "_power"] for r in alt])
        report["size"][m] = max((r[m + "_power"] for r in null), default=None)
        report["costs"][m] = {
            k: all_tasks([r[m + "_" + k] for r in rows])
            for k in (
                "observed_units",
                "expected_units",
                "pilot_units",
                "screen_rate",
                "replace_rate",
                "device_s",
                "elapsed_s",
                "controller_s",
                "total_s",
                "fit_s",
                "pilot_s",
                "single_s",
                "amortized_s",
                "single_elapsed_s",
            )
        }
    for m, ref in (
        ("screen", "complete"),
        ("calibrated", "complete"),
        ("screen", "ternary"),
        ("calibrated", "ternary"),
        ("ternary", "complete"),
    ):
        d = a([r[m + "_power"] - r[ref + "_power"] for r in alt])
        d.update(
            {
                k: all_tasks([r[m + "_" + k] - r[ref + "_" + k] for r in rows])
                for k in ("expected_units", "observed_units", "elapsed_s", "total_s", "single_s")
            }
        )
        report["differences"][m + "-" + ref] = d
    return report


def main():
    live.run("verify", live.PUBLIC)
    archive.run("verify", live.PUBLIC)
    rows = [r for args in inputs() for r in evaluate(*args)]
    if len(rows) != 260:
        raise ValueError("incomplete follow-up")
    summary = []
    for phase in ("live", "archive"):
        for b in BANDS:
            subset = [r for r in rows if r["suite"] == phase and r["n"] == b.n]
            out = panel(phase, b, subset)
            print(
                phase,
                float(b.t),
                out["alt"],
                out["pilot_confusion"],
                {m: round(z["mean"], 5) for m, z in out["power"].items()},
            )
            summary.append(out)
    atomic(RESULTS / "spare.csv", csv_bytes(rows))
    atomic(RESULTS / "spare.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
