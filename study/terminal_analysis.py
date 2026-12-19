"""Power, cost and transfer of a frozen last-slot decision on each empirical law."""

import json
from fractions import Fraction as F

from seedstep.terminal import Rule

from . import spare_analysis as baseline
from . import spare_archive as archive
from . import terminal_trials as trials
from .common import RESULTS, atomic
from .deadline import SPEC, cap_bound, complete_power, law, mean, power
from .score import csv_bytes


def value(joint, rule):
    """Exact power and work for any fixed bin set, including a shifted forecast."""
    q = mean(joint)
    t, r, n = rule.t, rule.r, rule.n
    mass = sum(sum(joint[i]) for i in rule.replace)
    hits = sum(joint[i][2] + joint[i][1] / 2 for i in rule.replace)
    gain = r * q ** (n - 1) * (mass * (q - t) - (1 - t) * hits)
    base = 2 * (sum(q**j for j in range(n)) - r * t * q ** (n - 1))
    added = r * q ** (n - 1) * (t + (1 + t) * mass) if rule.replace else F(0)
    return complete_power(joint, rule) + gain, base + added


def prices(phase, entries, fit, prior_cpu, prior_wall, units, arm):
    if len(entries) != SPEC["paired_streams"]:
        raise ValueError("missing matched trial")
    n = len(entries)
    spent = [z for row in entries for z in row["actions"]]
    nsec = 1e-9 / n
    if phase == "live":
        device = sum(z[-2] for z in spent) * nsec
        duration = sum(z[-1] for z in spent) * nsec
    else:
        device = duration = sum(z[2][1] for z in spent) / n
    controller = sum(z["controller"][0] for z in entries) * nsec
    latency = sum(z["controller"][1] for z in entries) * nsec
    pilot = prior_cpu if arm == "conditional" else 0
    pilot_elapsed = prior_wall if arm == "conditional" else 0
    return {
        "rejections": sum(z["reject"] for z in entries),
        "observed_units": sum(z["units"] for z in entries) / n,
        "controller_s": controller,
        "controller_elapsed_s": latency,
        "device_s": device,
        "elapsed_s": duration + latency,
        "total_s": controller + device,
        "single_s": controller + device + pilot + fit[0] * 1e-9,
        "single_elapsed_s": duration + latency + pilot_elapsed + fit[1] * 1e-9,
        "amortized_s": controller + device + (pilot + fit[0] * 1e-9) / n,
        "fit_s": fit[0] * 1e-9,
        "pilot_s": pilot,
        "pilot_units": units if arm == "conditional" else 0,
        "screens": sum(z[0] == "screen" for z in spent),
        "replacements": sum(
            len(e["actions"]) >= 2
            and e["actions"][-2][0] == "screen"
            and e["actions"][-1][0] == "direct"
            for e in entries
        ),
        "extensions": sum(z[0] == "extend" for z in spent),
        "early_rejections": sum(e["reject"] and e["actions"][-1][0] == "screen" for e in entries),
    }


def rowdata(panel, phase, task, i, pilot, truth, policies, records, cpu, wall, units):
    key = task if phase == "live" else archive.case_id(task, i)
    fit, test = law(pilot), law(truth)
    q = mean(test)
    case = panel[phase][key]
    for bi, b in enumerate(trials.BANDS):
        learned = Rule.fit(b.n, b.t, b.eta, pilot)
        fast = Rule.fit(b.n, b.t, b.eta)
        oracle = Rule.fit(b.n, b.t, b.eta, truth)
        pred = value(fit, learned)[0] - value(fit, fast)[0]
        gain = value(test, learned)[0] - value(test, fast)[0]
        limit = value(test, oracle)[0] - value(test, fast)[0]
        cap = cap_bound(test, b.t, b.n, b.eta)
        if (
            gain > limit
            or limit > b.r * q ** (b.n - 1) * max(0, q - b.t) * (1 - q)
            or (not learned.replace and pred != 0)
        ):
            raise ValueError("power envelope violation")
        fitted = policies[bi]
        row = {
            "suite": phase,
            "task": task,
            "pair": i,
            "t": float(b.t),
            "n": b.n,
            "q": float(q),
            "q_pilot": float(mean(fit)),
            "eta": float(b.eta),
            "alternative": int(q > b.t),
            "predicted_gain": float(pred),
            "gain": float(gain),
            "oracle_gain": float(limit),
            "pilot_replace": "|".join(map(str, sorted(learned.replace))),
            "oracle_replace": "|".join(map(str, sorted(oracle.replace))),
            "oracle_certificate": int(value(test, oracle)[0] > cap),
            "learned_certificate": int(value(test, learned)[0] > cap),
            "smaller_cap_bound": float(cap),
        }
        for arm, rule in (("fast", fast), ("conditional", learned)):
            official = case["plans"][bi][arm]
            if sorted(rule.replace) != official["replace"]:
                raise ValueError("wrong continuation set")
            exact, expected = value(test, rule)
            if q <= b.t and exact > b.eta:
                raise ValueError("size exceeded")
            logs = [z for z in case["runs"] if z["boundary"] == bi and z["method"] == arm]
            item = prices(phase, logs, official["fit"], cpu, wall, units, arm)
            item.update(power=float(exact), expected_units=float(expected))
            row.update({arm + "_" + k: v for k, v in item.items()})
        for opponent in SPEC["methods"]:
            row[opponent + "_power"] = float(power(test, b, fitted[opponent]["policy"]))
        old = baseline.control_points(test, b, {"rule": "complete"})
        row["complete_expected_units"] = float(old)
        if row["complete_power"] != row["fast_power"] or old < value(test, fast)[1]:
            raise ValueError("complete test not accelerated")
        yield row


def reduce_panel(phase, b, rows):
    alt = [r for r in rows if r["alternative"]]
    null = [r for r in rows if not r["alternative"]]
    paired = baseline.interval(alt, phase, b)
    all_tasks = baseline.interval(rows, phase, b)
    pred = [r for r in alt if r["predicted_gain"] > 0]
    results = {
        "suite": phase,
        "t": float(b.t),
        "n": b.n,
        "eta": float(b.eta),
        "contrasts": len(alt),
        "clusters": len({r["task"] for r in alt}),
        "nulls": len(null),
        "max_null_rejection": max((r["conditional_power"] for r in null), default=None),
        "all_rejections": sum(r["conditional_rejections"] for r in rows),
        "all_fast_rejections": sum(r["fast_rejections"] for r in rows),
        "all_trials": len(rows) * SPEC["paired_streams"],
        "max_feasible_gains": sum(r["oracle_gain"] > 0 for r in alt),
        "forecast_positive": len(pred),
        "positive": sum(r["gain"] > 0 for r in pred),
        "neutral": sum(r["gain"] == 0 for r in pred),
        "negative": sum(r["gain"] < 0 for r in pred),
        "missed": sum(r["oracle_gain"] > 0 and r["predicted_gain"] == 0 for r in alt),
        "oracle_certificates": sum(r["oracle_certificate"] for r in alt),
        "learned_certificates": sum(r["learned_certificate"] for r in alt),
        "gain": paired([r["gain"] for r in alt]),
        "oracle_gain": paired([r["oracle_gain"] for r in alt]),
        "power": {
            arm: paired([r[arm + "_power"] for r in alt])
            for arm in (*trials.ARMS, *SPEC["methods"])
        },
        "versus": {
            other: paired([r["conditional_power"] - r[other + "_power"] for r in alt])
            for other in ("screen", "calibrated", "ternary")
        },
        "costs": {},
        "fast_saves": all_tasks(
            [r["complete_expected_units"] - r["fast_expected_units"] for r in rows]
        ),
    }
    for k in (
        "expected_units",
        "observed_units",
        "controller_s",
        "controller_elapsed_s",
        "device_s",
        "elapsed_s",
        "total_s",
        "single_s",
        "single_elapsed_s",
        "amortized_s",
        "pilot_s",
        "pilot_units",
    ):
        results["costs"][k] = {
            name: all_tasks([r[name + "_" + k] for r in rows]) for name in trials.ARMS
        }
        results["costs"][k]["delta"] = all_tasks(
            [r["conditional_" + k] - r["fast_" + k] for r in rows]
        )
    for k in ("screens", "replacements", "extensions", "early_rejections"):
        results[k] = sum(r["conditional_" + k] for r in rows)
    return results


def main():
    panel = trials.verify()
    rows = [r for args in baseline.inputs() for r in rowdata(panel, *args)]
    outputs = []
    for phase in ("live", "archive"):
        for b in trials.BANDS:
            subset = [r for r in rows if r["suite"] == phase and r["n"] == b.n]
            obj = reduce_panel(phase, b, subset)
            print(
                phase,
                b.n,
                obj["contrasts"],
                obj["forecast_positive"],
                obj["positive"],
                obj["negative"],
                obj["gain"],
                flush=True,
            )
            outputs.append(obj)
    atomic(RESULTS / "terminal.csv", csv_bytes(rows))
    atomic(
        RESULTS / "terminal.json", (json.dumps(outputs, indent=2, allow_nan=False) + "\n").encode()
    )


if __name__ == "__main__":
    main()
