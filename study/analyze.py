"""Paired, whole-question uncertainty and cost accounting from raw reductions."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from .benchmark import SUITES
from .common import DATA, RESULTS, SPEC, atomic, seed
from .score import csv_bytes
from .tune import lineup

METRICS = (
    "correct",
    "false",
    "coverage",
    "resolved",
    "exhausted",
    "charged",
    "actual",
    "elapsed",
    "device",
    "controller_cpu",
    "controller_elapsed",
    "total",
    "starts",
    "extends",
    "switches",
    "early25",
    "early50",
    "early75",
    "mixed",
    "skips",
    "partial",
    "conflict",
    "tie_rate",
    "runner_elapsed",
    "n_claimed",
    "wrong_claims",
)
COSTS = (
    "clock_charged",
    "cpu_charged",
    "switch_surcharge",
    "start_surcharge",
    "fast_path",
    "relative_total",
    "before_exhaustion",
    "correct_at_cap",
    "failed_exhaustion",
    "joint_deadline",
    "joint_deadline75",
    "start_deadline",
    "switch_deadline",
)
ALL = METRICS + COSTS


def read(suite):
    with gzip.open(RESULTS / (suite + ".csv.gz"), "rt") as source:
        rows = list(csv.DictReader(source))
    return rows


def key(row):
    return row["task"], int(row["rep"])


def weights(names, suite, stream="benchmark"):
    """Shared resample weights for all policies and contrasts within the panel."""
    groups = defaultdict(list)
    for idx, (task, _) in enumerate(names):
        groups[task if suite == "synthetic" else "all"].append(idx)
    n = SPEC["bootstrap_repetitions"]
    gen = np.random.default_rng(seed("bootstrap", SPEC["bootstrap_seed"], suite, stream))
    w = np.zeros((n, len(names)))
    for ids in groups.values():
        w[:, ids] = gen.multinomial(len(ids), [1 / len(ids)] * len(ids), size=n)
    return w / len(names)


def adjust(rows, suite):
    reference = {key(r): r for r in rows if r["method"] == "fixed"}
    bypass = {}
    if suite == "live":
        for r in json.loads(gzip.decompress((RESULTS / "raw/bypass.json.gz").read_bytes())):
            x = np.array(r["times"])
            bypass[r["key"][1]] = np.cumsum(x[:, 2]) / 1e9
    for r in rows:
        b = reference[key(r)]
        failure = int(r["correct"]) == 0
        total = float(r["total"])
        budget = int(r["budget"])
        r["clock_charged"] = max(float(b["elapsed"]) * failure, float(r["elapsed"]))
        r["cpu_charged"] = max(float(b["total"]) * failure, total)
        # Accounting stress tests only. Hold actions fixed for each counterfactual.
        r["switch_surcharge"] = int(r["actual"]) + 0.25 * int(r["switches"])
        r["start_surcharge"] = int(r["actual"]) + int(r["starts"])
        r["relative_total"] = total / float(b["total"])
        r["fast_path"] = total
        if suite == "live" and r["method"] in ("fixed", "group", "race", "mixture"):
            n = int(r["extends"])
            r["fast_path"] = bypass[r["task"]][n - 1] + float(r["controller_cpu"])
        # Additional diagnostics. The controller never sees another method's
        # time, actual hardware speed or the realized budget benchmark.
        ok = int(r["correct"])
        end = int(r["exhausted"])
        r["before_exhaustion"] = ok * (1 - end)
        r["correct_at_cap"] = ok * end
        r["failed_exhaustion"] = (1 - ok) * end
        r["start_deadline"] = ok * int(r["start_surcharge"] <= budget)
        r["switch_deadline"] = ok * int(r["switch_surcharge"] <= budget)
        if suite == "synthetic":
            direct, used = budget, int(r["actual"])
        elif suite == "zoo":
            direct, used = float(b["total"]), r["fast_path"]
        else:
            direct = bypass[r["task"]][-1] + float(b["controller_cpu"])
            used = r["fast_path"]
        r["joint_deadline"] = ok * int(used <= direct)
        r["joint_deadline75"] = ok * int(used <= 0.75 * direct)
        if int(r["actual"]) > budget or int(r["charged"]) > budget:
            raise ArithmeticError("overdraft")


def array(rows, suite, methods):
    adjust(rows, suite)
    d = defaultdict(dict)
    for r in rows:
        tag = key(r)
        if r["method"] in d[tag]:
            raise ValueError("duplicate method")
        d[tag][r["method"]] = [float(r[m]) for m in ALL]
    ids = sorted(d)
    if any(set(d[k]) != set(methods) for k in ids):
        raise ValueError("unpaired questions")
    raw = np.asarray([[d[k][m] for m in methods] for k in ids])
    if suite == "zoo":
        games = sorted({task for task, _ in ids})
        if len(games) != 57 or len(ids) != 57 * 12:
            raise ValueError("incomplete replay")
        # Each game enters once regardless of the number of replay streams.
        return [(g, 0) for g in games], raw.reshape(57, 12, len(methods), -1).mean(axis=1), raw
    expected = {"synthetic": 960, "live": 24}[suite]
    if len(ids) != expected:
        raise ValueError("incomplete workload panel")
    return ids, raw, raw


def interval(boot, alpha=0.05):
    return [float(x) for x in np.quantile(boot, [alpha / 2, 1 - alpha / 2])]


def paired_row(suite, name, metric, n, delta, draw):
    lo, hi = interval(draw)
    # Family of four controls over two held-out panels.
    slo, shi = interval(draw, 0.05 / 8)
    return {
        "suite": suite,
        "contrast": name,
        "metric": metric,
        "clusters": n,
        "difference": float(delta),
        "lo": lo,
        "hi": hi,
        "simultaneous_lo": slo,
        "simultaneous_hi": shi,
    }


def analyze_panel(suite):
    methods = [m.name for m in lineup()]
    rows = read(suite)
    ids, clusters, raw = array(rows, suite, methods)
    n = len(ids)
    w = weights(ids, suite)
    boot = (w @ clusters.reshape(n, -1)).reshape(len(w), len(methods), -1)
    means = clusters.mean(axis=0)
    summary = []
    paired = []
    finite = methods.index("finite")
    for j, m in enumerate(methods):
        d = dict(zip(ALL, map(float, means[j])))
        d.update({"suite": suite, "method": m, "clusters": n, "runs": len(raw)})
        for k in ("correct", "false", "coverage", "charged", "elapsed", "total", "actual"):
            col = ALL.index(k)
            lo, hi = interval(boot[:, j, col])
            d[k + "_lo"], d[k + "_hi"] = lo, hi
            d[k + "_median"] = float(np.median(raw[:, j, col]))
        d["cost_per_correct"] = d["total"] / d["correct"] if d["correct"] > 0 else None
        d["zero_error_upper"] = (1 - 0.05 ** (1 / n)) if d["false"] == 0 else None
        for k in ("correct", "false", "resolved", "exhausted", "coverage"):
            d[k + "_count"] = round(raw[:, j, ALL.index(k)].sum())
        summary.append(d)
        if m != "finite":
            for k in ALL:
                col = ALL.index(k)
                paired.append(
                    paired_row(
                        suite,
                        "finite-" + m,
                        k,
                        n,
                        means[finite, col] - means[j, col],
                        boot[:, finite, col] - boot[:, j, col],
                    )
                )
    # Contrast selective purchasing and stopping with the same inference engine.
    for name, terms in {
        "selection_late": {"finite_end": 1, "full_end": -1},
        "selection_early": {"finite": 1, "matched": -1},
        "stopping_full": {"matched": 1, "full_end": -1},
        "stopping_selective": {"finite": 1, "finite_end": -1},
        "interaction": {"finite": 1, "matched": -1, "finite_end": -1, "full_end": 1},
    }.items():
        coefs = np.array([terms.get(m, 0) for m in methods])
        for k in (
            "correct",
            "actual",
            "charged",
            "total",
            "elapsed",
            "device",
            "extends",
            "starts",
            "controller_cpu",
        ):
            col = ALL.index(k)
            paired.append(
                paired_row(suite, name, k, n, means[:, col] @ coefs, boot[:, :, col] @ coefs)
            )
    sub = []
    if suite == "synthetic":
        for family in sorted({task for task, _ in ids}):
            take = [idx for idx, (task, _) in enumerate(ids) if task == family]
            for j, m in enumerate(methods):
                sub.append(
                    {
                        "family": family,
                        "method": m,
                        "n": len(take),
                        **dict(zip(ALL, map(float, clusters[take, j, :].mean(axis=0)))),
                    }
                )
    return summary, paired, sub


def measured_transfer():
    with (RESULTS / "transfer.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summary = []
    for suite in ("live", "zoo"):
        relevant = [r for r in rows if r["suite"] == suite]
        names = sorted({r["task"] for r in relevant})
        cols = [
            "predicted",
            "observed",
            "predicted_long",
            "observed_long",
            "with_calibration",
            "equal_calibration",
            "minus_stationary",
            "minus_variance",
            "positive",
            "negative",
            "predicted_positive",
            "test_rate_1",
            "test_rate_3",
            "test_rate_7",
            "test_rate_15",
            "pred_rate_1",
            "pred_rate_3",
            "pred_rate_7",
            "pred_rate_15",
        ]
        for r in relevant:
            # Under the fixed full rule, expected log value is linear in
            # the number of paid pairs. Charge both for the same pilot here.
            r["equal_calibration"] = (
                float(r["with_calibration"]) + float(r["long_full"]) * int(r["n_fit"]) / 64
            )
            r["positive"] = float(r["observed"]) > 1e-9
            r["negative"] = float(r["observed"]) < -1e-9
            r["predicted_positive"] = float(r["predicted"]) > 1e-9
            for other in ("stationary", "variance"):
                r["minus_" + other] = float(r["long_finite"]) - float(r["long_" + other])
        w = weights([(name, 0) for name in names], suite, "transfer")
        for field in cols:
            measures = np.array(
                [
                    np.mean([float(r[field]) for r in relevant if r["task"] == name])
                    for name in names
                ]
            )
            low, high = interval(w @ measures)
            summary.append(
                {
                    "suite": suite,
                    "field": field,
                    "clusters": len(names),
                    "comparisons": len(relevant),
                    "mean": float(measures.mean()),
                    "lo": low,
                    "hi": high,
                }
            )
    return summary


def main():
    summary, paired, stress = [], [], []
    for panel in SUITES:
        a, b, c = analyze_panel(panel)
        summary.extend(a)
        paired.extend(b)
        stress.extend(c)
    for name, table in (
        ("summary", summary),
        ("paired", paired),
        ("stress", stress),
        ("prediction", measured_transfer()),
    ):
        atomic(RESULTS / (name + ".csv"), csv_bytes(table))
    strongest = json.loads((DATA / "selection.json").read_text())["strongest_full"]
    controls = {"fixed", strongest, "stationary", "variance"}
    verdict = {"contrasts": []}
    for row in paired:
        if (
            row["suite"] == "synthetic"
            or row["metric"] != "correct"
            or row["contrast"] not in {"finite-" + m for m in controls}
        ):
            continue
        costs = next(
            r
            for r in paired
            if r["suite"] == row["suite"]
            and r["contrast"] == row["contrast"]
            and r["metric"] == "charged"
        )
        gate = next(r for r in summary if r["suite"] == row["suite"] and r["method"] == "finite")
        passed = bool(
            row["simultaneous_lo"] > 0
            and costs["difference"] <= 0
            and gate["coverage"] >= 0.95
            and gate["false"] <= 0.05
        )
        verdict["contrasts"].append(
            {
                "suite": row["suite"],
                "contrast": row["contrast"],
                "simultaneous_lower": row["simultaneous_lo"],
                "charged_delta": costs["difference"],
                "passed": passed,
            }
        )
    if len(verdict["contrasts"]) != 8:
        raise RuntimeError("missing registered comparison")
    verdict["supports_broad_gain"] = all(r["passed"] for r in verdict["contrasts"])
    atomic(RESULTS / "verdict.json", (json.dumps(verdict, indent=2) + "\n").encode())
    print("Positive headline supported?", verdict["supports_broad_gain"])


if __name__ == "__main__":
    main()
