"""Independent budget diagnostics. Keep global remainder and blocked local caps distinct."""

import csv
import gzip
import json
import random
from collections import Counter, defaultdict

import numpy as np

from seedstep.solver import program

from .analyze import interval, key, paired_row, read, weights
from .benchmark import SUITES, stream
from .common import RESULTS, atomic, seed
from .score import csv_bytes
from .theory import evaluate
from .transfer import joint, train
from .tune import lineup
from .worlds import games, live_keys, live_population, zoo_cell


def blocked(record):
    """A global balance fits a full pair but no pending arm can use its own cap."""
    k, n, c, d, _ = record["parameters"]
    if record["method"] != "finite_split":
        raise ValueError("requires the split-budget ledger")
    cap = n * (c + d)
    amount = [0] * k
    for arm, _, y, _ in record["events"]:
        if amount[arm] + c + d > cap:
            raise ValueError("insufficient local reserve before opening")
        amount[arm] += c + d * int(y >= 0)
    result = record["result"]
    if sum(amount) != result["used"] or cap * k != result["budget"]:
        raise ValueError("incorrect cap accounting")
    pending = [i for i, z in enumerate(result["answers"]) if z == "unresolved"]
    if any(cap - amount[i] >= c + d for i in pending):
        raise ValueError("split controller left an affordable question")
    leftover = k * cap - sum(amount)
    if (leftover < c + d) != result["exhausted"]:
        raise ValueError("global exhaustion mismatch")
    return int(bool(pending) and leftover >= c + d)


def caps(suite):
    methods = lineup()
    split = next(m for m in methods if m.name == "finite_split")
    extra = {(r["key"][1], r["key"][2]): blocked(r) for r in stream(suite, split)}
    by = defaultdict(dict)
    for row in read(suite):
        ident = key(row)
        if ident in by[row["method"]]:
            raise ValueError("duplicated decision")
        by[row["method"]][ident] = row
    reference = sorted(extra)
    if any(sorted(by[m.name]) != reference for m in methods):
        raise ValueError("unpaired records")
    names = sorted({(k, 0) for k, _ in reference}) if suite == "zoo" else reference
    sample = weights(names, suite)
    rows, curves, arrays = [], [], {}
    for m in methods:
        z = [by[m.name][k] for k in reference]
        cap = int(z[0]["budget"])
        if cap % 64 or any(int(r["budget"]) != cap for r in z):
            raise ValueError("unmatched deadline")
        ok = np.array([int(r["correct"]) for r in z])
        end = np.array([int(r["exhausted"]) for r in z])
        local = np.array([extra[k] if m.name == split.name else 0 for k in reference])
        if np.any((local == 1) & ((ok == 1) | (end == 1))):
            raise ValueError("a blocked unresolved question was already classified")
        spent = np.array([int(r["actual"]) for r in z])
        charged = np.array([int(r["charged"]) for r in z])
        if not np.array_equal(charged, np.where(ok, spent, cap)):
            raise ValueError("failed run omitted from charge")
        failure = (1 - ok) * end
        metrics = {
            "correct": ok,
            "correct_with_reserve": ok * (1 - end),
            "success_global_exhaustion": ok * end,
            "failure_global_exhaustion": failure,
            "additional_local_block": local,
            "failure_under_caps": failure + local,
            "other_failure": 1 - ok - failure - local,
        }
        arrays[m.name] = {
            label: data.reshape(len(names), -1).mean(axis=1) for label, data in metrics.items()
        }
        common = {"suite": suite, "method": m.name, "runs": len(z)}
        cpu = sum(float(r["total"]) for r in z)
        rows.append(
            {
                **common,
                **{tag: int(x.sum()) for tag, x in metrics.items()},
                "actual_units": int(spent.sum()),
                "charged_units": int(charged.sum()),
                "success_per_1000_units": 1000 * ok.sum() / spent.sum(),
                "success_per_1000_charged": 1000 * ok.sum() / charged.sum(),
                "success_per_total_second": ok.sum() / cpu,
            }
        )
        # Read a curve at the original cap. No earlier point is credited
        # using a subsequently resolved or partially declared question.
        for j in range(65):
            units = j * (cap // 64)
            hit = int(ok[spent <= units].sum())
            curves.append({**common, "fraction": j / 64, "units": units, "correct": hit})
            if j in (16, 32, 48):
                field = {16: "early25", 32: "early50", 48: "early75"}[j]
                if hit != sum(int(r[field]) for r in z):
                    raise ValueError("inconsistent earlier success")
    paired = []
    for name, arm in arrays.items():
        if name == "finite":
            continue
        for metric, data in arm.items():
            diff = arrays["finite"][metric] - data
            paired.append(
                paired_row(suite, "finite-" + name, metric, len(names), diff.mean(), sample @ diff)
            )
    return rows, curves, paired


def pilot_composition(pairs):
    counts = Counter((x, y) for x, y, *_ in pairs)
    screens = Counter(x for x, _, *_ in pairs)
    endpoints = Counter(y for _, y, *_ in pairs)
    indep = all(
        counts[x, y] * len(pairs) == screens[x] * endpoints[y] for x in screens for y in endpoints
    )
    return int(len(screens) == 1), int(indep)


def pilots():
    """Cost each distinct training run once, holding every fitted rule fixed."""
    with (RESULTS / "transfer.csv").open() as f:
        original = {(r["suite"], r["task"], int(r["arm"])): r for r in csv.DictReader(f)}
    out = []
    for suite, tasks in (("zoo", games()), ("live", [x[1] for x in live_keys()])):
        for task in tasks:
            for i in range(2 if suite == "zoo" else 1):
                old = original[suite, task, i]
                if suite == "zoo":
                    fit = [zoo_cell(task, i, a, b) for a in (1, 2) for b in (1, 2)]
                    held = [zoo_cell(task, i, a, b) for a in (3, 4, 5) for b in (3, 4, 5)]
                    unique = 2
                else:
                    roster = live_population(task)
                    fit, held = roster[:32], roster[32:]
                    unique = 32
                constant, independent = pilot_composition(fit)
                asymmetric = float(old["with_calibration"])
                full = float(old["long_full"])
                if unique < len(fit):
                    law, t, flip = train(fit)
                    _, plans = program(law, t, 1, 7, 64 * 8)
                    test = joint(held, 0)
                    test = test.reflected() if flip else test

                    def after(cost, test=test, t=t, plans=plans, full=full):
                        return evaluate(test, t, plans[: (64 - cost) * 8 + 1], 1, 7) - full

                    if abs(after(len(fit)) - asymmetric) > 1e-11:
                        raise ArithmeticError("original pilot charge not reproduced")
                    asymmetric = after(unique)
                out.append(
                    {
                        "suite": suite,
                        "task": task,
                        "arm": i,
                        "constant_screen": constant,
                        "empirical_independence": independent,
                        "short_predicted": int(float(old["predicted"]) > 1e-9),
                        "short_positive": int(float(old["observed"]) > 1e-9),
                        "cartesian_fit_rows": len(fit),
                        "distinct_pair_equivalents": unique,
                        "unique_asymmetric": asymmetric,
                        "unique_matched": asymmetric + full * unique / 64,
                    }
                )
    if len(out) != len(original):
        raise ValueError("missing pilot diagnostics")
    summary = []
    for suite in ("zoo", "live"):
        group = [r for r in out if r["suite"] == suite]
        names = sorted({r["task"] for r in group})
        sample = weights([(k, 0) for k in names], suite, "transfer")
        row = {
            "suite": suite,
            "comparisons": len(group),
            "clusters": len(names),
            **{
                m: sum(r[m] for r in group)
                for m in (
                    "constant_screen",
                    "empirical_independence",
                    "short_predicted",
                    "short_positive",
                )
            },
            "positive_constant": sum(r["constant_screen"] * r["short_positive"] for r in group),
        }
        for field in ("unique_asymmetric", "unique_matched"):
            means = np.array([np.mean([r[field] for r in group if r["task"] == k]) for k in names])
            row[field] = means.mean()
            row[field + "_lo"], row[field + "_hi"] = interval(sample @ means)
        summary.append(row)
    return out, summary


def intervention():
    """Compare uninterrupted versus resumed execution in their randomized-order pass."""
    live = read("live")
    fixed = {k["task"]: k for k in live if k["method"] == "fixed"}
    record = {k["task"]: k for k in live if k["method"] == "finite"}
    raw = json.loads(gzip.decompress((RESULTS / "raw/bypass.json.gz").read_bytes()))
    arm = next(m for m in lineup() if m.name == "fixed")
    origins = {r["key"][1]: [z[0] for z in r["origin"]] for r in stream("live", arm)}
    tasks = {}
    for row in raw:
        task = row["key"][1]
        times = row["times"]
        if [z[0] for z in times] != origins[task] or task in tasks or len(times) != 64:
            raise ValueError("unpaired timing rows")
        rng = random.Random(seed("timing", row["key"]))
        for _, first, *clock in times:
            order = [1, 0]
            rng.shuffle(order)
            if order[0] != first or min(clock) < 0:
                raise ValueError("timing order or clock mismatch")
        direct, wall, resumed, resume_wall = np.array(times)[:, 2:].sum(axis=0) * 1e-9
        ctl = float(fixed[task]["controller_cpu"])
        tasks[task] = [
            direct,
            resumed,
            resumed - direct,
            wall,
            resume_wall,
            resume_wall - wall,
            float(record[task]["total"]) - (direct + ctl),
            float(record[task]["total"]) - (resumed + ctl),
            float(record[task]["total"]) - float(fixed[task]["total"]),
        ]
    if len(tasks) != 24:
        raise ValueError("missing timing tasks")
    labels = [
        "direct_cpu",
        "resumed_cpu",
        "resumed_minus_direct_cpu",
        "direct_wall",
        "resumed_wall",
        "resumed_minus_direct_wall",
        "finite_minus_direct_cpu",
        "finite_minus_resumed_cpu",
        "finite_minus_original_fixed_cpu",
    ]
    values = np.array([tasks[k] for k in sorted(tasks)])
    draws = weights([(k, 0) for k in sorted(tasks)], "live", "bypass") @ values
    records = []
    for j, label in enumerate(labels):
        lo, hi = interval(draws[:, j])
        records.append(
            {
                "seconds": label,
                "tasks": len(tasks),
                "mean": values[:, j].mean(),
                "lo": lo,
                "hi": hi,
                "positive": int((values[:, j] > 0).sum()),
            }
        )
    return records


def main():
    budgets, curves, paired = [], [], []
    for suite in SUITES:
        a, b, c = caps(suite)
        budgets.extend(a)
        curves.extend(b)
        paired.extend(c)
        print(suite, next(r for r in a if r["method"] == "finite_split"), flush=True)
    panels, prices = pilots()
    for name, records in [
        ("timing", intervention()),
        ("caps", budgets),
        ("deadlines", curves),
        ("cap-contrasts", paired),
        ("pilot-diagnostics", panels),
        ("pilot-prices", prices),
    ]:
        atomic(RESULTS / (name + ".csv"), csv_bytes(records))
    print(prices)


if __name__ == "__main__":
    main()
