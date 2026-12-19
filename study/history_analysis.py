"""Pair full-history controls across caps. Compute exact power and instrumented prices."""

import json
from fractions import Fraction as F
from math import isqrt

from seedstep.terminal import Rule, history
from seedstep.terminal.fallback import complete

from . import history_fit as hf
from . import history_trials as ht
from . import spare_analysis as supplement
from . import spare_archive as archive
from .common import RESULTS, atomic
from .deadline import law, mean, power
from .pruning import expected as pruned
from .score import csv_bytes
from .terminal_analysis import value

B = hf.BAND


def root_interval(z, precision=10**20):
    k = isqrt(z.numerator * precision**2 // z.denominator)
    return F(k, precision), F(k + 1, precision)


def perfect(q, t, n, r, cap):
    """A rational enclosure of the formula, independent of the solver."""
    if not F(1, 2) <= q < 1 or not 0 < t < q or t * q > F(1, 4) or t * q < (1 - t) ** 2 / 4:
        raise ValueError("outside the two-formula region")
    if cap == 2 * n:
        p = q**n * (1 + 4 * r * t * (1 - t) * (1 - q))
        return p, p
    if cap != 2 * n + 1:
        raise ValueError("unknown cap")
    return tuple(q**n * (1 + r * (1 - t) * (1 - q) / (1 - a)) for a in root_interval(t * q))


def benchmarks(trained, mapping):
    rows = []
    for name, counts in hf.FIXTURES.items():
        q = F(counts[1] + counts[3], sum(counts))
        complete_power = complete(q, B.n, B.t, B.r)[0]
        for cap in (8, 9):
            for reserve in (True, False):
                k = mapping["test", name, cap, reserve]
                policy = trained[k]["rule"]
                lower, upper = F(policy["lower"]), F(policy["upper"])
                check = None
                if name in ("perfect", "reversed"):
                    check = perfect(q, B.t, B.n, B.r, cap)
                if name == "independent":
                    check = (complete_power, complete_power)
                if check and (lower > check[1] or upper < check[0]):
                    raise ArithmeticError("incompatible power interval")
                if name == "earlier" and cap == 9 and upper < F(507, 12500):
                    raise ArithmeticError("incompatible with feasible fallback")
                rows.append(
                    {
                        "case": name,
                        "budget": cap,
                        "reserve": reserve,
                        "n_states": len(policy["coins"]),
                        "lower": float(lower),
                        "upper": float(upper),
                        "gap": float(upper - lower),
                        "tighter_lower": float(max(lower, complete_power)),
                        "complete": float(complete_power),
                        "exact": float(check[0]) if check else None,
                        "proof_interval": list(map(str, check)) if check else None,
                    }
                )
    shifted = []
    for cap in (8, 9):
        policy = trained[mapping["test", "perfect", cap, True]]["rule"]
        for rate in [F(0), F(1, 20), F(1, 4), F(1, 2), F(1)]:
            joint = [45 * (1 - rate), 55 * rate, 45 * rate, 55 * (1 - rate)]
            p, w, starts, finishes = history.evaluated(
                history.space(cap), policy["coins"], F(policy["factor"]), joint
            )
            shifted.append(
                {
                    "budget": cap,
                    "flip_rate": float(rate),
                    "power": float(p),
                    "work": float(w),
                    "starts": float(starts),
                    "completions": float(finishes),
                }
            )
    return rows, shifted


def operating(phase, logs):
    n = len(logs)
    if n != ht.REPEAT or {r["stream"] for r in logs} != set(range(n)):
        raise ValueError("dropped trial")
    mult = 1e-9 / n
    events = [z for r in logs for z in r["observations"]]
    ctl = mult * sum(r["controller"][0] for r in logs)
    wall = mult * sum(r["controller"][1] for r in logs)
    if phase == "live":
        train = mult * sum(z[5] for z in events)
        duration = mult * sum(z[6] for z in events)
    else:
        train = duration = sum(z[2][1] for z in events) / n
    return {
        "units": sum(r["units"] for r in logs) / n,
        "charged_if_no_rejection": sum(r["units"] if r["reject"] else r["budget"] for r in logs)
        / n,
        "rejections": sum(r["reject"] for r in logs),
        "exhaustions": sum(r["units"] + 1 >= r["budget"] for r in logs),
        "controller_s": ctl,
        "controller_wall_s": wall,
        "device_s": train,
        "total_s": train + ctl,
        "elapsed_s": duration + wall,
    }


def evaluate(
    trained, book, mapping, phase, task, i, fit, truth, plans, records, cpu, wall, pilot_units
):
    name = task if phase == "live" else archive.case_id(task, i)
    test = law(truth)
    q = mean(test)
    pilot = history.law(hf.collapse(fit, 1))
    qfit = pilot[1] + pilot[3]
    p0, w0 = complete(q, B.n, B.t, B.r)
    pfit = complete(qfit, B.n, B.t, B.r)[0]
    learned = Rule.fit(B.n, B.t, B.eta, fit)
    p1 = value(test, learned)[0]
    p2 = power(test, B, plans[1]["ternary"]["policy"])
    row = {
        "suite": phase,
        "task": task,
        "pair": i,
        "q": float(q),
        "fit": float(qfit),
        "alternative": int(q > B.t),
        "fast": float(p0),
        "terminal": float(p1),
        "ternary": float(p2),
        "fast_expected": float(w0),
        "pilot_s": cpu,
        "pilot_units": pilot_units,
    }
    for cap in (8, 9):
        k = mapping[phase, name, cap, True]
        tag = f"b{cap}_"
        if k is None:
            if qfit > B.t:
                raise ValueError("incorrect fallback")
            p, w, lower, ceiling = p0, w0, pfit, None
            cost = delay = 0
        else:
            obj = trained[k]
            pol = obj["rule"]
            p, w, _, _ = history.evaluated(
                history.space(cap), pol["coins"], F(pol["factor"]), hf.collapse(truth)
            )
            lower, ceiling = F(pol["lower"]), F(pol["upper"])
            cost, delay = [v * 1e-9 for v in obj["clock"]]
        if q <= B.t and p > B.eta:
            raise ArithmeticError("history size above level")
        if k is None:
            early = w
        else:
            alt_power, early = pruned(pol, hf.collapse(truth))
            if alt_power != p or early > w:
                raise ArithmeticError("pruning changed decision")
        items = {
            "fitted": int(k is not None),
            "power": float(p),
            "gain": float(p - p0),
            "expected": float(w),
            "pruned": float(early),
            "predicted_gain": float(lower - pfit),
            "fit_lower": float(lower),
            "fit_upper": float(ceiling) if ceiling is not None else "",
            "fit_gap": float(ceiling - lower) if ceiling is not None else "",
            "planning_s": cost,
            "plan_wall_s": delay,
            "guard_power": float(p if lower > pfit else p0),
        }
        pairs = book[phase][name]
        for method in ("history", "fast"):
            subset = [z for z in pairs if z["method"] == method and z["budget"] == cap]
            metrics = operating(phase, subset)
            if method == "history":
                metrics.update(
                    single_s=cpu + cost + metrics["total_s"],
                    single_elapsed_s=wall + delay + metrics["elapsed_s"],
                    amortized_s=(cpu + cost) / ht.REPEAT + metrics["total_s"],
                )
            items.update({method + "_" + m: v for m, v in metrics.items()})
        row.update({tag + k: v for k, v in items.items()})
    return row


def summarize(phase, rows):
    part = [r for r in rows if r["suite"] == phase]
    alt = [r for r in part if r["alternative"]]
    null = [r for r in part if not r["alternative"]]
    on_alt = supplement.interval(alt, phase, B)
    overall = supplement.interval(part, phase, B)
    out = {
        "suite": phase,
        "alternatives": len(alt),
        "nulls": len(null),
        "clusters": len({r["task"] for r in alt}),
        "alternatives_solved": sum(r["b9_fitted"] for r in alt),
        "maximum_null": max((max(r["b8_power"], r["b9_power"]) for r in null), default=None),
        "improved_by_spare": sum(r["b9_power"] > r["b8_power"] for r in alt),
        "hurt_by_spare": sum(r["b9_power"] < r["b8_power"] for r in alt),
        "fit_strict_separations": sum(
            r["b9_fit_lower"] > r["b8_fit_upper"] for r in alt if r["b9_fitted"]
        ),
        "mean": {},
        "paired": {},
        "resources": {},
    }
    for k in (
        "fast",
        "terminal",
        "ternary",
        "b8_power",
        "b9_power",
        "b9_guard_power",
        "b9_predicted_gain",
    ):
        out["mean"][k] = on_alt([r[k] for r in alt])
    for other in ("fast", "terminal", "ternary", "b8_power"):
        out["paired"]["history9-" + other] = on_alt([r["b9_power"] - r[other] for r in alt])
    for metric in (
        "b8_expected",
        "b8_pruned",
        "b9_pruned",
        "b9_expected",
        "fast_expected",
        "b9_history_elapsed_s",
        "b9_fast_elapsed_s",
        "b9_history_total_s",
        "b9_fast_total_s",
        "b9_history_single_s",
        "b9_history_single_elapsed_s",
        "b9_history_device_s",
        "b9_fast_device_s",
        "b9_history_controller_s",
        "b9_fast_controller_s",
        "b9_history_amortized_s",
        "b9_planning_s",
        "b9_plan_wall_s",
        "pilot_s",
    ):
        out["resources"][metric] = overall([r[metric] for r in part])
    for key in ("elapsed_s", "total_s", "device_s", "units"):
        out["paired"][key] = overall([r["b9_history_" + key] - r["b9_fast_" + key] for r in part])
    return out


def main():
    trained, book = ht.verify()
    mapping, todo = hf.inventory()
    rows = [evaluate(trained, book, mapping, *args) for args in supplement.inputs()]
    if len(rows) != 130:
        raise ValueError("missing task")
    panels = [summarize(name, rows) for name in ("live", "archive")]
    checks, shift = benchmarks(trained, mapping)
    gaps = [float(F(z["rule"]["upper"]) - F(z["rule"]["lower"])) for z in trained.values()]
    results = {
        "panels": panels,
        "controls": checks,
        "shift": shift,
        "policies": len(todo),
        "max_gap": max(gaps),
        "total_fit_cpu": sum(z["clock"][0] for z in trained.values()) * 1e-9,
    }
    atomic(RESULTS / "history.csv", csv_bytes(rows))
    atomic(
        RESULTS / "history.json", (json.dumps(results, indent=2, allow_nan=False) + "\n").encode()
    )
    for panel in panels:
        print(
            panel["suite"], panel["paired"]["history9-fast"], panel["paired"]["history9-b8_power"]
        )


if __name__ == "__main__":
    main()
