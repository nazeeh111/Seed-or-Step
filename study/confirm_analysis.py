"""Exact forecasts and post-decision population power in the final cohort."""

import json
from fractions import Fraction as F

import numpy as np

from seedstep.terminal import Rule, history
from seedstep.terminal.fallback import Fallback, complete

from . import confirm_fit as cf
from . import confirm_trials as trials
from . import deadline
from . import spare_live as live
from .common import RESULTS, atomic, seed
from .confirm_data import NAMES, SPEC
from .history_fit import collapse
from .score import csv_bytes
from .spare_analysis import control_points
from .terminal_analysis import value

PRICE = F(SPEC["price"])


def exact(table, b, rule):
    kind = rule["kind"]
    if kind == "history":
        pol = rule["raw"]
        return history.evaluated(
            history.space(pol["budget"]), pol["coins"], F(pol["factor"]), collapse(table)
        )[:2]
    joint = deadline.law(table)
    if kind == "ternary":
        return deadline.power(joint, b, rule["raw"]), control_points(joint, b, rule["raw"])
    if kind == "terminal":
        return value(joint, Rule(b.n, b.t, b.r, frozenset(rule["replace"])))
    if kind in ("fast", "fallback"):
        return Fallback(b.n, b.t, b.r, frozenset(rule["replace"])).expectation(table)
    raise ValueError(kind)


def costs(records, b, pilot, method):
    n = len(records)
    if n != SPEC["streams"] or {r["stream"] for r in records} != set(range(n)):
        raise ValueError("missing paired streams")
    scale = 1e-9 / n
    events = [z for r in records for z in r["actions"]]
    cpu = sum(z[-2] for z in events) * scale
    elapsed = sum(z[-1] for z in events) * scale
    control = sum(r["controller"][0] for r in records) * scale
    latency = sum(r["controller"][1] for r in records) * scale
    fit, clock = np.asarray(pilot["plans"][cf.BANDS.index(b)][method]["clock"]) * 1e-9
    pt = pw = pilot_units = 0
    if method not in ("fast", "low"):
        pilot_units = 2 * len(pilot["observations"])
        pt = sum(x[2] + x[4] for x in pilot["observations"]) * 1e-9
        pw = sum(x[3] + x[5] for x in pilot["observations"]) * 1e-9
    return {
        "trials": n,
        "hits": sum(r["reject"] for r in records),
        "screens": sum(x[0] == "screen" for x in events),
        "extensions": sum(x[0] == "extend" for x in events),
        "starts": sum(x[0] != "extend" for x in events),
        "exhausted": sum(r["units"] >= 2 * b.n for r in records),
        "units": sum(r["units"] for r in records) / n,
        "pilot_units": pilot_units,
        "device_s": cpu,
        "controller_s": control,
        "controller_wall_s": latency,
        "total_s": cpu + control,
        "elapsed_s": elapsed + latency,
        "fit_s": fit,
        "pilot_s": pt,
        "single_s": cpu + control + pt + fit,
        "single_elapsed_s": elapsed + latency + pw + clock,
        "amortized_s": cpu + control + (pt + fit) / n,
    }


def entries(task, pilot, records, census):
    train = live.matrix(pilot["observations"], pilot["nv"])
    test = live.matrix(census, pilot["nv"])
    joint = deadline.law(test)
    q = deadline.mean(joint)
    train_q = deadline.mean(deadline.law(train))
    # Conditional miss mass minus conditional hit mass in each bin.
    distance = (
        sum(max(0, c) for c in deadline.contributions(joint)) / (q * (1 - q)) if 0 < q < 1 else 0
    )
    for i, b in enumerate(cf.BANDS):
        p0, w0 = complete(q, b.n, b.t, b.r)
        pfit, wfit = complete(train_q, b.n, b.t, b.r)
        ceiling = max(F(0), b.r * q ** (b.n - 1) * (1 - q) * (q - b.t) * distance)
        oracle = Fallback.fit(b.n, b.t, b.eta, test)
        if oracle.expectation(test)[0] != p0 + ceiling:
            raise ArithmeticError("total variation envelope mismatch")
        op = Fallback.fit(b.n, b.t, b.eta, test, price=PRICE)
        pf, wf = op.expectation(test)
        cohort = "aeon" if task in SPEC["aeon"] else "arff"
        for m in cf.methods(b):
            rule = pilot["plans"][i][m]["rule"]
            p, w = exact(test, b, rule)
            pred, train_work = exact(train, b, rule)
            if not 0 <= p <= 1 or w > 2 * b.n + 1 or (q <= b.t and p > b.eta):
                raise ArithmeticError("invalid resource or rejection calculation")
            if q > b.t and m in ("low", "learned", "priced", "terminal") and p > p0 + ceiling:
                raise ArithmeticError("stronger than the stated family envelope")
            run = costs(
                [z for z in records if z["boundary"] == i and z["method"] == m], b, pilot, m
            )
            util = p - p0 - PRICE * (w - w0)
            yield {
                "task": task,
                "collection": cohort,
                "n": b.n,
                "t": float(b.t),
                "eta": float(b.eta),
                "method": m,
                "action": rule["kind"],
                "bins": "|".join(map(str, rule.get("replace", []))),
                "q_fit": float(train_q),
                "q": float(q),
                "tv": float(distance),
                "tie_mass": float(deadline.marginal(joint)[1]),
                "alternative": int(q > b.t),
                "power": float(p),
                "gain": float(p - p0),
                "predicted_gain": float(pred - pfit),
                "oracle_gain": float(ceiling),
                "oracle_net": float(pf - p0 - PRICE * (wf - w0)),
                "expected_units": float(w),
                "extra_units": float(w - w0),
                "net": float(util),
                "net_with_pilot": float(util - PRICE * run["pilot_units"]),
                "forecast_net": float(pred - pfit - PRICE * (train_work - wfit)),
                **run,
            }


def paired(values, idx):
    v = np.asarray(values)
    if not len(v):
        return None
    samples = v[idx].mean(axis=1)
    sl, l, h, sh = np.quantile(samples, [0.0125, 0.025, 0.975, 0.9875])
    return {"mean": float(v.mean()), "lo": l, "hi": h, "adjusted_lo": sl, "adjusted_hi": sh}


def summarize(b, rows):
    by = {(r["method"], r["task"]): r for r in rows if r["n"] == b.n}
    alt = [k for k in NAMES if by["fast", k]["alternative"]]
    null = [k for k in NAMES if k not in alt]
    rng = np.random.default_rng(seed(SPEC["seed"], b.n, "final-bootstrap"))

    def indices(items):
        return rng.integers(0, len(items), (SPEC["resamples"], len(items))) if items else None

    select, all_idx = indices(alt), indices(NAMES)
    out = {
        "t": float(b.t),
        "n": b.n,
        "eta": float(b.eta),
        "alt": len(alt),
        "null": len(null),
        "methods": {},
        "comparisons": {},
    }
    for m in cf.methods(b):
        d = [by[m, k] for k in alt]
        pred = [r for r in d if r["predicted_gain"] > 0]
        info = {
            "max_null": max((by[m, k]["power"] for k in null), default=None),
            "predicted_positive": len(pred),
            "positive_on_forecast": sum(r["gain"] > 0 for r in pred),
            "zero_on_forecast": sum(r["gain"] == 0 for r in pred),
            "negative_on_forecast": sum(r["gain"] < 0 for r in pred),
            "missed": sum(r["predicted_gain"] <= 0 and r["oracle_gain"] > 0 for r in d),
            "positive": sum(r["gain"] > 0 for r in d),
            "negative": sum(r["gain"] < 0 for r in d),
            "live_rejections": sum(r["hits"] for r in d),
            "live_false": sum(by[m, k]["hits"] for k in null),
            "live_exhausted": sum(by[m, k]["exhausted"] for k in NAMES),
        }
        for field in (
            "power",
            "gain",
            "oracle_gain",
            "net",
            "net_with_pilot",
            "oracle_net",
            "extra_units",
        ):
            info[field] = paired([r[field] for r in d], select)
        for field in (
            "expected_units",
            "units",
            "total_s",
            "elapsed_s",
            "device_s",
            "controller_s",
            "single_s",
            "single_elapsed_s",
            "amortized_s",
            "pilot_units",
            "fit_s",
            "pilot_s",
        ):
            info[field] = paired([by[m, k][field] for k in NAMES], all_idx)
        for group in ("aeon", "arff"):
            gains = [r["gain"] for r in d if r["collection"] == group]
            info[group] = {"n": len(gains), "mean": sum(gains) / len(gains) if gains else None}
        out["methods"][m] = info
        if m != "learned":
            out["comparisons"]["learned-" + m] = {
                metric: paired([by["learned", k][metric] - by[m, k][metric] for k in cases], idx)
                for metric, cases, idx in (
                    ("power", alt, select),
                    ("net", alt, select),
                    ("total_s", NAMES, all_idx),
                    ("single_s", NAMES, all_idx),
                    ("elapsed_s", NAMES, all_idx),
                )
            }
    return out


def main():
    fit, streams, truth = trials.audit()
    rows = [r for k in NAMES for r in entries(k, fit[k], streams[k], truth[k])]
    stats = [summarize(b, rows) for b in cf.BANDS]
    gains = [z["methods"]["learned"]["gain"] for z in stats]
    passed = all(v is not None and v["adjusted_lo"] > 0 for v in gains)
    atomic(RESULTS / "confirmation.csv", csv_bytes(rows))
    atomic(
        RESULTS / "confirmation.json",
        (
            json.dumps({"gain_supported": bool(passed), "panels": stats}, indent=2, allow_nan=False)
            + "\n"
        ).encode(),
    )
    print("transfer", passed, gains)


if __name__ == "__main__":
    main()
