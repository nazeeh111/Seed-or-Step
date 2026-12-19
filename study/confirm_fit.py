"""Freeze the last cohort's plans from the disjoint pilot, without test observations."""

import argparse
import subprocess
from fractions import Fraction as F
from pathlib import Path

from seedstep.terminal import Rule, fallback, history, optimize

from . import confirm_data, deadline, training
from .common import DATA, ROOT, WORK, digest
from .confirm_data import NAMES, SPEC, dataset, recipe
from .history_fit import collapse
from .spare_live import contract, matrix, observe, read, save_new
from .training import library, timed

PILOT = DATA / "confirmation-pilots.json.gz"
CHECKPOINT = WORK / "confirmation"
BANDS = list(deadline.boundaries())


def revision():
    paths = [
        Path(p)
        for p in [
            __file__,
            confirm_data.__file__,
            history.__file__,
            optimize.__file__,
            fallback.__file__,
            Path(fallback.__file__).parent / "__init__.py",
            ROOT / "study/confirmation.json",
            ROOT / "study/history_fit.py",
        ]
    ]
    return {**contract(), **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


def methods(b):
    return [m for m in SPEC["methods"] if m != "history" or b.n == SPEC["history_at_n"]]


def fit(counts, b, method):
    if method == "fast":
        return {"kind": "fast", "replace": []}
    if method == "low":
        return {"kind": "fallback", "replace": [0]}
    if method == "terminal":
        rule = Rule.fit(b.n, b.t, b.eta, counts)
        return {"kind": "terminal", "replace": sorted(rule.replace)}
    if method in ("learned", "priced"):
        price = F(SPEC["price"]) if method == "priced" else F(0)
        rule = fallback.Fallback.fit(b.n, b.t, b.eta, counts, price=price)
        return {"kind": "fallback", "replace": sorted(rule.replace)}
    if method == "ternary":
        return {"kind": "ternary", "raw": deadline.plan(counts, b, "ternary")}
    if method == "history":
        law = collapse(counts, 1)
        if F(law[1] + law[3], sum(law)) <= b.t:
            return {"kind": "fast", "replace": []}
        policy = optimize.solve(law, 2 * b.n + 1, b.t, b.eta)
        return {"kind": "history", "raw": policy}
    raise ValueError("unknown method")


def validate(task, record, full=True):
    if record["task"] != task or len(record["observations"]) != SPEC["pilot"]:
        raise ValueError("wrong pilot")
    counts = matrix(record["observations"], record["nv"])
    for b, row in zip(BANDS, record["plans"], strict=True):
        if set(row) != set(methods(b)):
            raise ValueError("wrong methods")
        for method, charge in row.items():
            z = charge["rule"]
            if min(charge["clock"]) < 0:
                raise ValueError("invalid fit clock")
            if z["kind"] == "history":
                p = z["raw"]
                cells = history.law(collapse(counts, 1))
                if (
                    method != "history"
                    or tuple(map(F, p["forecast"])) != cells
                    or cells[1] + cells[3] <= b.t
                    or p["budget"] != 2 * b.n + 1
                    or not p["reserve"]
                    or F(p["t"]) != b.t
                    or F(p["eta"]) != b.eta
                ):
                    raise ValueError("bad history problem")
                if full:
                    optimize.verify(p)
            elif z["kind"] == "ternary":
                p = z["raw"]
                if (
                    method != "ternary"
                    or p["rule"] != "ternary"
                    or str(deadline.certify(b, p["tickets"])) != p["upper"]
                ):
                    raise ValueError("uncertified ternary rule")
            elif z != fit(counts, b, method):
                raise ValueError("pilot and rule disagree")


def make(name):
    d, sha = dataset(name)
    observations = observe(d, recipe(name), range(SPEC["pilot"]))
    counts = matrix(observations, d.nvalid)
    plans = []
    for b in BANDS:
        row = {}
        for method in methods(b):
            rule, c, w = timed(fit, counts, b, method)
            row[method] = {"rule": rule, "clock": [c, w]}
        plans.append(row)
    return {
        "task": name,
        "hashes": sha,
        "nv": d.nvalid,
        "training": d.ntrain,
        "classes": d.classes,
        "features": d.x.shape[1],
        "observations": observations,
        "plans": plans,
    }


def preflight():
    expected = {"aeon": SPEC["aeon_revision"], "arff": training.REG["commit"]}
    for folder, revision in expected.items():
        sha = subprocess.check_output(
            ["git", "-C", str(WORK / folder), "rev-parse", "HEAD"], text=True
        ).strip()
        if sha != revision:
            raise ValueError("training collection revision mismatch")
    old = set(training.REG["tasks"] + training.REG["development"] + deadline.SPEC["live_datasets"])
    if len(set(NAMES)) != 12 or set(NAMES) & old:
        raise ValueError("overlapping dataset")
    if (SPEC["screen"], SPEC["endpoint"]) != (
        deadline.SPEC["screen_step"],
        deadline.SPEC["end_step"],
    ):
        raise ValueError("trainer mismatch")
    library()


def collect(path):
    preflight()
    code = revision()
    roster = {}
    for name in NAMES:
        dest = CHECKPOINT / "fit" / (name + ".json.gz")
        if not dest.exists():
            trial = make(name)
            save_new(dest, {"record": trial, "revision": code})
        entry = read(dest)
        if entry["revision"] != code:
            raise ValueError("stale pilot")
        roster[name] = entry["record"]
        validate(name, roster[name])
        print("pilot check", name, flush=True)
    save_new(path, {"roster": roster, "revision": code})
    print("commitment", digest(path), flush=True)


def load(path=PILOT, full=True):
    obj = read(path)
    if obj["revision"] != revision() or set(obj["roster"]) != set(NAMES):
        raise ValueError("pilot inventory mismatch")
    for name, rec in obj["roster"].items():
        validate(name, rec, full)
    return obj["roster"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "verify"))
    p.add_argument("--file", type=Path, default=PILOT)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.file)
    else:
        print("checked", len(load(args.file)))
