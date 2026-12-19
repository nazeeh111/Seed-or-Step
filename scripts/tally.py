"""Independent standard-library outcome tally from primary receipts and truth sources.

This never uses controller code. It checks claim labels, purchases and cap accounting.
The separate strict replay recomputes the statistical gate and all adaptive plans.
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import random
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SPEC = json.loads((ROOT / "study/protocol.json").read_text())


def label(m):
    if m == 0.35 or m == 0.65:
        return "boundary"
    if m > 0.65:
        return "superior"
    return "inferior" if m < 0.35 else "equivalent"


@cache
def census():
    records = json.loads(gzip.decompress((DATA / "census.json.gz").read_bytes()))
    out = {}
    for task, r in records.items():
        if len(r["pairs"]) != 160:
            raise ValueError("incomplete roster")
        nv = r["validation"]
        tally = 0
        for _, _, u, v in r["pairs"]:
            delta = (u - v) * 50
            tally += 2 if delta > nv else int(delta >= -nv)
        out[task] = (label(tally / 320),)
    return out


@cache
def games():
    curves = {}
    with (DATA / "zoo.csv").open() as fh:
        for row in csv.DictReader(fh):
            curves.setdefault((row["game"], row["recipe"]), []).append(float(row["terminal"]))
    if len(curves) != 57 * 3 or any(len(v) != 5 for v in curves.values()):
        raise ValueError("wrong archive roster")

    def target(game, trial, base):
        diffs = [a - b for a, b in itertools.product(curves[game, trial], curves[game, base])]
        return label(sum(2 if z > 0.05 else int(z >= -0.05) for z in diffs) / 50)

    return {
        g: tuple(target(g, *arms) for arms in SPEC["replay"]["comparisons"])
        for g in sorted({g for g, _ in curves})
    }


def synthetic(key, i):
    raw = json.dumps([SPEC["evaluation_seed"], "law", key, i], separators=(",", ":")).encode()
    gen = random.Random(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big"))
    if key[1] == "boundary":
        return "boundary"
    if key[1] == "near":
        return label(
            gen.choice([0.35, 0.5, 0.65]) + gen.choice([-1, 1]) * gen.uniform(0.001, 0.028)
        )
    m = gen.uniform(0.43, 0.57) if gen.random() < 0.28 else gen.uniform(0.76, 0.98)
    return label(1 - m if gen.random() < 0.5 else m)


def truth(key):
    if key[0] == "live":
        return census()[key[1]]
    if key[0] == "zoo":
        return games()[key[1]]
    return tuple(synthetic(key, i) for i in range(2))


def one(suite, task, method, record):
    expected = truth(record["key"])
    result = record["result"]
    answers = result["answers"]
    wrong = any(
        x not in ("unresolved", "conflict") and x != y
        for x, y in zip(answers, expected, strict=True)
    )
    success = tuple(answers) == expected
    if "boundary" in answers or record["method"] != method:
        raise ValueError("unknown answer or method")
    events = record["events"]
    used = len(events) + 7 * sum(z[2] >= 0 for z in events)
    limit = len(expected) * 512
    if (
        used > limit
        or used != result["used"]
        or limit != result["budget"]
        or result["exhausted"] != (limit - used < 8)
    ):
        raise ValueError("invalid spend")
    if record["key"][:2] != [suite, task]:
        raise ValueError("crossed panels")
    return [int(success), int(wrong), used, used if success else limit]


def totals(suite, check):
    methods = [m["name"] for m in json.loads((DATA / "selection.json").read_text())["methods"]]
    if suite == "live":
        tasks = list(itertools.product(SPEC["live"]["tasks"], range(1)))
    elif suite == "zoo":
        tasks = list(itertools.product(games(), range(12)))
    else:
        tasks = list(itertools.product(SPEC["simulation"]["families"], range(160)))
    if check:
        with gzip.open(RESULTS / f"{suite}.csv.gz", "rt") as source:
            by = {
                (z["method"], z["task"], int(z["rep"])): [
                    int(z[k]) for k in ("correct", "false", "actual", "charged")
                ]
                for z in csv.DictReader(source)
            }
        if len(by) != len(methods) * len(tasks):
            raise ValueError("score row count")
    for method in methods:
        with gzip.open(RESULTS / "raw" / suite / (method + ".jsonl.gz"), "rt") as stream:
            stats = []
            for line, (name, rep) in zip(stream, tasks, strict=True):
                record = json.loads(line)["record"]
                if record["key"] != [suite, name, rep]:
                    raise ValueError("wrong case order")
                row = one(suite, name, method, record)
                if check and row != by[method, name, rep]:
                    raise ValueError((method, name, rep, row, by[method, name, rep]))
                stats.append(row)
        yield method, [sum(col) for col in zip(*stats, strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="compare every row with the released score files"
    )
    opt = parser.parse_args()
    print("suite method correct false used charged")
    for panel in ("live", "zoo", "synthetic"):
        for name, values in totals(panel, opt.check):
            print(panel, name, *values, flush=True)
