"""Fit full-history tests without loading evaluation streams or census data."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from functools import cache
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from seedstep.terminal import history, optimize

from .benchmark import payload
from .code_check import accepted
from .common import DATA, RESULTS, WORK, digest
from .deadline import boundaries
from .spare_live import matrix, read, save_new

BAND = list(boundaries())[1]
PILOTS = DATA / "spare-pilots.json"
DEFAULT = RESULTS / "raw" / "history"
SCRATCH = WORK / "history"
FIXTURES = {
    "perfect": [45, 0, 0, 55],
    "reversed": [0, 55, 45, 0],
    "independent": [45, 55, 45, 55],
    "earlier": [55, 5, 5, 35],
}


def collapse(table, prior=0):
    counts = [prior] * 4
    if len(table) != 3 or any(len(row) != 3 for row in table):
        raise ValueError("expected the registered three-bin input")
    for i, (loss, tie, win) in enumerate(table):
        j = 2 * int(i == 2)
        counts[j] += 2 * loss + tie
        counts[j + 1] += 2 * win + tie
    return counts


def key_for(counts, budget, reserve):
    return "_".join([*map(str, counts), str(budget), str(int(reserve))])


@cache
def version():
    paths = [Path(__file__), Path(history.__file__), Path(optimize.__file__), PILOTS]
    return {p.name: digest(p) for p in paths}


def pilots():
    lock = json.loads(PILOTS.read_text())
    if lock["acquisition"]["spare_live.py"] != digest(Path(__file__).with_name("spare_live.py")):
        raise ValueError("pilot mapping changed")
    for phase in ("live", "archive"):
        for name, fit in sorted(lock[phase].items()):
            table = matrix(fit[2], fit[1]) if phase == "live" else fit[0]
            yield phase, name, collapse(table, 1)


def inventory():
    cases = {}
    todo = {}
    for name, counts in FIXTURES.items():
        for cap in (8, 9):
            for reserve in (True, False):
                k = key_for(counts, cap, reserve)
                cases["test", name, cap, reserve] = k
                todo[k] = (counts, cap, reserve)
    for phase, name, counts in pilots():
        q = F(counts[1] + counts[3], sum(counts))
        for cap in (8, 9):
            k = None
            if q > BAND.t:
                k = key_for(counts, cap, True)
                todo[k] = (counts, cap, True)
            cases[phase, name, cap, True] = k
    return cases, todo


def check(block, k, definition, full):
    counts, cap, reserve = definition
    if (
        block["key"] != k
        or not accepted("history", block["version"], version())
        or min(block["clock"]) < 0
        or block["hash"] != hashlib.sha256(payload(block["rule"])).hexdigest()
    ):
        raise ValueError("invalid history checkpoint")
    r = block["rule"]
    if (
        int(r["budget"]) != cap
        or r["reserve"] != reserve
        or tuple(map(F, r["forecast"])) != history.law(counts)
        or F(r["t"]) != BAND.t
        or F(r["eta"]) != BAND.eta
    ):
        raise ValueError("wrong allocation problem")
    if full:
        optimize.verify(r)


def compute(k, definition):
    counts, cap, reserve = definition
    start = perf_counter_ns()
    before = thread_time_ns()
    rule = optimize.solve(counts, cap, BAND.t, BAND.eta, reserve)
    clock = [thread_time_ns() - before, perf_counter_ns() - start]
    return {
        "key": k,
        "version": version(),
        "rule": rule,
        "clock": clock,
        "hash": hashlib.sha256(payload(rule)).hexdigest(),
    }


def fit(output=DEFAULT):
    _, todo = inventory()
    packed = {}
    for i, (k, definition) in enumerate(todo.items()):
        path = SCRATCH / (k + ".json.gz")
        if not path.exists():
            item = compute(k, definition)
            check(item, k, definition, True)
            save_new(path, item)
        block = read(path)
        check(block, k, definition, False)
        r = block["rule"]
        packed[k] = block
        print(
            i + 1,
            len(todo),
            k,
            float(F(r["lower"])),
            float(F(r["upper"])),
            block["clock"][0] * 1e-9,
            flush=True,
        )
    save_new(output / "policies.json.gz", packed)


def verified(output=DEFAULT, full=True):
    _, todo = inventory()
    packed = read(output / "policies.json.gz")
    if set(packed) != set(todo):
        raise ValueError("incomplete history policy inventory")
    for k, d in todo.items():
        check(packed[k], k, d, full)
    return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "verify"])
    parser.add_argument("--output", type=Path, default=DEFAULT)
    a = parser.parse_args()
    if a.stage == "fit":
        fit(a.output)
    else:
        print("certified", len(verified(a.output)))
