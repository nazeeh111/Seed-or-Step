"""Execute certified tables using only purchased binary observations."""

import argparse
import json
import random
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from seedstep.terminal import Rule, history

from . import history_fit as design
from . import spare_archive as archive
from . import spare_live as live
from . import terminal_trials as trials
from .common import WORK, digest, seed
from .deadline import SPEC
from .training import RECIPES, library, timed

B = design.BAND
FAST = Rule(B.n, B.t, B.r, frozenset())
REPEAT = SPEC["paired_streams"]
RECEIPT = "decisions.json.gz"


def interleave(name):
    rows = list(product(range(REPEAT), (8, 9), ("fast", "history")))
    random.Random(seed("history-order", name, SPEC["seed"])).shuffle(rows)
    return rows


def run(label, stream, cap, method, source, size, code, policy):
    # Common potential draws with both addendum methods at the low boundary.
    key = [label, stream, 1]
    pos = -1
    used = cpu = wall = 0
    opened = False
    data = []
    coins = []

    def pay(action):
        nonlocal pos, used, cpu, wall, opened
        if action not in ("direct", "screen", "extend") or (action == "extend" and not opened):
            raise ValueError("invalid purchase")
        pos += int(action != "extend")
        used += 1 + int(action == "direct")
        if used > cap or (action == "screen" and used == cap):
            raise ValueError("unfunded purchase")
        opened = action == "screen"
        j = live.draw(key, "pair", pos, size)
        y, raw, c, w = source(action, j)
        cpu += c
        wall += w
        tie = None
        value = int(y == 2)
        if not opened and y == 1:
            tie = live.draw(key, "tie", pos, 2)
            value = tie
        data.append([action, j, raw, tie, value, c, w])
        return value

    def toss(stop):
        value = live.draw(key, "history-action", len(coins), stop)
        coins.append([stop, value])
        return value

    def decide():
        if method == "fast" or code is None:

            def coin(p):
                u = live.draw(key, "terminal-allowance", B.n - 1, p.denominator)
                coins.append([p.denominator, u])
                return u < p.numerator

            return FAST.test(pay, coin)
        return history.test(history.space(cap), policy["coins"], F(policy["factor"]), pay, toss)

    answer, c, w = timed(decide)
    return {
        "stream": stream,
        "budget": cap,
        "method": method,
        "rule": code if method == "history" else None,
        "reject": answer,
        "units": used,
        "observations": data,
        "coins": coins,
        "controller": [c - cpu, w - wall],
    }


def table(phase, name, source, size, mapping, trained):
    data = []
    for stream, cap, method in interleave(name):
        k = mapping[phase, name, cap, True]
        policy = None if k is None else trained[k]["rule"]
        data.append(run(name, stream, cap, method, source, size, k, policy))
    return data


def collect(dest):
    trained = design.verified(dest)
    mapping, _ = design.inventory()
    lock = json.loads(design.PILOTS.read_text())
    version = {
        "policy": digest(dest / "policies.json.gz"),
        "runner": digest(Path(__file__)),
        "shared": digest(Path(trials.__file__)),
        "terminal": digest(Path(history.__file__).parent / "__init__.py"),
    }
    out = {"code": version, "live": {}, "archive": {}}
    library()
    traces = archive.load()
    for phase, name, _ in design.pilots():
        path = WORK / "history-runs" / phase / (name + ".json.gz")
        if not path.exists():
            if phase == "live":
                data = live.dataset(name)
                sha, nv = lock[phase][name][:2]
                if data.source_hash != sha or data.nvalid != nv:
                    raise ValueError("changed source")
                recipe = RECIPES[SPEC["live_datasets"].index(name) % len(RECIPES)]
                worker = trials.live_worker(data, recipe)
                size = live.N
            else:
                game, i = name.split("/")
                rows = archive.cells(traces, game, int(i), archive.TEST)
                worker = trials.archived(rows)
                size = len(rows)
            records = table(phase, name, worker, size, mapping, trained)
            live.save_new(path, {"code": version, "task": name, "records": records})
        case = live.read(path)
        if case["code"] != version or case["task"] != name:
            raise ValueError("stale receipt")
        out[phase][name] = case["records"]
        if phase == "live":
            print(name, len(case["records"]), flush=True)
    live.save_new(dest / RECEIPT, out)


def verify(dest=design.DEFAULT, full=True):
    trained = design.verified(dest, full)
    mapping, _ = design.inventory()
    book = live.read(dest / RECEIPT)
    expected = {
        "policy": digest(dest / "policies.json.gz"),
        "runner": digest(Path(__file__)),
        "shared": digest(Path(trials.__file__)),
        "terminal": digest(Path(history.__file__).parent / "__init__.py"),
    }
    if expected != book["code"]:
        raise ValueError("history receipt revision mismatch")
    held = live.read(live.PUBLIC / "live.json.gz")["cases"]
    traces = archive.load()
    for phase, name, _ in design.pilots():
        if phase == "live":
            case = held[name]
            source = trials.replayed(case["truth"], case["pilot"]["nv"])
            size = live.N
        else:
            game, i = name.split("/")
            rows = archive.cells(traces, game, int(i), archive.TEST)
            source = trials.archived(rows)
            size = len(rows)
        rerun = table(phase, name, source, size, mapping, trained)
        for original, repeated in zip(book[phase][name], rerun, strict=True):
            if min(original["controller"]) < 0 or any(
                min(z[-2:]) < 0 for z in original["observations"]
            ):
                raise ValueError("invalid timing")
            events = [[*z[:-2], 0, 0] for z in original["observations"]]
            if {**original, "controller": None, "observations": events} != {
                **repeated,
                "controller": None,
            }:
                raise ValueError("inconsistent purchase or decision")
    print(
        "verified history decisions",
        sum(len(item) for p in ("live", "archive") for item in book[p].values()),
    )
    return trained, book


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "verify"))
    p.add_argument("--output", type=Path, default=design.DEFAULT)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.output)
    else:
        verify(args.output)
