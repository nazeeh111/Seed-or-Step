"""Re-run the two addendum tests contemporaneously on the same potential pairs."""

import argparse
import json
import random
from itertools import product
from pathlib import Path

from seedstep.terminal import Rule

from . import spare_archive as archive
from . import spare_live as live
from .code_check import accepted
from .common import DATA, ROOT, WORK, digest, seed
from .deadline import SPEC, boundaries
from .training import RECIPES, library, score_bin, timed

ARMS = ("fast", "conditional")
BANDS = list(boundaries())
PILOTS = DATA / "spare-pilots.json"
CHECKPOINTS = WORK / "terminal"
RECEIPT = "terminal.json.gz"


def revision():
    return {
        p.name: digest(p) for p in [PILOTS, Path(__file__), ROOT / "seedstep/terminal/__init__.py"]
    }


def recipes(table):
    trained = []
    for b in BANDS:
        by = {}
        for arm in ARMS:
            rule, c, w = timed(Rule.fit, b.n, b.t, b.eta, table if arm == "conditional" else [])
            by[arm] = {"replace": sorted(rule.replace), "fit": [c, w]}
        trained.append(by)
    return trained


def order(label):
    rows = list(product(range(SPEC["paired_streams"]), range(len(BANDS)), ARMS))
    random.Random(seed("terminal-order", label, SPEC["seed"])).shuffle(rows)
    return rows


def run(label, arm, trial, band, fitted, source, domain):
    # The rule receives only a one-step callback, with the tie coin hidden.
    b = BANDS[band]
    rule = Rule(b.n, b.t, b.r, frozenset(fitted["replace"]))
    key = [label, trial, band]
    randomizations, actions = [], []
    pos = -1
    used = 0
    cpu = wall = 0
    opened = False

    def ticket(name, j, den):
        u = live.draw(key, name, j, den)
        randomizations.append([name, j, den, u])
        return u

    def coin(p):
        return ticket("terminal-allowance", b.n - 1, p.denominator) < p.numerator

    def pay(action):
        nonlocal pos, used, opened, cpu, wall
        if action not in ("screen", "extend", "direct") or (action == "extend" and not opened):
            raise ValueError("invalid request")
        pos += int(action != "extend")
        opened = action == "screen"
        used += 2 if action == "direct" else 1
        if used > 2 * b.n + 1:
            raise ValueError("cap violation")
        j = live.draw(key, "pair", pos, domain)
        outcome, raw, c, w = source(action, j)
        cpu += c
        wall += w
        value = (
            outcome if opened else (ticket("tie", pos, 2) if outcome == 1 else int(outcome == 2))
        )
        actions.append([action, j, raw, value, c, w])
        return value

    answer, c, w = timed(rule.test, pay, coin)
    return {
        "stream": trial,
        "boundary": band,
        "method": arm,
        "actions": actions,
        "coins": randomizations,
        "units": used,
        "reject": answer,
        "controller": [c - cpu, w - wall],
    }


def live_worker(data, recipe):
    state = None

    def get(action, index):
        nonlocal state
        if action == "extend":
            (raw, state), cpu, wall = timed(live.extend, data, recipe, state)
        else:
            (raw, state), cpu, wall = timed(
                live.start, data, recipe, index + live.P, live.H if action == "screen" else live.T
            )
        return score_bin(raw, data.nvalid), raw, cpu, wall

    return get


def archived(rows):
    def get(action, index):
        x, y, c, d = rows[index]
        category, seconds = {"screen": (x, c), "direct": (y, c + d), "extend": (y, d)}[action]
        return category, [category, seconds], 0, 0

    return get


def replayed(truth, nv):
    def get(action, index):
        raw = truth[index][int(action != "screen")]
        return score_bin(raw, nv), raw, 0, 0

    return get


def block(key, lookup, fitted, domain):
    return [
        run(key, arm, trial, band, fitted[band][arm], lookup, domain)
        for trial, band, arm in order(key)
    ]


def verify_block(key, table, lookup, domain, case):
    fitted = recipes(table)
    for record, b in zip(case["plans"], fitted, strict=True):
        for arm in ARMS:
            if record[arm]["replace"] != b[arm]["replace"] or min(record[arm]["fit"]) < 0:
                raise ValueError("forecast mismatch")
    simulated = block(key, lookup, fitted, domain)
    for logged, calc in zip(case["runs"], simulated, strict=True):
        cropped = []
        for act in logged["actions"]:
            if min(act[-2:]) < 0:
                raise ValueError("bad measurement")
            cropped.append([*act[:-2], 0, 0])
        if min(logged["controller"]) < 0 or {**logged, "actions": cropped, "controller": None} != {
            **calc,
            "controller": None,
        }:
            raise ValueError(f"invalid terminal decision for {key}")


def collect(output):
    lock = json.loads(PILOTS.read_text())
    code = revision()
    if lock["acquisition"] != live.contract() or lock["archive_code"] != digest(
        Path(archive.__file__)
    ):
        raise ValueError("changed data generator")
    library()
    panel = {"code": code, "live": {}, "archive": {}}
    for i, name in enumerate(SPEC["live_datasets"]):
        sha, nv, rows, _ = lock["live"][name]
        path = CHECKPOINTS / "live" / (name + ".json.gz")
        if not path.exists():
            data = live.dataset(name)
            if sha != data.source_hash or nv != data.nvalid:
                raise ValueError("conflicting task")
            fit = recipes(live.matrix(rows, nv))
            lookup = live_worker(data, RECIPES[i % len(RECIPES)])
            runs = block(name, lookup, fit, live.N)
            live.save_new(path, {"code": code, "name": name, "plans": fit, "runs": runs})
        case = live.read(path)
        if case["code"] != code or case["name"] != name:
            raise ValueError("stale checkpoint")
        panel["live"][name] = case
        print("fresh addendum", name, len(case["runs"]), flush=True)
    if not archive.SUMMARY.exists():
        print("Live jobs saved. Run archive evaluation before the terminal replays.")
        return
    traces = archive.load()
    for game, i in archive.cases(traces):
        name = archive.case_id(game, i)
        path = CHECKPOINTS / "archive" / (name + ".json.gz")
        if not path.exists():
            fit = recipes(lock["archive"][name][0])
            rows = archive.cells(traces, game, i, archive.TEST)
            runs = block(name, archived(rows), fit, len(rows))
            live.save_new(path, {"code": code, "name": name, "plans": fit, "runs": runs})
        case = live.read(path)
        if case["code"] != code or case["name"] != name:
            raise ValueError("stale checkpoint")
        panel["archive"][name] = case
    live.save_new(output / RECEIPT, panel)


def verify(output=live.PUBLIC):
    data = live.read(output / RECEIPT)
    lock = json.loads(PILOTS.read_text())
    if not accepted("terminal", data["code"], revision()):
        raise ValueError("terminal policy revision mismatch")
    prior = live.read(output / "live.json.gz")["cases"]
    traces = archive.load()
    for side in ("live", "archive"):
        if set(data[side]) != set(lock[side]):
            raise ValueError("task inventory changed")
        for task, case in data[side].items():
            if case["code"] != data["code"] or case["name"] != task:
                raise ValueError("wrong record")
            if side == "live":
                _, nv, rows, _ = lock[side][task]
                lookup = replayed(prior[task]["truth"], nv)
                table = live.matrix(rows, nv)
                size = live.N
            else:
                g, i = task.split("/")
                test = archive.cells(traces, g, int(i), archive.TEST)
                lookup = archived(test)
                table = lock[side][task][0]
                size = len(test)
            verify_block(task, table, lookup, size, case)
        print("checked", side, len(data[side]), "blocks")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "verify"))
    p.add_argument("--output", type=Path, default=live.PUBLIC)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.output)
    else:
        verify(args.output)
