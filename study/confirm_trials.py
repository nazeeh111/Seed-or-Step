"""Prospective control of new runs with a separate, later evaluation pass."""

import argparse
import itertools
import random
from fractions import Fraction as F
from pathlib import Path

from seedstep.terminal import Rule, history
from seedstep.terminal.fallback import Fallback

from . import confirm_fit as cf
from . import spare_live as live
from . import terminal_trials as trials
from .common import RESULTS, digest, seed
from .confirm_data import NAMES, SPEC, dataset, recipe
from .spare_policy import decide
from .training import timed

PUBLIC = RESULTS / "raw" / "confirmation"
STAGES = ("decisions", "census")


def order(task):
    rows = [
        (j, i, method)
        for j, i in itertools.product(range(SPEC["streams"]), range(len(cf.BANDS)))
        for method in cf.methods(cf.BANDS[i])
    ]
    random.Random(seed(SPEC["seed"], task, "run-order")).shuffle(rows)
    return rows


def sample(key, name, j, limit):
    rng = random.Random(seed(SPEC["seed"], "final", key, name, j))
    return rng.randrange(limit)


def conduct(task, stream, bi, method, registered, stage):
    """Separate the raw label, hidden tie coin and policy-visible observation."""
    b = cf.BANDS[bi]
    key = [task, stream, bi]
    kind = registered["kind"]
    draws, actions = [], []
    pos = -1
    opened = False
    used = duration = cpu = 0

    def integer(stop):
        u = sample(key, "decision", len(draws), stop)
        draws.append([stop, u])
        return u

    def flip(p):
        return integer(p.denominator) < p.numerator

    def disclose(action):
        nonlocal pos, opened, used, cpu, duration
        if action not in ("screen", "extend", "direct") or (action == "extend" and not opened):
            raise ValueError("invalid action")
        pos += int(action != "extend")
        opened = action == "screen"
        used += 1 + int(action == "direct")
        if used > 2 * b.n + 1 or (opened and used == 2 * b.n + 1):
            raise ValueError("insufficient training budget")
        j = sample(key, "roster", pos, SPEC["test"])
        outcome, counts, c, w = stage(action, j)
        cpu += c
        duration += w
        coin = None
        if opened:
            visible = int(outcome == 2) if kind == "history" else outcome
        elif kind == "ternary":
            visible = outcome
        elif outcome == 1:
            coin = sample(key, "tie", pos, 2)
            visible = coin
        else:
            visible = int(outcome == 2)
        actions.append([action, j, counts, coin, visible, c, w])
        return visible

    def choose():
        if kind == "ternary":
            return decide(b, registered["raw"], disclose, lambda _a, _b, stop: integer(stop))
        if kind == "history":
            rule = registered["raw"]
            return history.test(
                history.space(rule["budget"]), rule["coins"], F(rule["factor"]), disclose, integer
            )
        if kind not in ("fast", "fallback", "terminal"):
            raise ValueError("unregistered policy")
        typ = Fallback if kind == "fallback" else Rule
        return typ(b.n, b.t, b.r, frozenset(registered["replace"])).test(disclose, flip)

    result, c, w = timed(choose)
    return {
        "stream": stream,
        "boundary": bi,
        "method": method,
        "actions": actions,
        "coins": draws,
        "reject": bool(result),
        "units": used,
        "controller": [c - cpu, w - duration],
    }


def panel(name, fit, backend):
    return [conduct(name, s, i, m, fit["plans"][i][m]["rule"], backend) for s, i, m in order(name)]


def contract(pilot):
    return {
        "pilot": digest(pilot),
        "runner": digest(Path(__file__)),
        "shared": digest(Path(trials.__file__)),
    }


def replay(name, plan, record, census):
    if len(census) != SPEC["test"] or len(record) != len(order(name)):
        raise ValueError("incomplete records")
    for early, final, *times in [*plan["observations"], *census]:
        if (
            len(early) != 2
            or len(final) != 2
            or len(times) != 4
            or min(times) < 0
            or any(type(v) is not int or not 0 <= v <= plan["nv"] for v in early + final)
        ):
            raise ValueError("bad score record")
    backend = trials.replayed(census, plan["nv"])
    for old, new in zip(record, panel(name, plan, backend), strict=True):
        if min(old["controller"]) < 0 or any(min(a[-2:]) < 0 for a in old["actions"]):
            raise ValueError("inconsistent clock")
        events = [[*a[:-2], 0, 0] for a in old["actions"]]
        if {**old, "actions": events, "controller": None} != {**new, "controller": None}:
            raise ValueError("decision audit failed")


def collect(stage, pilot, out):
    cf.preflight()
    fit = cf.load(pilot)
    header = contract(pilot)
    if (live.P, live.N) != (SPEC["pilot"], SPEC["test"]):
        raise ValueError("invalid roster offsets")
    previous = None
    if stage == "census":
        previous = live.read(out / "decisions.json.gz")
        if previous["code"] != header or set(previous["items"]) != set(NAMES):
            raise ValueError("decisions not settled")
    rows = {}
    for name in NAMES:
        data, sha = dataset(name)
        plan = fit[name]
        if sha != plan["hashes"] or data.nvalid != plan["nv"]:
            raise ValueError("changed input")
        path = cf.CHECKPOINT / stage / (name + ".json.gz")
        if not path.exists():
            if stage == "decisions":
                values = panel(name, plan, trials.live_worker(data, recipe(name)))
            else:
                values = live.observe(data, recipe(name), range(live.P, live.P + live.N))
            live.save_new(path, {"code": header, "stage": stage, "task": name, "values": values})
        item = live.read(path)
        if item["stage"] != stage or item["code"] != header or item["task"] != name:
            raise ValueError("stale checkpoint")
        rows[name] = item["values"]
        if previous:
            replay(name, plan, previous["items"][name], rows[name])
        print(stage, name, len(rows[name]), flush=True)
    live.save_new(out / (stage + ".json.gz"), {"code": header, "items": rows})


def audit(pilot=cf.PILOT, out=PUBLIC):
    fit = cf.load(pilot)
    d, c = [live.read(out / (name + ".json.gz")) for name in STAGES]
    if any(r["code"] != contract(pilot) or set(r["items"]) != set(NAMES) for r in [c, d]):
        raise ValueError("wrong roster or revision")
    for task in NAMES:
        replay(task, fit[task], d["items"][task], c["items"][task])
    print("checked", sum(map(len, d["items"].values())), "fresh decisions")
    return fit, d["items"], c["items"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=[*STAGES, "verify"])
    p.add_argument("--pilot", type=Path, default=cf.PILOT)
    p.add_argument("--output", type=Path, default=PUBLIC)
    args = p.parse_args()
    if args.stage == "verify":
        audit(args.pilot, args.output)
    else:
        collect(args.stage, args.pilot, args.output)
