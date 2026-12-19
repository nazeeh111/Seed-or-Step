"""Final diagnostic. New pilots, fresh paired seeds and two pilot-free attacks."""

import argparse
import itertools
import random
from fractions import Fraction as F
from pathlib import Path

from seedstep.terminal import Rule
from seedstep.terminal.fallback import Fallback

from . import confirm_fit as cf
from . import deadline as dl
from . import spare_live as live
from .common import RESULTS, ROOT, WORK, digest, seed
from .confirm_data import NAMES, SPEC, dataset, recipe
from .training import score_bin, timed

BASE = 4931711
FIRST = 192
BLOCKS = 16
WIDTH = 32
START = FIRST + WIDTH * BLOCKS
N = 160
METHODS = ("fast", "learned", "priced", "nonwin", "mixture")
HERE = WORK / "replication"
DEST = RESULTS / "raw/replication"
PORTION = F(3, 20)


def version():
    return {
        **cf.revision(),
        "replicate": digest(Path(__file__)),
        "design": digest(ROOT / "docs/replication.md"),
    }


def raw_prob(ties, n):
    if n == 9:
        return (F(1), F(9, 10))[ties] if ties <= 1 else F(0)
    if n == 4:
        return (F(1), F(1), F(1, 2))[ties] if ties <= 2 else F(0)
    raise ValueError("unregistered boundary")


def certify(b):
    weights = [raw_prob(k, b.n) if k + w == b.n else F(0) for k, w in dl.states(b.n)]
    bound = max(dl.dot(v, weights) for v in dl.certificate(b.t, b.n))
    if bound > b.eta:
        raise ArithmeticError("raw branch exceeds size")
    return bound


def order(name):
    rows = list(itertools.product(range(BLOCKS), range(2), METHODS))
    random.Random(seed(BASE, "order", name)).shuffle(rows)
    return rows


def fit(rows, nv):
    counts = live.matrix(rows, nv)
    return [
        {
            m: sorted(
                Fallback.fit(
                    b.n, b.t, b.eta, counts, price=F(SPEC["price"]) if m == "priced" else F(0)
                ).replace
            )
            for m in ("learned", "priced")
        }
        for b in cf.BANDS
    ]


def worker(data, configuration):
    state = None

    def buy(op, index):
        nonlocal state
        if op == "extend":
            (x, state), c, w = timed(live.extend, data, configuration, state)
        else:
            (x, state), c, w = timed(
                live.start, data, configuration, START + index, live.H if op == "screen" else live.T
            )
        return x, c, w

    return buy


def run(name, block, bi, method, plan, nv, buy):
    b = cf.BANDS[bi]
    key = (name, block, bi)
    cursor = -1
    used = cpu = wall = 0
    opened = False
    events, coins = [], []

    def draw(channel, pos, den):
        return random.Random(seed(BASE, key, channel, pos)).randrange(den)

    def chance(label, p):
        value = draw(label, len(coins) if label == "action" else 0, p.denominator)
        coins.append([label, p.numerator, p.denominator, value])
        return value < p.numerator

    def request(op, raw=False):
        nonlocal cursor, used, cpu, wall, opened
        if op not in ("direct", "screen", "extend") or (op == "extend" and not opened):
            raise ValueError("invalid buy")
        cursor += int(op != "extend")
        opened = op == "screen"
        used += 1 + int(op == "direct")
        if used > 2 * b.n + 1 or (opened and used > 2 * b.n):
            raise ValueError("cap exceeded")
        index = draw("roster", cursor, N)
        scores, c, w = buy(op, index)
        cpu += c
        wall += w
        outcome = score_bin(scores, nv)
        tie = None
        visible = outcome
        if not (opened or raw):
            if outcome == 1:
                tie = draw("tie", cursor, 2)
                visible = tie
            else:
                visible = int(outcome == 2)
        events.append([op, index, scores, tie, visible, c, w])
        return visible

    def decide():
        if method == "mixture" and chance("raw", PORTION):
            tolerance = (
                int(chance("allow-one", F(9, 10)))
                if b.n == 9
                else 1 + int(chance("allow-two", F(1, 2)))
            )
            for _ in range(b.n):
                label = request("direct", raw=True)
                tolerance -= int(label == 1)
                if not label or tolerance < 0:
                    return False
            return True
        if method in ("fast", "mixture"):
            rule = Rule(b.n, b.t, b.r, frozenset())
        else:
            low = [0, 1] if method == "nonwin" else plan[method]
            rule = Fallback(b.n, b.t, b.r, frozenset(low))
        return rule.test(request, lambda p: chance("action", p))

    answer, c, w = timed(decide)
    if answer and not events:
        raise ValueError("empty rejection")
    return {
        "block": block,
        "boundary": bi,
        "method": method,
        "actions": events,
        "coins": coins,
        "units": used,
        "reject": answer,
        "controller": [c - cpu, w - wall],
    }


def blocks(name, pilots, buy):
    return [
        run(name, j, i, m, pilots["blocks"][j]["plans"][i], pilots["nv"], buy)
        for j, i, m in order(name)
    ]


def independent(name, fit_data, records, truth):
    if len(fit_data["blocks"]) != BLOCKS or len(truth) != N:
        raise ValueError("missing records")
    nv = fit_data["nv"]
    for j, block in enumerate(fit_data["blocks"]):
        if (
            len(block["rows"]) != WIDTH
            or block["start"] != FIRST + j * WIDTH
            or fit(block["rows"], nv) != block["plans"]
            or min(block["clock"]) < 0
        ):
            raise ValueError("bad pilot")
    for x, y, *v in itertools.chain(truth, *(s["rows"] for s in fit_data["blocks"])):
        if len(x) != 2 or len(y) != 2 or min(v) < 0 or not all(0 <= z <= nv for z in x + y):
            raise ValueError("invalid score")

    def source(op, j):
        return truth[j][int(op != "screen")], 0, 0

    for old, new in zip(records, blocks(name, fit_data, source), strict=True):
        if any(min(row[-2:]) < 0 for row in old["actions"]) or min(old["controller"]) < 0:
            raise ValueError("invalid clock")
        actions = [[*row[:-2], 0, 0] for row in old["actions"]]
        if {**old, "actions": actions, "controller": None} != {**new, "controller": None}:
            raise ValueError("census or decision mismatch")


def artifact(root, part):
    return root / (part + ".json.gz")


def collect(stage, root):
    cf.preflight()
    code = version()
    for b in cf.BANDS:
        print("raw upper", b.n, float(certify(b)), flush=True)
    if stage != "pilots":
        pilots = load("pilots", root)
        if stage == "census":
            decisions = load("decisions", root)
    out = {}
    for name in NAMES:
        data, hashes = dataset(name)
        config = recipe(name)
        path = HERE / stage / (name + ".json.gz")
        if not path.exists():
            if stage == "pilots":
                items = []
                for k in range(BLOCKS):
                    offset = FIRST + k * WIDTH
                    chunk = HERE / "chunks" / name / f"{k:02d}.json.gz"
                    if not chunk.exists():
                        obs = live.observe(data, config, range(offset, offset + WIDTH))
                        masks, c, w = timed(fit, obs, data.nvalid)
                        live.save_new(
                            chunk,
                            {
                                "name": name,
                                "code": code,
                                "start": offset,
                                "rows": obs,
                                "hashes": hashes,
                                "plans": masks,
                                "clock": [c, w],
                            },
                        )
                    src = live.read(chunk)
                    if (
                        src["code"] != code
                        or src["name"] != name
                        or src["hashes"] != hashes
                        or src["start"] != offset
                        or fit(src["rows"], data.nvalid) != src["plans"]
                    ):
                        raise ValueError("stale pilot block")
                    items.append({k: src[k] for k in ("start", "rows", "plans", "clock")})
                vals = {"blocks": items, "nv": data.nvalid, "hashes": hashes}
            else:
                if hashes != pilots[name]["hashes"] or data.nvalid != pilots[name]["nv"]:
                    raise ValueError("input changed")
                if stage == "decisions":
                    vals = blocks(name, pilots[name], worker(data, config))
                elif stage == "census":
                    vals = live.observe(data, config, range(START, START + N))
                else:
                    raise ValueError(stage)
            live.save_new(
                path, {"task": name, "stage": stage, "code": code, "hashes": hashes, "values": vals}
            )
        row = live.read(path)
        if (
            row["task"] != name
            or row["stage"] != stage
            or row["code"] != code
            or row["hashes"] != hashes
        ):
            raise ValueError("stale stage")
        out[name] = row["values"]
        if stage == "census":
            independent(name, pilots[name], decisions[name], out[name])
        print(stage, name, flush=True)
    save = artifact(root, stage)
    live.save_new(save, {"stage": stage, "code": code, "data": out})
    print(stage, digest(save), flush=True)


def load(stage, root):
    rec = live.read(artifact(root, stage))
    if rec["stage"] != stage or rec["code"] != version() or set(rec["data"]) != set(NAMES):
        raise ValueError("changed input")
    return rec["data"]


def verify(root=DEST):
    for b in cf.BANDS:
        certify(b)
    panels = [load(s, root) for s in ("pilots", "decisions", "census")]
    for name in NAMES:
        independent(name, *(panel[name] for panel in panels))
    print("verified", sum(map(len, panels[1].values())), "replication decisions", flush=True)
    return panels


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilots", "decisions", "census", "verify"])
    p.add_argument("--output", type=Path, default=DEST)
    args = p.parse_args()
    if args.stage == "verify":
        verify(args.output)
    else:
        collect(args.stage, args.output)
