"""Replay the live finite policy with Python's standard library.

This verifier uses the Python optimization routines, independent of the C++
accelerator. It needs neither the training data nor the post-experiment census.
Run python3 verify.py --show or python3 verify.py --through 28.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
from pathlib import Path

from seedstep.evidence import Bet, Decision, Evidence
from seedstep.policy import Counts, proposal
from seedstep.session import canonical
from seedstep.solver import fixed, program, split, stage
from study.common import seed

ROOT = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(task):
    path = ROOT / "results/raw/live/finite.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            bundle = json.loads(line)
            r = bundle["record"]
            if r["key"] == ["live", task, 0]:
                body = (canonical(r) + "\n").encode()
                digest = hashlib.sha256(body).hexdigest()
                require(digest == bundle["sha256"], "changed record")
                return r, digest
    raise ValueError("unknown live dataset")


def verify_block(data, counts, e, b):
    """Re-derive the registered coin, stakes and reserves from the settled past."""
    units, raw_up, raw_down, price = data[:3], data[3], data[4], data[5]
    law = counts.forecast()
    targets, side = proposal(law, e)
    q = law.reflected() if side else law
    if counts.n < 4:
        sol = stage(q, targets[side], 0.0)
    else:
        sol = program(q, targets[side], 1, 7, b)[1][-1]
    p = sol.probability if sol.stake > 1e-8 else (1.0, 1.0, 1.0)
    require(units == [min(65536, max(1024, round(v * 65536))) for v in p], "wrong propensity")
    require(abs(price - sol.price) < 1e-7, "wrong continuation price")
    props = tuple(v / 65536 for v in units)
    bets = []
    for law0, t, raw in zip((law, law.reflected()), targets, (raw_up, raw_down)):
        t0, stake, *z = raw
        require(t0 == t, "changed target")
        fitted = fixed(law0, t, props)
        expected = min(0.995 / t, fitted.stake) if law0.mean > t + 1e-9 else 0.0
        require(abs(stake - expected) < 1e-7, "changed stake")
        for row, prob, reserve in zip(law0.conditional, props, z, strict=True):
            require(abs(reserve - split(row, t, stake, prob)) < 1e-8, "changed reserve")
        bets.append(Bet(t, stake, tuple(z)))
    return Decision(props, *bets, price)


def replay(task, record, nvalid, through=None, show=False):
    key = ("live", task, 0)
    nonce = seed("policy-coins", key)
    require(record["key"] == list(key) and record["method"] == "finite", "wrong experiment")
    require(record["parameters"] == [1, 64, 1, 7, nonce], "unregistered design")
    env = random.Random(seed(9137013, "paths", key, 0))
    coins = random.Random(seed("decision", nonce, 0))
    e = Evidence(1)
    counts = Counts(3)
    plans = iter(record["plans"])
    n = through if through is not None else len(record["events"])
    require(0 < n <= len(record["events"]), "prefix out of range")
    if through is None:
        require(len(record["origin"]) == n, "missing observation")
    b, total, pi = 512, 0, 0
    decision = None
    fallbacks = []
    if show:
        print("step  id   early   p*65536   draw   final   cost     up(.65)   down(.65)")
    for j in range(n):
        require(b >= 8 and e.status == "unresolved", "observation after stop")
        if j == 0 or (j >= 4 and (j - 4) % 8 == 0) or (b < 9 and min(decision.propensity) < 1):
            line = next(plans, None)
            require(line is not None and line[:2] == [j, 0], "missing planning block")
            decision = verify_block(line[2:], counts, e, b)
            pi += 1
        # Access this round only after reconstructing the policy. The paired
        # early scores and final scores are counts correct on nvalid examples.
        i, x, y, ticket = record["events"][j]
        idx, *visible = record["origin"][j]
        require(i == 0 and idx == env.randrange(160), "wrong draw")
        require(all(type(z) is int and 0 <= z <= nvalid for z in visible), "bad score")

        def bin_of(a, b, size=nvalid):
            return int(50 * (a - b) > size) - int(50 * (a - b) < -size) + 1

        require(x == bin_of(*visible[:2]), "wrong bin")
        threshold = int(decision.propensity[x] * 65536)
        require(coins.getrandbits(16) == ticket, "wrong random ticket")
        paid = ticket < threshold
        require(len(visible) == (4 if paid else 2), "missing or hidden disclosure")
        require(y == (bin_of(*visible[2:]) if paid else -1), "wrong outcome")
        if paid and j == n - 1:
            for value in (0.0, 0.5, 1.0):
                # For a terminal action, report sensitivity at the same history.
                f, _ = decision.observe(x, value)
                adj = 1 + decision.up.stake * (0.65 - decision.up.target)
                fallbacks.append(math.exp(e.up.current[1]) * f / adj)
        outcome = y / 2 if paid else None
        e.add(decision, x, outcome)
        counts.add(x, outcome)
        b -= 1 + 7 * paid
        total += paid
        if show:
            end = f"{visible[2]:3}/{visible[3]:<3}" if paid else "   -   "
            print(
                f"{j + 1:4} {idx:3}  {visible[0]:3}/{visible[1]:<3} {threshold:7} {ticket:6} {end}"
                f" {512 - b:5} {math.exp(e.up.current[1]):11.5f} {math.exp(e.down.current[1]):11.5f}"
            )
    if through is None:
        require(next(plans, None) is None, "unexpected plan after stop")
        require(b < 8 or e.status != "unresolved", "stopped prematurely")
        claims = [] if e.status == "unresolved" else [[n, 512 - b, 0, e.status]]
        expected = {
            "answers": [e.status],
            "claims": claims,
            "used": 512 - b,
            "budget": 512,
            "starts": n,
            "extensions": total,
            "switches": 0,
            "exhausted": b < 8,
        }
        require(expected == record["result"], "altered conclusion")
    return {
        "task": task,
        "paired_starts": n,
        "extended": total,
        "blocks": pi,
        "units": 512 - b,
        "status": e.status,
        "confidence_interval": e.interval(),
        "cut": 40,
        "upward_wealth": math.exp(e.up.current[1]),
        "last_upward_if_loss_tie_win": fallbacks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="lymph")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    r, digest = load(args.task)
    meta = json.loads((ROOT / "data/live_manifest.json").read_text())
    output = replay(args.task, r, meta[args.task]["validation"], args.through, args.show)
    print(json.dumps({**output, "record_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
