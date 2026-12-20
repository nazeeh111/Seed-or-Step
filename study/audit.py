"""Replay one stopped decision and expose exactly its visible observations."""

import argparse
import json
import math
import random

from seedstep.session import canonical

from .benchmark import stream
from .common import SPEC, seed
from .gates import fixed_interval, mixture_peak
from .training import REG, score_bin
from .trial import parameters, replay
from .tune import lineup
from .worlds import Replay, Synthetic, archive, census


def inspect_inputs(record, until=None, show=None, check_census=True):
    """Verify paid disclosures against signed-off data. No outcome informs a choice.

    The source check runs *after* rebuilding all the controller transitions.
    Hidden seed IDs are resolved only in this separate provenance pass.
    """
    key = tuple(record["key"])
    suite = key[0]
    k = 1 if suite == "live" else 2
    if list(parameters(key, k)) != record["parameters"]:
        raise ValueError("unregistered cost or randomization")
    count = len(record["events"]) if until is None else until
    if suite == "zoo":
        env = Replay(key)
    elif suite == "synthetic":
        env = Synthetic(key)
    elif suite == "live":
        rng = random.Random(seed(SPEC["evaluation_seed"], "paths", key, 0))
        entry = census()[key[1]] if check_census else None
    else:
        raise ValueError("unexpected panel")
    if suite in ("zoo", "live") and len(record["origin"]) != len(record["events"]):
        raise ValueError("missing acquisition IDs")
    counters = [0] * k
    for j, (i, x, y, _) in enumerate(record["events"][:count]):
        n = counters[i]
        counters[i] += 1
        desc = {"step": j + 1, "comparison": i, "stream_index": n, "bin": x}
        if suite == "live":
            index, *obs = record["origin"][j]
            if index != rng.randrange(REG["roster"]) or len(obs) != (4 if y >= 0 else 2):
                raise ValueError("live identity mismatch")
            if entry is not None:
                if obs != entry["pairs"][index][: len(obs)]:
                    raise ValueError("training differs from independent census")
                if score_bin(obs[:2], entry["validation"]) != x or (
                    y >= 0 and score_bin(obs[2:], entry["validation"]) != y
                ):
                    raise ValueError("accuracy mismatch")
                desc["validation_n"] = entry["validation"]
            desc.update(roster_index=index, early_correct=obs[:2])
            if y >= 0:
                desc["terminal_correct"] = obs[2:]
        else:
            if env.start(i, n) != x or (y >= 0 and env.finish() != y):
                raise ValueError("observation mismatch")
            if suite == "zoo":
                code = record["origin"][j]
                if env.entries[-1] != code:
                    raise ValueError("trace identity mismatch")
                if show:
                    desc["traces"] = []
                    recipes = SPEC["replay"]["comparisons"][i]
                    for recipe, index in zip(recipes, divmod(code, 5)):
                        a, b, *_ = archive()[key[1], recipe, index + 1]
                        trace = {"recipe": recipe, "seed": index + 1, "early": a}
                        if y >= 0:
                            trace["terminal"] = b
                        desc["traces"].append(trace)
        if show:
            show(desc)
    if (
        until is None
        and suite == "zoo"
        and not math.isclose(env.seconds, record["serial_seconds"], rel_tol=1e-12)
    ):
        raise ValueError("time ledger mismatch")
    if until is None and suite == "live":
        t = record["device_ns"]
        if (
            len(t) != count
            or sum(t1 + t3 for t1, _, t3, _ in t) != record["clock_ns"][2]
            or sum(t2 + t4 for _, t2, _, t4 in t) != record["clock_ns"][3]
        ):
            raise ValueError("device ledger mismatch")
        if any((y == -1) != (v[2:] == [0, 0]) for v, (_, _, y, _) in zip(t, record["events"])):
            raise ValueError("inconsistent charge")


def confidence(arm):
    """Reconstruct the intersection over exactly the registered looks."""
    e = arm.evidence
    if arm.kind in ("fixed", "group"):
        lo, hi = 0.0, 1.0
        for n, total in arm.looks:
            a, b = fixed_interval(n, total, arm.error)
            lo, hi = max(lo, a), min(hi, b)
        return lo, hi
    if arm.kind != "mixture":
        return e.interval()

    def lower(reverse):
        left, right = 0.0, 1.0
        path = [2 - y if reverse else y for y in arm.history]
        for _ in range(30):
            t = (left + right) / 2
            if mixture_peak(path, t) >= e.cut:
                left = t
            else:
                right = t
        return left

    return lower(False), 1 - lower(True)


def audit(record, method, until=None, recorded=False, show=False):
    history = []
    ctrl = replay(
        record, method, until, verify_plans=not recorded, show=history.append if show else None
    )
    detail = []
    inspect_inputs(record, until, detail.append if show else None)
    if show:
        for event, src in zip(history, detail):
            print(canonical({"disclosed": src, "controller": event}))
    return {
        "verified": "recorded plan and statistical gate"
        if recorded
        else "recomputed plans, actions and statistical gate",
        "question": record["key"],
        "method": method.name,
        "settled": ctrl.steps,
        "cost": ctrl.budget - ctrl.left,
        "budget": ctrl.budget,
        "claims": ctrl.claims if until else ctrl.finish()["claims"],
        "confidence": [confidence(a) for a in ctrl.arms],
        "prefix_only": until is not None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("synthetic", "zoo", "live"))
    p.add_argument("task")
    p.add_argument("replicate", type=int)
    p.add_argument("--method", default="finite")
    p.add_argument("--until", type=int)
    p.add_argument("--show", action="store_true")
    p.add_argument(
        "--recorded",
        action="store_true",
        help="accept saved plan coefficients, recompute all coins, evidence and stopping",
    )
    args = p.parse_args()
    m = next((m for m in lineup() if m.name == args.method), None)
    if m is None:
        p.error("unknown policy")
    for record in stream(args.panel, m):
        if record["key"] == [args.panel, args.task, args.replicate]:
            print(json.dumps(audit(record, m, args.until, args.recorded, args.show), indent=2))
            return
    p.error("unknown question")


if __name__ == "__main__":
    main()
