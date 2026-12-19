"""Prospective test, durable checkpoints and post-decision census of new training tasks."""

import argparse
import gzip
import json
import random
import subprocess
from functools import cache
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .benchmark import checked, envelope, payload
from .common import RESULTS, ROOT, WORK, atomic, digest, seed
from .deadline import SPEC, boundaries, plan
from .spare_policy import decide
from .training import RECIPES, REG, Dataset, Pair, library, score_bin, timed

SCRATCH = WORK / "spare-v1"
PUBLIC = RESULTS / "raw" / "spare"
P = SPEC["pilot"]
N = SPEC["test_roster"]
H = SPEC["screen_step"]
T = SPEC["end_step"]


def dataset(name):
    """Deterministic split, ordinal encoding of nominal inputs, train-only scaling."""
    from scipy.io.arff import loadarff

    if name not in SPEC["live_datasets"]:
        raise ValueError("dataset is not registered")
    source = WORK / "arff" / "classification" / (name + ".arff")
    a, _ = loadarff(source)
    target = a.dtype.names[-1]
    if any(v == b"?" for v in a[target]):
        raise ValueError("missing target")
    classes, y = np.unique(a[target], return_inverse=True)
    columns = []
    for key in a.dtype.names[:-1]:
        col = a[key]
        if col.dtype.kind == "S":
            _, col = np.unique(col, return_inverse=True)
        columns.append(col.astype(float))
    x = np.column_stack(columns)
    rng = np.random.default_rng(seed("split-v1", name))
    idx = rng.permutation(len(x))
    nv = min(REG["validation_cap"], int(len(idx) * REG["validation_fraction"]))
    nt = len(idx) - nv
    x = x[idx]
    # In hypothyroid the TBG feature is missing in every record. A feature
    # with no observed training values contributes zero even at validation.
    observed = np.isfinite(x[:nt]).any(axis=0)
    x[:, ~observed] = 0.0
    mean = np.nanmean(x[:nt], axis=0)
    x = np.nan_to_num(x - mean)
    x = np.clip(x / np.maximum(1e-8, x[:nt].std(axis=0)), -5, 5)
    return Dataset(
        np.ascontiguousarray(x),
        np.ascontiguousarray(y[idx], dtype=np.int32),
        nt,
        len(classes),
        name,
        digest(source),
    )


def draw(key, role, i, stop):
    return random.Random(seed(SPEC["seed"], "spare-v1", key, role, i)).randrange(stop)


def sample_order(task):
    sequence = list(product(range(SPEC["paired_streams"]), range(2), SPEC["methods"]))
    random.Random(seed(SPEC["seed"], "interleave", task)).shuffle(sequence)
    return sequence


def start(data, recipe, index, endpoint):
    pair = Pair(data, index, recipe)
    scores = pair.advance(endpoint)
    return list(scores), pair.checkpoint() if endpoint == H else None


def extend(data, recipe, state):
    return list(Pair.restore(data, recipe, state).advance(T)), None


def observe(data, recipe, indices):
    rows = []
    for i in indices:
        (x, state), c1, w1 = timed(start, data, recipe, i, H)
        (y, _), c2, w2 = timed(extend, data, recipe, state)
        rows.append([x, y, c1, w1, c2, w2])
    return rows


def matrix(rows, nv):
    counts = [[0] * 3 for _ in range(3)]
    for x, y, *_ in rows:
        counts[score_bin(x, nv)][score_bin(y, nv)] += 1
    return counts


def precompute(data, recipe):
    pilot = observe(data, recipe, range(P))
    counts = matrix(pilot, data.nvalid)
    plans = []
    for b in boundaries():
        row = {}
        for method in SPEC["methods"]:
            rule, c, w = timed(plan, counts, b, method)
            row[method] = {"policy": rule, "cpu": c, "wall": w}
        plans.append(row)
    return {
        "dataset": data.name,
        "sha256": data.source_hash,
        "nv": data.nvalid,
        "pilot": pilot,
        "plans": plans,
    }


def dispatch(key, b, policy, nv, environment):
    raw, tickets = [], []
    index = -1
    state = None
    cpu = wall = used = 0

    def uniform(label, i, stop):
        value = draw(key, label, i, stop)
        tickets.append([label, i, stop, value])
        return value

    def purchase(action):
        nonlocal state, index, cpu, wall, used
        if action in ("screen", "direct"):
            index += 1
            state = None
        elif action != "extend" or state is None:
            raise ValueError("invalid extension")
        used += 2 if action == "direct" else 1
        if used > 2 * b.n + 1:
            raise ValueError("overspend")
        entry = P + draw(key, "pair", index, N)
        scores, state, c, w = environment(action, entry, state)
        raw.append([action, entry, scores, c, w])
        cpu += c
        wall += w
        return score_bin(scores, nv)

    decision, c, w = timed(decide, b, policy, purchase, uniform)
    return {
        "actions": raw,
        "coins": tickets,
        "reject": bool(decision),
        "units": used,
        "controller": [c - cpu, w - wall],
    }


def collect(data, recipe, pilot):
    def execute(action, entry, state):
        if action == "extend":
            (y, next_state), c, w = timed(extend, data, recipe, state)
        else:
            (y, next_state), c, w = timed(
                start, data, recipe, entry, H if action == "screen" else T
            )
        return y, next_state, c, w

    records = []
    for stream, bi, method in sample_order(data.name):
        key = [data.name, stream, bi]
        b = list(boundaries())[bi]
        policy = pilot["plans"][bi][method]["policy"]
        run = dispatch(key, b, policy, data.nvalid, execute)
        records.append({"stream": stream, "boundary": bi, "method": method, **run})
    return records


def audit(task, pilot, logs, truth):
    """Reconstruct policy state from each visible event and check against the census."""
    nv = pilot["nv"]
    if pilot["dataset"] != task or len(pilot["pilot"]) != P or len(truth) != N:
        raise ValueError("bad census")
    for a, z, *times in pilot["pilot"] + truth:
        if (
            len(a) != 2
            or len(z) != 2
            or len(times) != 4
            or min(times) < 0
            or any(not 0 <= v <= nv for v in a + z)
        ):
            raise ValueError("bad score")
    for (stream, bi, method), record in zip(sample_order(task), logs, strict=True):
        if (stream, bi, method) != (record["stream"], record["boundary"], record["method"]):
            raise ValueError("interleaving changed")
        key = [task, stream, bi]
        b = list(boundaries())[bi]
        policy = pilot["plans"][bi][method]["policy"]
        events = iter(record["actions"])

        def disclosed(action, entry, state, events=events):
            given, pos, y, c, w = next(events)
            ref = truth[entry - P][0 if action == "screen" else 1]
            if given != action or pos != entry or y != ref or min(c, w) < 0:
                raise ValueError("inconsistent training observation")
            if action == "extend" and state != pos:
                raise ValueError("changed seed")
            return y, pos if action == "screen" else None, 0, 0

        result = dispatch(key, b, policy, nv, disclosed)
        if (
            next(events, None) is not None
            or any(result[k] != record[k] for k in ("reject", "coins", "units"))
            or min(record["controller"]) < 0
        ):
            raise ValueError("failed action replay")


@cache
def contract():
    names = [
        "train.cpp",
        "training.py",
        "protocol.json",
        "common.py",
        "spare.json",
        "deadline.py",
        "spare_policy.py",
        "spare_live.py",
    ]
    return {f: digest(ROOT / "study" / f) for f in names}


def checkpoint(task, stage, make, *args):
    path = SCRATCH / stage / f"{task}.json.gz"
    if path.exists():
        row = read(path)
        if row["code"] != contract() or row["task"] != task or row["stage"] != stage:
            raise ValueError("stale checkpoint")
        return row["values"]
    if make is None:
        raise ValueError(f"missing {task}/{stage}")
    values = make(*args)
    row = {"code": contract(), "task": task, "stage": stage, "values": values}
    atomic(path, gzip.compress(payload(envelope(row)), mtime=0))
    if row != read(path):
        raise ValueError("checkpoint verification failed")
    return values


def read(path):
    return checked(json.loads(gzip.decompress(path.read_bytes())))


def save_new(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"would overwrite a different run at {path}")
        return
    atomic(path, gzip.compress(payload(envelope(data)), mtime=0))


def run(stage, output):
    names = SPEC["live_datasets"]
    if len(set(names)) != len(names) or set(names).intersection(REG["tasks"] + REG["development"]):
        raise ValueError("follow-up overlap")
    if stage == "verify":
        source = read(output / "live.json.gz")
        if source["code"] != contract() or set(source["cases"]) != set(names):
            raise ValueError("revision mismatch")
        for task in names:
            audit(task, **source["cases"][task])
        print("Verified", len(names), "tasks with all actions and census values")
        return
    got = subprocess.check_output(
        ["git", "-C", str(WORK / "arff"), "rev-parse", "HEAD"], text=True
    ).strip()
    if got != REG["commit"]:
        raise ValueError("training source changed")
    library()
    start_time = perf_counter_ns()
    cases = {}
    for part in ["pilot", "live", "census"]:
        for i, task in enumerate(names):
            data = dataset(task)
            recipe = RECIPES[i % len(RECIPES)]
            pilot = checkpoint(
                task, "pilot", precompute if stage == "pilot" else None, data, recipe
            )
            if pilot["sha256"] != data.source_hash or pilot["nv"] != data.nvalid:
                raise ValueError("source hash mismatch")
            if part == "pilot":
                continue
            logs = checkpoint(
                task, "live", collect if stage == "live" else None, data, recipe, pilot
            )
            if part == "live":
                print("decisions", task, len(logs), flush=True)
                continue
            truth = checkpoint(task, "census", observe, data, recipe, range(P, P + N))
            audit(task, pilot, logs, truth)
            cases[task] = {"pilot": pilot, "logs": logs, "truth": truth}
            print("census", task, len(truth), flush=True)
        print("complete", part, (perf_counter_ns() - start_time) / 1e9, flush=True)
        if part == stage:
            break
    if stage == "census":
        save_new(output / "live.json.gz", {"code": contract(), "cases": cases})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "live", "census", "verify"])
    p.add_argument("--output", type=Path, default=PUBLIC)
    args = p.parse_args()
    run(args.stage, args.output)
