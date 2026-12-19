"""Use only pilot IDs for fitting. Separate inventory, evaluation and replay phases."""

import argparse
import csv
import io
import math
import tarfile
from collections import defaultdict
from itertools import product
from pathlib import Path

from .benchmark import payload
from .common import DATA, WORK, atomic, category, digest
from .common import SPEC as PRIMARY
from .deadline import SPEC, boundaries, plan
from .spare_live import (
    PUBLIC,
    SCRATCH,
    checkpoint,
    contract,
    draw,
    read,
    sample_order,
    save_new,
)
from .spare_policy import decide
from .training import timed

BASE = PRIMARY["replay"]
PAIRS = SPEC["archive_pairs"]
PILOT = SPEC["archive_pilot_ids"]
TEST = SPEC["archive_test_ids"]
H = SPEC["archive_screen"]
T = SPEC["archive_endpoint"]
ARCHIVE = WORK / "dqn_zoo/results.tar.gz"
COLUMNS = ["game", "recipe", "seed", "early", "terminal", "early_seconds", "remaining_seconds"]
SUMMARY = DATA / "spare-zoo.csv"


def extract(ids):
    if digest(ARCHIVE) != BASE["archive_sha256"]:
        raise ValueError("wrong archive")
    traces = defaultdict(dict)
    names = sorted({k for comp in PAIRS for k in comp})
    with tarfile.open(ARCHIVE) as stored:
        for recipe in names:
            stream = stored.extractfile(recipe + ".csv")
            for row in csv.DictReader(io.TextIOWrapper(stream)):
                sid = int(row["seed"])
                if sid not in ids:
                    continue
                key = (row["environment_name"], recipe, sid)
                i = int(row["iteration"])
                frames = BASE["training_frames_per_iteration"]
                if i in traces[key] or int(row["frame"]) != i * frames:
                    raise ValueError("duplicate iteration or frame mismatch")
                seconds = BASE["evaluation_frames_per_iteration"] / float(row["eval_frame_rate"])
                if i:
                    seconds += frames / float(row["train_frame_rate"])
                traces[key][i] = (float(row["normalized_return"]), seconds)
    games = sorted({g for g, _, _ in traces})
    if len(games) != BASE["games"] or set(traces) != set(product(games, names, ids)):
        raise ValueError("incomplete archive roster")
    scores = {}
    for key, series in sorted(traces.items()):
        if sorted(series) != list(range(T + 1)):
            raise ValueError("incomplete learning curve")

        def score(j, series=series):
            w = BASE["window"]
            return math.fsum(series[i][0] for i in range(j + 1 - w, j + 1)) / w

        values = (
            score(H),
            score(T),
            math.fsum(series[i][1] for i in range(H + 1)),
            math.fsum(series[i][1] for i in range(H + 1, T + 1)),
        )
        if not all(map(math.isfinite, values)) or min(values[2:]) <= 0:
            raise ValueError("invalid cost or return")
        scores[key] = values
    return scores


def load():
    d = {}
    with SUMMARY.open() as fh:
        for g, a, sid, *z in list(csv.reader(fh))[1:]:
            d[g, a, int(sid)] = tuple(map(float, z))
    if len(d) != BASE["games"] * len(PAIRS) * 2 * 5:
        raise ValueError("invalid trace count")
    return d


def cases(traces):
    return [(g, i) for g in sorted({g for g, _, _ in traces}) for i in range(len(PAIRS))]


def case_id(g, i):
    return f"{g}/{i}"


def cells(traces, g, i, ids):
    a, v = PAIRS[i]
    rows = []
    for left, right in product(ids, repeat=2):
        x, y = traces[g, a, left], traces[g, v, right]
        rows.append(
            (
                category(x[0] - y[0], BASE["margin"]),
                category(x[1] - y[1], BASE["margin"]),
                x[2] + y[2],
                x[3] + y[3],
            )
        )
    return rows


def counts(rows):
    table = [[0] * 3 for _ in range(3)]
    for x, y, *_ in rows:
        table[x][y] += 1
    return table


def pilot(traces):
    output = {}
    for g, i in cases(traces):
        table = counts(cells(traces, g, i, PILOT))
        plans = []
        for b in boundaries():
            row = {}
            for method in SPEC["methods"]:
                rule, cpu, wall = timed(plan, table, b, method)
                row[method] = {"policy": rule, "cpu": cpu, "wall": wall}
            plans.append(row)
        output[case_id(g, i)] = {"counts": table, "plans": plans}
    return output


def rules(archive):
    def stripped(plans):
        return [{m: row[m]["policy"] for m in SPEC["methods"]} for row in plans]

    live = {task: checkpoint(task, "pilot", None) for task in SPEC["live_datasets"]}
    return {
        "acquisition": contract(),
        "archive_code": digest(Path(__file__)),
        "live": {
            k: [v["sha256"], v["nv"], [z[:2] for z in v["pilot"]], stripped(v["plans"])]
            for k, v in live.items()
        },
        "archive": {k: [v["counts"], stripped(v["plans"])] for k, v in archive.items()},
    }


def replay(task, pilot, population):
    runs = []
    for stream, bi, method in sample_order(task):
        key = [task, stream, bi]
        b = list(boundaries())[bi]
        policy = pilot["plans"][bi][method]["policy"]
        runs.append(rollout(key, b, policy, population, method))
    return runs


def rollout(key, b, policy, rows, method):
    entries, coins = [], []
    pos = -1
    cost = 0
    opened = False

    def request(action):
        nonlocal pos, opened, cost
        if action == "extend":
            if not opened:
                raise ValueError("unfunded completion")
        elif action in ("direct", "screen"):
            pos += 1
        else:
            raise ValueError("action mismatch")
        opened = action == "screen"
        cost += 1 + int(action == "direct")
        if cost > 2 * b.n + 1:
            raise ValueError("over cap")
        j = draw(key, "pair", pos, len(rows))
        x, y, c, d = rows[j]
        a, seconds = {"screen": (x, c), "direct": (y, c + d), "extend": (y, d)}[action]
        entries.append([action, j, a, seconds])
        return a

    def uniform(label, j, stop):
        u = draw(key, label, j, stop)
        coins.append([label, j, stop, u])
        return u

    answer, cpu, wall = timed(decide, b, policy, request, uniform)
    return {
        "actions": entries,
        "reject": bool(answer),
        "coins": coins,
        "units": cost,
        "stream": key[1],
        "boundary": key[2],
        "method": method,
        "controller": [cpu, wall],
    }


def run(stage, output):
    if set(TEST) & set(PILOT):
        raise ValueError("overlap")
    if stage == "verify":
        traces = load()
        data = read(output / "archive.json.gz")
        if data["summary"] != digest(SUMMARY) or data["code"] != digest(Path(__file__)):
            raise ValueError("archive revision changed")
        for g, i in cases(traces):
            task = case_id(g, i)
            trained = data["pilots"][task]
            if trained["counts"] != counts(cells(traces, g, i, PILOT)):
                raise ValueError("pilot mismatch")
            reruns = replay(task, trained, cells(traces, g, i, TEST))
            for old, new in zip(data["runs"][task], reruns, strict=True):
                if {**old, "controller": None} != {**new, "controller": None}:
                    raise ValueError("failed replay")
        print("verified", len(data["runs"]), "pairs of methods on games")
        return
    tmp = SCRATCH / "archive"
    p = tmp / "pilots.json.gz"
    lock = tmp / "lock.json"
    if stage == "pilot":
        if not p.exists():
            save_new(p, pilot(extract(PILOT)))
        body = payload(rules(read(p)))
        if lock.exists() and body != lock.read_bytes():
            raise ValueError("pilot changed")
        if not lock.exists():
            atomic(lock, body)
        print("pre-outcome plans", digest(lock))
        return
    fitted = read(p)
    if payload(rules(fitted)) != lock.read_bytes():
        raise ValueError("plan drift")
    traces = extract(PILOT + TEST)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for key, z in sorted(traces.items()):
        writer.writerow([*key, *z])
    blob = out.getvalue().encode()
    if SUMMARY.exists() and SUMMARY.read_bytes() != blob:
        raise ValueError("derived archive changed")
    if not SUMMARY.exists():
        atomic(SUMMARY, blob)
    logs = {}
    for g, i in cases(traces):
        task = case_id(g, i)
        logs[task] = replay(task, fitted[task], cells(traces, g, i, TEST))
    save_new(
        output / "archive.json.gz",
        {
            "pilots": fitted,
            "runs": logs,
            "summary": digest(SUMMARY),
            "code": digest(Path(__file__)),
        },
    )
    print(len(traces), "traces,", len(logs), "comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "evaluate", "verify"])
    p.add_argument("--output", type=Path, default=PUBLIC)
    args = p.parse_args()
    run(args.stage, args.output)
