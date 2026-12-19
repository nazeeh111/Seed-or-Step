"""Select baseline configurations on a disjoint development stream only."""

import argparse
import gzip
import json
from dataclasses import asdict
from time import perf_counter_ns, thread_time_ns

from .common import DATA, WORK, atomic
from .designs import Method
from .fast import kernel
from .trial import classify, run
from .worlds import synthetic_keys, truth_after


def candidates():
    return {
        "fixed": [
            Method("fixed", "fixed", tuning=s)
            for s in ((0.5, 0.5), (0.75, 0.75), (1.0, 1.0), (0.75, 1.25), (1.25, 0.75))
        ],
        "group": [
            Method("group", "group", tuning=grid)
            for grid in (
                (0.5, 1.0, 1.5, 2.0),
                (0.375, 0.75, 1.0, 1.25, 1.625, 2.0),
                (0.75, 1.0, 1.25, 2.0),
                (0.5, 1.0, 2.0),
            )
        ],
        "full": [
            Method("full", "full", stake=stake, block=block)
            for stake, block in ((0.5, 8), (0.8, 8), (1.0, 8), (1.25, 8), (1.0, 1), (0.75, 4))
        ],
        "mixture": [
            Method("mixture", "mixture", schedule=s) for s in ("cycle", "boundary", "finish")
        ],
        "constant": [
            Method("constant", "constant", tuning=(p,)) for p in (0.25, 0.5, 0.75, 0.9, 1.0)
        ],
        "challenge": [
            Method("challenge", "challenger", tuning=t)
            for t in ((0.9, 0.6), (0.7, 0.35), (1.15, 0.7))
        ],
        "agent": [
            Method("agent", "agent", schedule="finish", block=16, tuning=(draws, weight))
            for draws, weight in ((24, 0.12), (48, 0.03))
        ],
    }


def fit(group, options):
    kernel()
    scores = []
    for j, m in enumerate(options):
        dest = WORK / "tuning-v2" / (group + f"-{j}.json")
        if dest.exists():
            data = json.loads(dest.read_text())
            if data["config"] != json.loads(json.dumps(asdict(m))) or len(data["questions"]) != len(
                synthetic_keys(True)
            ):
                raise ValueError("stale development run")
        else:
            rows = []
            w, c = perf_counter_ns(), thread_time_ns()
            for key in synthetic_keys(True):
                record, _ = run(key, m, collect=False)
                r = record["result"]
                correct, false, _, _ = classify(r, truth_after(key)[0])
                rows.append([correct, false, r["used"], r["used"] if correct else r["budget"]])
            data = {
                "config": asdict(m),
                "questions": rows,
                "cpu_ns": thread_time_ns() - c,
                "elapsed_ns": perf_counter_ns() - w,
            }
            atomic(dest, json.dumps(data, sort_keys=True).encode())
        success, wrong, actual, charged = map(sum, zip(*data["questions"]))
        scores.append((success, -wrong, -charged, -actual))
        print(group, j, scores[-1], round(data["cpu_ns"] / 1e9, 3), flush=True)
    return scores.index(max(scores)), scores


def unpack_method(row):
    return Method(**{**row, "tuning": tuple(row["tuning"])})


def lineup():
    data = json.loads((DATA / "selection.json").read_text())
    return [unpack_method(d) for d in data["methods"]]


def lock(groups):
    grid = {}
    winners = []
    for key, options in groups.items():
        selected, scores = fit(key, options)
        winners.append(options[selected])
        grid[key] = {
            "options": [asdict(m) for m in options],
            "scores": scores,
            "selected": selected,
        }
    strongest = max(("full", "group", "mixture"), key=lambda key: max(grid[key]["scores"]))
    more = [
        Method("matched", "full"),
        Method("race", "mixture", schedule="boundary"),
        Method("variance", "variance"),
        Method("rollout", "rollout"),
        Method("stationary", "stationary"),
        Method("last", "last"),
        Method("finite", "finite"),
        Method("full_end", "full", stop=False),
        Method("finite_end", "finite", stop=False),
        Method("finite_split", "finite", schedule="split"),
        Method("finite_block", "finite", schedule="block"),
    ]
    # Identical full controls retain distinct names to expose timing noise.
    roster = winners + more
    info = {
        "methods": [asdict(m) for m in roster],
        "strongest_full": strongest,
        "development": grid,
    }
    dest = DATA / "selection.json"
    body = (json.dumps(info, sort_keys=True, indent=2) + "\n").encode()
    if dest.exists() and body != dest.read_bytes():
        raise ValueError("development selection drift")
    atomic(dest, body)
    # Development logs include every candidate, without publishing scratch state.
    bank = {
        k: [
            json.loads((WORK / "tuning-v2" / (k + f"-{j}.json")).read_text()) for j in range(len(v))
        ]
        for k, v in groups.items()
    }
    raw = (json.dumps(bank, sort_keys=True, separators=(",", ":")) + "\n").encode()
    evidence = DATA / "development.json.gz"
    if not evidence.exists():
        atomic(evidence, gzip.compress(raw, mtime=0))
    else:
        saved = json.loads(gzip.decompress(evidence.read_bytes()))
        for k, rows in bank.items():
            if [r["questions"] for r in rows] != [r["questions"] for r in saved[k]]:
                raise ValueError("development decisions changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="*")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    cohorts = candidates()
    if args.lock:
        lock(cohorts)
    else:
        for g in args.groups or cohorts:
            fit(g, cohorts[g])
