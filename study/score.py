"""Post-run audit and reduction. No policies import scores or population truth."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from time import perf_counter, thread_time

from .audit import inspect_inputs
from .benchmark import SUITES, archive_path, keys, revision, stream
from .common import DATA, RESULTS, WORK, atomic, digest
from .controller import unpack
from .trial import replay, score
from .tune import lineup


def csv_bytes(rows):
    out = io.StringIO()
    table = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    return out.getvalue().encode()


def metrics(record, ctrl):
    measures = score(record, ctrl)
    r = record["result"]
    suite, task, rep = record["key"]
    fraction = r["used"] / r["budget"]
    k = len(ctrl.arms)
    correct = measures["correct"]
    any_false = measures["false"]
    ties = measures["ties"]
    acpu, awall, ecpu, ewall, overall = [x * 1e-9 for x in record["clock_ns"]]
    if any(v < 0 or not math.isfinite(v) for v in (acpu, awall, ecpu, ewall, overall)):
        raise ValueError("invalid clock")
    if suite == "synthetic":
        device = float(r["used"])  # Logical units only.
        elapsed = overall  # Simulator wall time. Do not add seconds to logical units.
    elif suite == "zoo":
        device = record["serial_seconds"]  # Modeled occupancy from recorded frame rates.
        elapsed = device + awall
    else:
        device = ecpu  # Single-thread live CPU time.
        elapsed = overall
    full = r["extensions"]
    mean_p = 0.0
    mixed = 0
    for i, a in enumerate(ctrl.arms):
        if a.counts.n != sum(ev[0] == i for ev in record["events"]):
            raise ValueError("seed count mismatch")
    probs = [None] * k
    it = iter(record["plans"])
    plan = next(it, None)
    for j, (i, x, _, _) in enumerate(record["events"]):
        if plan and plan[0] == j:
            probs[i] = plan[2:5]
            plan = next(it, None)
        p = probs[i][x] / 65536
        mean_p += p
        mixed += p < 1
    answers = r["answers"]
    active = [s not in ("unresolved", "conflict") for s in answers]
    return {
        "suite": suite,
        "task": task,
        "rep": rep,
        "method": record["method"],
        "correct": correct,
        "false": any_false,
        "coverage": measures["coverage"],
        "resolved": measures["resolved"],
        "partial": int(any(active) and not all(active)),
        "conflict": int("conflict" in answers),
        "exhausted": int(r["exhausted"]),
        "early25": int(correct and fraction <= 0.25),
        "early50": int(correct and fraction <= 0.50),
        "early75": int(correct and fraction <= 0.75),
        "n_claimed": sum(active),
        "wrong_claims": sum(a != t and ok for a, t, ok in zip(answers, measures["truths"], active)),
        "actual": r["used"],
        "budget": r["budget"],
        "charged": measures["charged"],
        "starts": r["starts"],
        "extends": full,
        "skips": r["starts"] - full,
        "switches": r["switches"],
        "mean_probability": mean_p / r["starts"],
        "mixed": mixed,
        "device": device,
        "controller_cpu": acpu,
        "controller_elapsed": awall,
        "executor_cpu": ecpu,
        "executor_elapsed": ewall,
        "runner_elapsed": overall,
        "elapsed": elapsed,
        "total": (ecpu if suite == "synthetic" else device) + acpu,
        "tie_rate": sum(ties) / k,
        "truth": "|".join(measures["truths"]),
        "answers": "|".join(answers),
        "means": "|".join(map(str, measures["means"])),
        "ties": "|".join(map(str, ties)),
    }


def check_revision(locked, actual):
    """Only the exact reviewed source transition may replay the archived trials."""
    if locked == actual:
        return
    if set(locked) != set(actual):
        raise ValueError("acquisition file set changed")
    delta = {k: [v, actual[k]] for k, v in locked.items() if actual[k] != v}
    known = json.loads((DATA / "reviewed-replay.json").read_text())
    if delta != known["source_digests_before_and_after"]:
        raise ValueError("unreviewed change to acquisition sources")


def verify_support(record):
    """Check every bin and possible terminal label, including unvisited branches."""
    error = 0.0
    for _, _, *raw in record["plans"]:
        if any(type(u) is not int or not 1 <= u <= 65536 for u in raw[:3]):
            raise ValueError("propensity is not on the exact coin grid")
        decision = unpack(raw)
        for x, p in enumerate(decision.propensity):
            skip = decision.observe(x, None) if p < 1 else (0.0, 0.0)
            for y in (0.0, 0.5, 1.0):
                measured = decision.observe(x, y)
                for bet, a, b, g in zip((decision.up, decision.down), (y, 1 - y), measured, skip):
                    if not (
                        b > 0 and math.isfinite(b) and (p == 1 or (g > 0 and math.isfinite(g)))
                    ):
                        raise ValueError("lost branch support")
                    error = max(
                        error, abs(p * b + (1 - p) * g - (1 + bet.stake * (a - bet.target)))
                    )
    if error > 1e-11:
        raise ValueError("betting identity changed")
    return error


def reduce(suite, strict=False, subset=None):
    contract = json.loads((RESULTS / "raw" / suite / "contract.json").read_text())
    check_revision(contract["sources"], revision())
    if suite == "zoo" and contract["archive"] != digest(DATA / "zoo.csv"):
        raise ValueError("acquisition drift")
    panel = keys(suite)
    rows = []
    for m in lineup():
        if subset is not None and m.name not in subset:
            continue
        start = perf_counter()
        cpu = thread_time()
        records = []
        worst = 0.0
        blocks = 0
        for key, r in zip(panel, stream(suite, m), strict=True):
            if list(key) != r["key"]:
                raise ValueError("unexpected or missing question")
            ctrl = replay(r, m, verify_plans=strict)
            inspect_inputs(r)
            worst = max(worst, verify_support(r))
            blocks += len(r["plans"])
            records.append(metrics(r, ctrl))
        print(
            suite,
            m.name,
            len(records),
            "elapsed",
            round(perf_counter() - start, 2),
            "CPU",
            round(thread_time() - cpu, 2),
            flush=True,
        )
        rows.extend(records)
        if strict:
            atomic(
                WORK / "verify" / suite / (m.name + ".json"),
                json.dumps(
                    {
                        "sha256": digest(archive_path(suite, m)),
                        "count": len(records),
                        "exact_plans": True,
                        "blocks": blocks,
                        "max_identity_error": worst,
                        "observations": sum(r["starts"] for r in records),
                        "claims": sum(r["n_claimed"] for r in records),
                    },
                    sort_keys=True,
                ).encode(),
            )
    if subset is None:
        body = csv_bytes(rows)
        dest = RESULTS / (suite + ".csv.gz")
        if dest.exists() and gzip.decompress(dest.read_bytes()) != body:
            raise ValueError("published metrics differ")
        if not dest.exists():
            atomic(dest, gzip.compress(body, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument(
        "--strict", action="store_true", help="also regenerate every planner output"
    )
    parser.add_argument("--methods", nargs="+", help="check a subset, no CSV output")
    a = parser.parse_args()
    reduce(a.suite, a.strict, a.methods)
