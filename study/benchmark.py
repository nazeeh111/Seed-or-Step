"""Checkpointed acquisition and packaging. Run as python -m study.benchmark."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import subprocess
from dataclasses import asdict
from functools import lru_cache
from time import perf_counter_ns, thread_time_ns

from seedstep.session import canonical

from .common import DATA, RESULTS, ROOT, WORK, atomic, digest, seed
from .fast import kernel
from .training import REG, Pair, library
from .trial import parameters, replay, run
from .tune import lineup
from .worlds import dataset, live_keys, recipe_for, synthetic_keys, zoo_keys

SUITES = ("synthetic", "zoo", "live")
CHECKPOINTS = WORK / "checkpoints"


def keys(suite):
    if suite == "synthetic":
        return synthetic_keys(False)
    if suite == "live":
        return live_keys()
    if suite == "zoo":
        return zoo_keys()
    raise ValueError("unknown panel")


def methods_for(key, methods):
    # Interleave policies in reproducibly randomized order within a question.
    a = list(methods)
    random.Random(seed("run-order", key)).shuffle(a)
    return a


def payload(data):
    return (canonical(data) + "\n").encode()


def envelope(obj):
    return {"sha256": hashlib.sha256(payload(obj)).hexdigest(), "record": obj}


def checked(bundle):
    record = bundle["record"]
    if envelope(record) != bundle:
        raise ValueError("corrupt record")
    return record


@lru_cache(maxsize=1)
def revision():
    # Code affecting observations, acquisition and configuration. Statistics and prose
    # can be rebuilt separately without invalidating completed training jobs.
    paths = list((ROOT / "seedstep").glob("*.py"))
    paths.extend(
        ROOT / "study" / name
        for name in (
            "protocol.json",
            "agents.py",
            "benchmark.py",
            "extract.py",
            "tune.py",
            "common.py",
            "controller.py",
            "designs.py",
            "fast.py",
            "gates.py",
            "opportunity.cpp",
            "rollout.cpp",
            "train.cpp",
            "training.py",
            "trial.py",
            "worlds.py",
            "challenger.py",
        )
    )
    paths.append(DATA / "selection.json")
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def setup(suite):
    kernel()
    from .agents import evaluator

    evaluator()
    if suite == "live":
        library()
        commit = subprocess.check_output(
            ["git", "-C", str(WORK / "arff"), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != REG["commit"]:
            raise ValueError("wrong training data revision")
        for name in REG["tasks"]:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(WORK / "arff"),
                    "diff",
                    "--exit-code",
                    "HEAD",
                    "--",
                    f"classification/{name}.arff",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )


def checkpoint(key, name, root=CHECKPOINTS):
    return root / key[0] / key[1] / f"{key[2]:04}-{name}.json.gz"


def restore(path, key, method):
    row = checked(json.loads(gzip.decompress(path.read_bytes())))
    if row["key"] != list(key) or row["method"] != method.name:
        raise ValueError("wrong checkpoint")
    # Verify the previous stop against observations before considering a retry.
    replay(row, method, verify_plans=False)
    return row


def write_checkpoint(dest, record):
    if dest.exists():
        raise FileExistsError(dest)
    atomic(dest, gzip.compress(payload(envelope(record)), compresslevel=4, mtime=0))


def acquire(suite, shard=0, shards=1, root=CHECKPOINTS):
    if not (0 <= shard < shards):
        raise ValueError("invalid shard")
    setup(suite)
    methods = lineup()
    panel = keys(suite)
    metadata = {
        "version": 1,
        "sources": revision(),
        "panel": suite,
        "designs": [asdict(m) for m in methods],
        "count": len(panel),
    }
    if suite == "zoo":
        metadata["archive"] = digest(DATA / "zoo.csv")
    marker = root / suite / "contract.json"
    raw = payload(metadata)
    if marker.exists():
        if marker.read_bytes() != raw:
            raise ValueError("changed acquisition contract. Isolate the new study")
    else:
        marker.parent.mkdir(parents=True, exist_ok=True)
        # All workers require byte-identical contracts.
        try:
            with marker.open("xb") as f:
                f.write(raw)
        except FileExistsError:
            if marker.read_bytes() != raw:
                raise
    chosen = panel[shard::shards]
    start = perf_counter_ns()
    for i, key in enumerate(chosen):
        for method in methods_for(key, methods):
            dest = checkpoint(key, method.name, root)
            if dest.exists():
                restore(dest, key, method)
                continue
            # A complete temporary checkpoint may have survived an interruption.
            partial = dest.with_name(dest.name + ".part")
            if partial.exists():
                restore(partial, key, method)
                partial.replace(dest)
                continue
            record, ctrl = run(key, method)
            if ctrl.left < 0 or record["result"]["used"] != sum(a.spent for a in ctrl.arms):
                raise AssertionError("budget ledger mismatch")
            write_checkpoint(dest, record)
        if i % 5 == 0 or suite == "live" or i + 1 == len(chosen):
            print(
                suite,
                shard,
                i + 1,
                len(chosen),
                key[1],
                round((perf_counter_ns() - start) / 1e9, 2),
                flush=True,
            )


def collect_census(root=CHECKPOINTS):
    """Enforce completion of all prospective runs before computing finite truth."""
    methods = lineup()
    for key in live_keys():
        for m in methods:
            restore(checkpoint(key, m.name, root), key, m)
    setup("live")
    output = {}
    for key in live_keys():
        name = key[1]
        data = dataset(name)
        dest = root / "truth" / (name + ".json")
        if dest.exists():
            row = checked(json.loads(dest.read_text()))
            if row["source"] != data.source_hash or len(row["pairs"]) != REG["roster"]:
                raise ValueError("inconsistent census")
        else:
            w, c = perf_counter_ns(), thread_time_ns()
            pairs = []
            for j in range(REG["roster"]):
                pair = Pair(data, j, recipe_for(name))
                early = pair.advance(REG["screen"])
                final = pair.advance(REG["end"])
                pairs.append([*early, *final])
            row = {
                "source": data.source_hash,
                "validation": data.nvalid,
                "training": data.ntrain,
                "recipe": recipe_for(name),
                "pairs": pairs,
                "cpu_ns": thread_time_ns() - c,
                "wall_ns": perf_counter_ns() - w,
            }
            atomic(dest, payload(envelope(row)))
        # Resume path versus the independent uninterrupted pass at every paid action.
        for method in methods:
            raw = restore(checkpoint(key, method.name, root), key, method)
            for j, *obs in raw["origin"]:
                if obs != row["pairs"][j][: len(obs)]:
                    raise ValueError(f"resume drift {name} {j}")
        output[name] = row
        print("verified", name, flush=True)
    target = DATA / "census.json.gz"
    if target.exists():
        prior = json.loads(gzip.decompress(target.read_bytes()))
        for name, record in output.items():
            if prior[name]["pairs"] != record["pairs"]:
                raise ValueError("census disagrees with published reference")
        print("Census matches. Existing acquisition timings retained.")
    else:
        atomic(target, gzip.compress(payload(output), mtime=0))


def archive_path(suite, method):
    return RESULTS / "raw" / suite / (method.name + ".jsonl.gz")


def stream(suite, method):
    with gzip.open(archive_path(suite, method), "rt") as f:
        for line in f:
            yield checked(json.loads(line))


def publish(suite, root=CHECKPOINTS):
    """Bundle the actual registered runs locally. Never silently replace an archive."""
    meta = json.loads((root / suite / "contract.json").read_text())
    if meta["sources"] != revision():
        raise ValueError("acquisition sources changed")
    for method in lineup():
        path = archive_path(suite, method)
        chunks = []
        for key in keys(suite):
            p = checkpoint(key, method.name, root)
            r = checked(json.loads(gzip.decompress(p.read_bytes())))
            if (
                r["parameters"] != list(parameters(key, 1 if suite == "live" else 2))
                or r["key"] != list(key)
                or r["method"] != method.name
            ):
                raise ValueError("wrong key or design")
            chunks.append(payload(envelope(r)))
        raw = b"".join(chunks)
        if path.exists():
            if gzip.decompress(path.read_bytes()) != raw:
                raise ValueError("different existing study. Use a new checkout for fresh timings")
        else:
            atomic(path, gzip.compress(raw, compresslevel=7, mtime=0))
        print(suite, method.name, len(chunks), digest(path), flush=True)
    atomic(RESULTS / "raw" / suite / "contract.json", payload(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("acquire", "census", "bundle"))
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    a = parser.parse_args()
    if a.mode == "acquire":
        acquire(a.suite, a.shard, a.shards)
    elif a.mode == "census" and a.suite == "live":
        collect_census()
    elif a.mode == "bundle":
        publish(a.suite)
    else:
        parser.error("census applies to live only")
