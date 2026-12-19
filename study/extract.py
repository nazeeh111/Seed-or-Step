"""Reduce DQN Zoo to registered checkpoint summaries. Do not feed this file to policies."""

import csv
import io
import math
import tarfile
from collections import defaultdict

from .common import DATA, SPEC, WORK, atomic, digest


def extract(archive, dest):
    r = SPEC["replay"]
    if digest(archive) != r["archive_sha256"]:
        raise ValueError("wrong DQN Zoo release")
    names = {k for comp in r["comparisons"] for k in comp}
    traces = defaultdict(dict)
    with tarfile.open(archive) as stored:
        for recipe in sorted(names):
            stream = stored.extractfile(recipe + ".csv")
            for row in csv.DictReader(io.TextIOWrapper(stream)):
                i = int(row["iteration"])
                key = (row["environment_name"], recipe, int(row["seed"]))
                if i in traces[key] or int(row["frame"]) != i * r["training_frames_per_iteration"]:
                    raise ValueError("overlap or frame mismatch")
                seconds = r["evaluation_frames_per_iteration"] / float(row["eval_frame_rate"])
                if i:
                    seconds += r["training_frames_per_iteration"] / float(row["train_frame_rate"])
                traces[key][i] = (float(row["normalized_return"]), seconds)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["game", "recipe", "seed", "early", "terminal", "early_seconds", "remaining_seconds"]
    )
    games = {g for g, _, _ in traces}
    if len(games) != r["games"] or set(traces) != {
        (g, k, s) for g in games for k in names for s in range(1, 6)
    }:
        raise ValueError("roster mismatch")
    for key, rows in sorted(traces.items()):
        if sorted(rows) != list(range(r["end"] + 1)):
            raise ValueError("incomplete curve")

        def score(t, rows=rows):
            return math.fsum(rows[j][0] for j in range(t - r["window"] + 1, t + 1)) / r["window"]

        left = math.fsum(rows[j][1] for j in range(r["screen"] + 1))
        rest = math.fsum(rows[j][1] for j in range(r["screen"] + 1, r["end"] + 1))
        fields = [score(r["screen"]), score(r["end"]), left, rest]
        if not all(map(math.isfinite, fields)) or min(left, rest) <= 0:
            raise ValueError("missing measurement")
        writer.writerow([*key, *fields])
    raw = out.getvalue().encode()
    if dest.exists() and dest.read_bytes() != raw:
        raise ValueError("existing derived data changed")
    if not dest.exists():
        atomic(dest, raw)
    print(len(traces), "traces", digest(dest))


if __name__ == "__main__":
    extract(WORK / "dqn_zoo/results.tar.gz", DATA / "zoo.csv")
