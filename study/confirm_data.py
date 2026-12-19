"""Load the final untouched tasks. No training outcomes or pilot data are needed here."""

import csv
import json
import re

import numpy as np

from .common import ROOT, WORK, digest, seed
from .training import RECIPES, REG, Dataset

SPEC = json.loads((ROOT / "study/confirmation.json").read_text())
NAMES = SPEC["arff"] + SPEC["aeon"]


def recipe(name):
    return RECIPES[NAMES.index(name) % len(RECIPES)]


def arff(source):
    lines = source.read_text(errors="strict").splitlines()
    attributes = [z.strip().split(maxsplit=2) for z in lines if re.match(r"^@attribute\s", z, re.IGNORECASE)]
    after = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data") + 1
    rows = [
        row
        for row in csv.reader(
            (q for q in lines[after:] if q.strip() and not q.lstrip().startswith("%")),
            quotechar="'",
            skipinitialspace=True,
        )
    ]
    cells = np.asarray([[u.strip().strip("'").strip('"') for u in row] for row in rows])
    if cells.ndim != 2 or cells.shape[1] != len(attributes):
        raise ValueError(f"ARFF shape {source.name}")
    return cells, [
        z[-1].strip().lower() in {"real", "numeric", "integer", "continuous"} for z in attributes
    ]


def tabular(name):
    root = WORK / "arff/classification"
    sources = (
        [root / (name + ".arff")]
        if name != "spect"
        else [root / "spect.train.arff", root / "spect.test.arff"]
    )
    data = [arff(path) for path in sources]
    raw = np.vstack([x for x, _ in data])
    numeric = data[0][1]
    target = 0 if name in ("wine", "spect") else len(numeric) - 1
    if name == "bridges.version1":
        good = raw[:, target] != "?"
        if (~good).sum() != 2:
            raise ValueError("bridges labels changed")
        raw = raw[good]
    if (raw[:, target] == "?").any():
        raise ValueError("unexpected missing target")
    features = []
    for j, continuous in enumerate(numeric):
        if j == target or (name == "bridges.version1" and j == 0):
            continue
        column = raw[:, j]
        if continuous:
            values = np.where(column == "?", "nan", column).astype(float)
        else:
            _, values = np.unique(column, return_inverse=True)
        features.append(values)
    x = np.column_stack(features)
    if name == "spect":
        idx = np.arange(len(x))
        n = len(data[0][0])
    else:
        idx = np.random.default_rng(seed("split-v1", name)).permutation(len(x))
        n = len(x) - min(REG["validation_cap"], int(len(x) * REG["validation_fraction"]))
    return x[idx], raw[idx, target], n, sources


def series(name):
    folder = WORK / "aeon/aeon/datasets/data" / name
    sources = [folder / f"{name}_{part}.ts" for part in ("TRAIN", "TEST")]
    features, labels = [], []
    for i, source in enumerate(sources):
        values = source.read_text().splitlines()
        after = next(j for j, line in enumerate(values) if line.strip().lower() == "@data") + 1
        for line in values[after:]:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            *channels, label = line.split(":")
            if not label.strip() or not channels:
                raise ValueError("bad series row")
            row = []
            for ch in channels:
                signal = np.asarray([float(x) for x in ch.split(",")])
                row.extend(
                    np.interp(np.linspace(0, len(signal) - 1, 16), np.arange(len(signal)), signal)
                )
            features.append(row)
            labels.append(label.strip())
        if not i:
            n = len(features)
    return np.asarray(features), np.asarray(labels), n, sources


def dataset(name):
    if name not in NAMES:
        raise ValueError("outside the confirmation roster")
    x, target, n, files = (tabular if name in SPEC["arff"] else series)(name)
    x = np.array(x, dtype=float)
    observed = np.isfinite(x[:n]).any(axis=0)
    x[:, ~observed] = 0
    x = np.nan_to_num(x - np.nanmean(x[:n], axis=0))
    x = np.clip(x / np.maximum(1e-8, x[:n].std(axis=0)), -5, 5)
    labels, y = np.unique(target, return_inverse=True)
    if not np.isfinite(x).all() or len(labels) < 2 or n == 0 or n >= len(y):
        raise ValueError("invalid classification task")
    hashes = {z.name: digest(z) for z in files}
    return Dataset(
        np.ascontiguousarray(x),
        np.ascontiguousarray(y, dtype=np.int32),
        n,
        len(labels),
        name,
        "|".join(hashes.values()),
    ), hashes


if __name__ == "__main__":
    for task in NAMES:
        data, _ = dataset(task)
        print(task, data.x.shape, data.classes, data.nvalid, flush=True)
