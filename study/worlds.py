"""Private environments. Their only disclosures are a screen and a funded endpoint.

Do not import this module from a policy. Full traces and timing are accessible
to the evaluator and scorer, never through the controller's observation API.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
from functools import lru_cache

from .common import DATA, SPEC, category, seed
from .training import RECIPES, REG, Pair, read_dataset, score_bin


def truth(m):
    if m > 0.65 + 1e-12:
        return "superior"
    if m < 0.35 - 1e-12:
        return "inferior"
    if 0.35 + 1e-12 < m < 0.65 - 1e-12:
        return "equivalent"
    return "boundary"


def synthetic_keys(dev):
    spec = SPEC["simulation"]
    count = spec["development_questions_per_family" if dev else "test_questions_per_family"]
    return [
        ("development" if dev else "synthetic", family, j)
        for family in spec["families"]
        for j in range(count)
    ]


class Synthetic:
    def __init__(self, key):
        self.key = key
        role, family, _j = key
        root = SPEC["development_seed" if role == "development" else "evaluation_seed"]
        self.params = []
        self.means = []
        self.ties = []
        self.k = 2
        self.rng = []
        for i in range(self.k):
            self.rng.append(random.Random(seed(root, "paths", key, i)))
            gen = random.Random(seed(root, "law", key, i))
            if family == "boundary":
                m = gen.choice([0.35, 0.65])
            elif family == "near":
                m = gen.choice([0.35, 0.5, 0.65]) + gen.choice([-1, 1]) * gen.uniform(0.001, 0.028)
            else:
                m = gen.uniform(0.43, 0.57) if gen.random() < 0.28 else gen.uniform(0.76, 0.98)
                if gen.random() < 0.5:
                    m = 1 - m
            tie = 2 * min(m, 1 - m) * gen.uniform(0.08, 0.95)
            fidelity = gen.uniform(0.86, 0.99)
            tilt = gen.choice([0, 2])
            self.means.append(m)
            self.ties.append(tie)
            self.params.append((m - tie * 0.5, tie, fidelity, tilt))
        self.latent = None
        self.sequence = [0, 0]

    def start(self, i, n):
        if self.sequence[i] != n:
            raise ValueError("training order changed")
        self.sequence[i] += 1
        r = self.rng[i]
        pos, tie, fidelity, tilt = self.params[i]
        u = r.random()
        y = 2 if u < pos else int(u < pos + tie)
        self.latent = y
        family = self.key[1]
        if family == "noisy":
            x = tilt if r.random() < 0.83 else r.randrange(3)
        else:
            x = 2 - y if family == "reversal" else y
            if r.random() > fidelity:
                x = r.randrange(3)
        if family == "persistent":
            # Five closely related checkpoint reports, one registered vote.
            path = [x]
            for _ in range(4):
                path.append(path[-1] if r.random() < 0.96 else r.randrange(3))
            self.path = tuple(path)
            x = sorted(path)[2]
        return x

    def finish(self):
        return self.latent


@lru_cache(maxsize=1)
def archive():
    records = {}
    with (DATA / "zoo.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["game"], row["recipe"], int(row["seed"]))
            if key in records:
                raise ValueError("duplicate trace")
            records[key] = tuple(
                map(
                    float,
                    (row["early"], row["terminal"], row["early_seconds"], row["remaining_seconds"]),
                )
            )
    if len(records) != 57 * 3 * 5:
        raise ValueError("bad archive size")
    return records


def games():
    return sorted({g for g, _, _ in archive()})


def zoo_keys():
    return [("zoo", g, j) for g in games() for j in range(SPEC["replay"]["streams_per_game"])]


def zoo_cell(game, i, a, b):
    recipe, base = SPEC["replay"]["comparisons"][i]
    ra, rb = archive()[game, recipe, a], archive()[game, base, b]
    lo, hi = SPEC["replay"]["margin"], SPEC["replay"]["margin"]
    return (category(ra[0] - rb[0], lo), category(ra[1] - rb[1], hi), ra[2] + rb[2], ra[3] + rb[3])


@lru_cache(maxsize=200)
def population(game, i):
    return tuple(zoo_cell(game, i, a, b) for a in range(1, 6) for b in range(1, 6))


class Replay:
    def __init__(self, key):
        self.key = key
        self.k = 2
        self.game = key[1]
        self.streams = [
            random.Random(seed(SPEC["evaluation_seed"], "paths", key, i)) for i in range(2)
        ]
        self.pop = [population(self.game, i) for i in range(2)]
        self.sequence = [0, 0]
        self.entries = []
        self.seconds = 0.0

    def start(self, i, n):
        if self.sequence[i] != n:
            raise ValueError("training order changed")
        self.sequence[i] += 1
        j = self.streams[i].randrange(25)
        self.entries.append(j)
        x, self.latent, cost, self.remainder = self.pop[i][j]
        self.seconds += cost
        return x

    def finish(self):
        self.seconds += self.remainder
        return self.latent


def live_keys():
    return [("live", name, 0) for name in REG["tasks"]]


@lru_cache(maxsize=2)
def dataset(name):
    return read_dataset(name)


class Live:
    """A real training transaction, including a checkpoint at step eight."""

    def __init__(self, key):
        self.key = key
        self.k = 1
        self.name = key[1]
        self.data = dataset(self.name)
        self.recipe = recipe_for(self.name)
        self.stream = random.Random(seed(SPEC["evaluation_seed"], "paths", key, 0))
        self.entries = []
        self.snapshot = None

    def start(self, i, n):
        if i != 0 or n != len(self.entries):
            raise ValueError("training order changed")
        self.snapshot = None
        index = self.stream.randrange(REG["roster"])
        pair = Pair(self.data, index, self.recipe)
        a = pair.advance(REG["screen"])
        self.snapshot = pair.checkpoint()
        self.entries.append([index, *a])
        return score_bin(a, self.data.nvalid)

    def finish(self):
        pair = Pair.restore(self.data, self.recipe, self.snapshot)
        self.snapshot = None
        b = pair.advance(REG["end"])
        self.entries[-1].extend(b)
        return score_bin(b, self.data.nvalid)


def recipe_for(name):
    return RECIPES[REG["tasks"].index(name) % len(RECIPES)]


@lru_cache(maxsize=1)
def census():
    with gzip.open(DATA / "census.json.gz", "rt") as f:
        return json.load(f)


def live_population(name):
    entry = census()[name]
    nv = entry["validation"]
    return [(score_bin(r[:2], nv), score_bin(r[2:], nv)) for r in entry["pairs"]]


def roster_summary(pop):
    return sum(r[1] for r in pop) / (2 * len(pop)), sum(r[1] == 1 for r in pop) / len(pop)


def truth_after(key):
    if key[0] == "zoo":
        rows = [roster_summary(population(key[1], i)) for i in range(2)]
    elif key[0] == "live":
        rows = [roster_summary(live_population(key[1]))]
    else:
        world = Synthetic(key)
        return world.means, world.ties
    return [r[0] for r in rows], [r[1] for r in rows]


def source(key):
    if key[0] == "zoo":
        return Replay(key)
    if key[0] == "live":
        return Live(key)
    if key[0] in ("development", "synthetic"):
        return Synthetic(key)
    raise ValueError("unknown experiment")
