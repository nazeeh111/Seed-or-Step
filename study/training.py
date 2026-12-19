"""Live experiments. The caller can continue a serialized training state exactly."""

import ctypes as ct
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from .common import ROOT, SPEC, WORK, digest, seed

REG = SPEC["live"]
# Candidate and reference (learning rate, momentum). Assigned by dataset index.
RECIPES = (
    ((0.16, 0.0), (0.025, 0.0)),
    ((0.035, 0.85), (0.1, 0.0)),
    ((0.05, 0.0), (0.05, 0.0)),
)


def compile_cpp(name, source):
    path = ROOT / "study" / source
    output = WORK / "build" / (name + "-" + digest(path)[:16] + ".so")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(path),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(output)
    return output


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(compile_cpp("sgd", "train.cpp")))
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i = ct.c_int
    lib.learn.argtypes = [real, ints, i, i, i, i, ints, i, i, real, real, ct.c_double, ct.c_double]
    lib.learn.restype = i
    return lib


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    ntrain: int
    classes: int
    name: str
    source_hash: str

    @property
    def nvalid(self):
        return len(self.y) - self.ntrain


def read_dataset(name, root=None):
    """Deterministic split, ordinal encoding of nominal inputs, train-only scaling."""
    from scipy.io.arff import loadarff

    if name not in REG["development"] + REG["tasks"]:
        raise ValueError("dataset is not registered")
    source = Path(root or WORK / "arff") / "classification" / (name + ".arff")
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


class Pair:
    """Independent initialization, common minibatches, paired validation set."""

    def __init__(self, data, index, recipe):
        self.data = data
        self.recipe = recipe
        rng = np.random.default_rng(seed("init-v1", data.name, index))
        d, k = data.x.shape[1], data.classes
        h = REG["hidden"]
        if h != 12:
            raise ValueError("network width disagrees with trainer")
        self.weights = np.zeros((2, (d + 1) * h + (h + 1) * k))
        self.weights[:, : d * h] = rng.normal(0, (2 / d) ** 0.5, (2, d * h))
        self.weights[:, (d + 1) * h : (d + 1) * h + h * k] = rng.normal(0, h**-0.5, (2, h * k))
        self.velocity = np.zeros_like(self.weights)
        self.batches = rng.integers(0, data.ntrain, (REG["end"], REG["batch"]), dtype=np.int32)
        self.step = 0

    def advance(self, end):
        if end <= self.step or end > REG["end"]:
            raise ValueError("bad step range")
        d = self.data
        scores = []
        for i, (lr, momentum) in enumerate(self.recipe):
            score = library().learn(
                d.x,
                d.y,
                d.ntrain,
                d.nvalid,
                d.x.shape[1],
                d.classes,
                self.batches[self.step : end],
                REG["batch"],
                end - self.step,
                self.weights[i],
                self.velocity[i],
                lr,
                momentum,
            )
            if not 0 <= score <= d.nvalid:
                raise ArithmeticError("training failed")
            scores.append(score)
        self.step = end
        return tuple(scores)

    def checkpoint(self):
        return (self.weights.tobytes(), self.velocity.tobytes(), self.batches.tobytes(), self.step)

    @classmethod
    def restore(cls, data, recipe, state):
        self = cls.__new__(cls)
        self.data, self.recipe = data, recipe
        w, v, b, self.step = state
        n = (data.x.shape[1] + 1) * REG["hidden"] + (REG["hidden"] + 1) * data.classes
        self.weights = np.frombuffer(w, dtype=np.float64).reshape(2, n).copy()
        self.velocity = np.frombuffer(v, dtype=np.float64).reshape(2, n).copy()
        self.batches = np.frombuffer(b, dtype=np.int32).reshape(REG["end"], REG["batch"]).copy()
        return self


def score_bin(scores, nvalid):
    # 0.02 is exactly one correct classification in 50. Avoid float ties.
    if REG["margin"] != 0.02:
        raise ValueError("update the exact accuracy rule")
    delta = 50 * (scores[0] - scores[1])
    return int(delta > nvalid) - int(delta < -nvalid) + 1


def timed(fn, *args):
    w = perf_counter_ns()
    c = thread_time_ns()
    out = fn(*args)
    return out, thread_time_ns() - c, perf_counter_ns() - w


if __name__ == "__main__":
    library()
    for i, name in enumerate(REG["development"]):
        data = read_dataset(name)
        print(name, data.x.shape, data.nvalid)
        for recipe in RECIPES:
            outcomes = np.zeros((3, 3), dtype=int)
            times = []
            for index in range(20):
                pair = Pair(data, index, recipe)
                a, c1, w1 = timed(pair.advance, REG["screen"])
                state = pair.checkpoint()
                resume = Pair.restore(data, recipe, state)
                b, c2, w2 = timed(resume.advance, REG["end"])
                if index == 0:
                    ref = Pair(data, index, recipe)
                    assert ref.advance(REG["end"]) == b
                    assert np.array_equal(ref.weights, resume.weights)
                    assert np.array_equal(ref.velocity, resume.velocity)
                outcomes[score_bin(a, data.nvalid), score_bin(b, data.nvalid)] += 1
                times.append((c1, c2, w1, w2))
            print(
                recipe, outcomes.tolist(), "median ms", np.median(times, axis=0) / 1e6, flush=True
            )
