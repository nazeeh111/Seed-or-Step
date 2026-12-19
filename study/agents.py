"""A model-based agent that replans from posterior-predictive experiments."""

import ctypes as ct
import math
from functools import lru_cache

import numpy as np

from .designs import FULL, distribution, make_decision
from .training import compile_cpp


@lru_cache(maxsize=1)
def evaluator():
    fn = ct.CDLL(str(compile_cpp("rollout", "rollout.cpp"))).rollout
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        v,
        ct.c_int,
        ct.c_uint64,
        v,
        v,
        v,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
    ]
    fn.restype = ct.c_double
    return fn


def gains(action, targets):
    rewards = np.zeros((3, 4, 4))
    for x in range(3):
        for y in range(4):
            if y == 3 and action.propensity[x] == 1:
                continue
            factors = action.observe(x, None if y == 3 else y / 2)
            rewards[x, y, :] = [
                math.log(f) - math.log1p(bet.stake * (t - bet.target))
                for f, bet in zip(factors, (action.up, action.down))
                for t in targets
            ]
    return rewards


def plan(law, evidence, targets, side, c, d, b, method, planner_seed, counts):
    """Score fixed policies to the remaining horizon, implement just one block."""
    draws, cost_weight = method.tuning
    gen = np.random.default_rng(planner_seed)
    posterior = np.column_stack(
        [gen.dirichlet(np.array(r) + method.prior, draws) for r in [counts.seen, *counts.paid]]
    )
    prior = np.array(
        evidence.up.current + evidence.down.current + evidence.up.peak + evidence.down.peak
    )
    q = law.reflected() if side else law
    props, _ = distribution("stationary", q, targets[side], c, d, b, ())
    neyman, _ = distribution("variance", q, targets[side], c, d, b, ())
    # Search both exposure and aggressiveness, including always finish.
    options = [
        (FULL, 1.0),
        (FULL, 0.65),
        (FULL, 1.5),
        (props, 1.0),
        (props, 0.65),
        (props, 1.5),
        (neyman, 1.0),
        ((0.5,) * 3, 1.0),
    ]
    best, choice = -math.inf, None
    for p, scale in dict.fromkeys(options):
        act = make_decision(law, targets, p, 0.0, c, d, b, scale)
        value = evaluator()(
            posterior,
            draws,
            planner_seed,
            np.array(act.propensity),
            gains(act, evidence.targets),
            prior,
            c,
            d,
            b,
            evidence.cut,
            cost_weight,
        )
        if value > best:
            best, choice = value, act
    return choice
