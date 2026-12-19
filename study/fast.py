"""Bind the fixed, three-bin native kernel and match the pure Python interface."""

import ctypes as ct
from functools import lru_cache

from seedstep.solver import Plan

from .training import compile_cpp

D = ct.c_double
I = ct.c_int
Vector = D * 12
Options = D * 4
Output = D * 9


@lru_cache(maxsize=1)
def kernel():
    fn = ct.CDLL(str(compile_cpp("opportunity", "opportunity.cpp"))).solve
    fn.argtypes = [Vector, D, I, I, I, I, Options, Output]
    fn.restype = None
    return fn


def solve(law, t, c, d, b, mode, options=()):
    if len(law.mass) != 3 or not 0.001 < t < 0.999 or not 1 <= c < c + d <= b <= 100000:
        raise ValueError("expected three bins and a feasible registered design")
    kind = {"full": 0, "finite": 1, "stationary": 2, "fixed": 3, "price": 4}[mode]
    if kind == 3 and (
        len(options) != 4
        or not all(0 < p <= 1 for p in options[:3])
        or not -1 <= options[3] < 1 / t
    ):
        raise ValueError("invalid profile")
    if kind == 4 and (len(options) != 1 or not 0 <= options[0] < 100):
        raise ValueError("invalid price")
    data = Vector(*(law.mass + sum(law.conditional, ())))
    output = Output()
    kernel()(data, t, c, d, b, kind, Options(*options), output)
    return Plan(output[0], tuple(output[3:6]), tuple(output[6:9]), output[1], output[2])
