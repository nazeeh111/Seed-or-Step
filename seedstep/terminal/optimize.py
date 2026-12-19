"""Finite LP search followed by exact lower and upper power certificates."""

import warnings
from fractions import Fraction as F
from functools import cache
from itertools import product

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning, linprog

from .history import DEN, bound_size, evaluated, joint, law, native, space, upper


@cache
def matrices(budget, reserve):
    g = space(budget, reserve)
    n = len(g.states)
    variables = {}
    for i in g.transient:
        if len(g.branches[i][0]) == 3:
            for x in (0, 1):
                variables[i, x] = n + len(variables)
    head = n + len(variables)
    for i in g.leaves:
        variables[i, -1] = n + len(variables)
    dim = n + len(variables)
    flow = sparse.eye(n, dim, format="lil")
    box = sparse.lil_matrix((len(variables), dim))
    for (i, _), j in variables.items():
        box[j - n, j] = 1
        box[j - n, i] = -1
    for i in g.transient:
        for x, links in enumerate(g.branches[i]):
            # Propagate coefficients of likelihood monomials, not probabilities.
            flow[links[0], i] -= 1
            if len(links) > 1:
                a = variables[i, x]
                flow[links[0], a] += 1
                for dest in links[1:]:
                    flow[dest, a] -= 1
    mass = np.zeros(n)
    mass[0] = 1
    return (
        flow.tocsr(),
        mass,
        box.tocsr(),
        variables,
        head,
        np.array([g.states[i] for i in g.leaves]),
    )


def likelihoods(states, vecs):
    p = np.asarray(vecs, dtype=float)
    probs = np.column_stack((p, p[:, 0] + p[:, 1], p[:, 2] + p[:, 3]))
    return np.prod(probs[:, None, :] ** states, axis=-1)


@cache
def mesh(steps):
    coords = [F(i, steps) for i in range(steps + 1)]
    return tuple(
        (u, a, b) for u, a, b in product((F(0), F(1, 2), F(1)), coords, coords) if u or not a
    )


def solve_grid(g, q, t, eta, grid):
    flow, mass, box, variables, head, states = matrices(g.budget, g.reserve)
    nulls = likelihoods(states, [joint(u * t, a, b) for u, a, b in grid])
    rows = sparse.hstack([sparse.csr_matrix((len(grid), head)), sparse.csr_matrix(nulls)])
    constraints = sparse.vstack([box, rows], format="csr")
    rhs = np.r_[np.zeros(box.shape[0]), np.full(len(grid), float(eta))]
    obj = np.r_[np.zeros(head), -likelihoods(states, [q])[0]]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*", category=OptimizeWarning
        )
        result = linprog(
            obj,
            constraints,
            rhs,
            flow,
            mass,
            method="highs-ds",
            options={
                "threads": 1,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
                "small_matrix_value": 1e-11,
            },
        )
    if not result.success:
        # The exact certificates do not rely on the proposal tolerances.
        result = linprog(obj, constraints, rhs, flow, mass, method="highs-ipm")
        if not result.success:
            raise ArithmeticError(result.message)

    def quantize(i, x):
        j = variables.get((i, x))
        if j is None or result.x[i] <= 1e-11:
            return 0
        return max(0, min(DEN, round(DEN * float(result.x[j] / result.x[i]))))

    coins = [
        [quantize(i, 0), quantize(i, 1)] if a else [quantize(i, -1)]
        for i, a in enumerate(g.branches)
    ]
    dual = []
    for coords, w in zip(grid, -result.ineqlin.marginals[-len(grid) :], strict=True):
        v = round(float(w) * DEN)
        if v > 0:
            dual.append((*coords, F(v, DEN)))
    return coins, dual, float(-result.fun)


def solve(counts, budget, t, eta, reserve=True, rounds=10, steps=6, splits=96):
    """The LP proposes policies. Exact arithmetic establishes the two bounds."""
    if not (isinstance(t, F) and isinstance(eta, F) and 0 < t < 1 and 0 < eta < 1):
        raise ValueError("exact level and boundary required")
    g = space(budget, reserve)
    t, eta = map(native, (t, eta))
    q = law(counts)
    grid = list(mesh(steps))
    best = None
    benchmark = None
    diagnostics = []
    for _ in range(rounds):
        coins, dual, raw = solve_grid(g, q, t, eta, grid)
        ceiling = upper(g, q, t, eta, dual)
        if benchmark is None or ceiling < benchmark[0]:
            benchmark = (ceiling, dual)
        size, points = bound_size(g, t, coins, eta, splits)
        factor = min(F(1), eta / size) if size else F(1)
        power = evaluated(g, coins, factor, q)[0]
        if best is None or power > best[0]:
            best = (power, coins, factor, size)
        diagnostics.append([len(grid), raw, float(ceiling), float(size), float(power)])
        if benchmark[0] < best[0]:
            raise ArithmeticError("inverted bounds")
        if benchmark[0] - best[0] < F(1, 100000):
            break
        fresh = [p for p in points if p not in grid]
        if not fresh:
            break
        grid.extend(fresh[:16])
    if best is None:
        raise ValueError("search needs at least one round")
    return {
        "budget": budget,
        "reserve": reserve,
        "t": str(t),
        "eta": str(eta),
        "splits": splits,
        "forecast": list(map(str, q)),
        "coins": best[1],
        "factor": str(best[2]),
        "size_before": str(best[3]),
        "dual": [list(map(str, r)) for r in benchmark[1]],
        "lower": str(best[0]),
        "upper": str(benchmark[0]),
        "search": diagnostics,
    }


def verify(record):
    g = space(record["budget"], record["reserve"])
    q = tuple(map(F, record["forecast"]))
    t, eta, factor = map(F, [record["t"], record["eta"], record["factor"]])
    if not 0 < t < 1 or not 0 < eta < 1 or law(q) != q:
        raise ValueError("invalid law or boundary")
    size, _ = bound_size(g, t, record["coins"], eta, record["splits"])
    if size != F(record["size_before"]) or size * factor > eta:
        raise ValueError("uncertified rejection rule")
    lower = evaluated(g, record["coins"], factor, q)[0]
    dual = [tuple(map(F, row)) for row in record["dual"]]
    ceiling = upper(g, q, t, eta, dual)
    if not lower <= ceiling or F(record["lower"]) != lower or F(record["upper"]) != ceiling:
        raise ValueError("power certificate mismatch")
    return size * factor, lower, ceiling
