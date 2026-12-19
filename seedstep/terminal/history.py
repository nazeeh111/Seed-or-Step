"""Exact checks for finite-history tests on binary screens and binary observations.

The policy table is a list in canonical count-state order. Only the six
frequencies in the revealed prefix enter the decision. No training IDs enter it.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb, lcm
from random import SystemRandom

import numpy as np

DEN = 1 << 28
ROOT = (0,) * 6
CORNERS = tuple(product((0, 1), repeat=3))


def native(value):
    """Convert even NumPy-backed fractions to unbounded Python integers."""
    v = F(value)
    return F(int(v.numerator), int(v.denominator))


def inc(state, i):
    return state[:i] + (state[i] + 1,) + state[i + 1 :]


def cost(state):
    return 2 * sum(state[:4]) + sum(state[4:])


@dataclass(frozen=True)
class Space:
    budget: int
    reserve: bool
    states: tuple
    # For each transient state and bin, index of skip, buy/miss and buy/hit.
    # A single index means that only a final unpaid screen can be seen.
    branches: tuple
    leaves: tuple
    transient: tuple

    @property
    def degree(self):
        return self.budget - int(self.reserve)


@cache
def space(budget, reserve=True):
    if type(budget) is not int or budget < 2 or type(reserve) is not bool:
        raise ValueError("budget must cover a full pair")
    rows = [ROOT]
    ids = {ROOT: 0}
    branches, leaves, nodes = [], [], []
    for i, state in enumerate(rows):
        balance = budget - cost(state)
        if balance < int(reserve) + 1:
            leaves.append(i)
            branches.append(())
            continue
        nodes.append(i)
        arcs = []
        for x in range(2):
            dest = []
            cells = [4 + x]
            if balance >= 2:
                cells.extend((2 * x, 2 * x + 1))
            for cell in cells:
                nxt = inc(state, cell)
                if nxt not in ids:
                    ids[nxt] = len(rows)
                    rows.append(nxt)
                dest.append(ids[nxt])
            arcs.append(tuple(dest))
        branches.append(tuple(arcs))
    return Space(budget, reserve, tuple(rows), tuple(branches), tuple(leaves), tuple(nodes))


def joint(m, a, b):
    """m is success probability, a and b are high-screen rates on hits and misses."""
    m, a, b = map(native, (m, a, b))
    return ((1 - m) * (1 - b), m * (1 - a), (1 - m) * b, m * a)


def law(values):
    counts = tuple(map(native, values))
    if len(counts) != 4 or min(counts) < 0 or sum(counts) <= 0:
        raise ValueError("expected four nonnegative cell counts")
    return tuple(z / sum(counts) for z in counts)


def validate(g, coins):
    if len(coins) != len(g.states):
        raise ValueError("wrong policy length")
    for branches, row in zip(g.branches, coins, strict=True):
        if len(row) != (2 if branches else 1):
            raise ValueError("wrong number of actions")
        if any(type(v) is not int or not 0 <= v <= DEN for v in row):
            raise ValueError("unrepresentable coin")
        if branches and len(branches[0]) == 1 and any(row):
            raise ValueError("unfunded extension")


def realization(g, coins):
    """Integer weights of rejection, all scaled by DEN**(degree+1)."""
    validate(g, coins)
    reach = [0] * len(g.states)
    reach[0] = 1
    for i in g.transient:
        for prob, links in zip(coins[i], g.branches[i], strict=True):
            reach[links[0]] += reach[i] * (DEN - prob)
            for child in links[1:]:
                reach[child] += reach[i] * prob
    return [reach[i] * coins[i][0] * DEN ** (g.degree - sum(g.states[i])) for i in g.leaves]


def evaluated(g, coins, factor, distribution):
    """Exact power, training units, starts and completions under a specified law."""
    validate(g, coins)
    factor = native(factor)
    if not 0 <= factor <= 1:
        raise ValueError("invalid thinning")
    p = law(distribution)
    mass = [F(0)] * len(g.states)
    mass[0] = F(1)
    for i in g.transient:
        if not mass[i]:
            continue
        for x, links in enumerate(g.branches[i]):
            a = F(coins[i][x], DEN)
            m = mass[i]
            mass[links[0]] += m * (1 - a) * (p[2 * x] + p[2 * x + 1])
            for y, k in enumerate(links[1:]):
                mass[k] += m * a * p[2 * x + y]
    if sum(mass[i] for i in g.leaves) != 1:
        raise ArithmeticError("lost path")
    return tuple(
        sum(mass[i] * fun(i) for i in g.leaves)
        for fun in (
            lambda i: factor * F(coins[i][0], DEN),
            lambda i: cost(g.states[i]),
            lambda i: sum(g.states[i]),
            lambda i: sum(g.states[i][:4]),
        )
    )


def test(g, coins, factor, buy, uniform=None):
    """Execute a certified table. buy('screen') gives X, buy('extend') gives J."""
    validate(g, coins)
    if not isinstance(factor, F) or not 0 <= factor <= 1:
        raise ValueError("invalid scaling")
    factor = native(factor)
    if uniform is None:
        uniform = SystemRandom().randrange
    i = 0
    while g.branches[i]:
        x = buy("screen")
        if x not in (0, 1):
            raise ValueError("binary screens required")
        arcs = g.branches[i][x]
        if uniform(DEN) < coins[i][x]:
            y = buy("extend")
            if y not in (0, 1):
                raise ValueError("binary label required")
            i = arcs[y + 1]
        else:
            i = arcs[0]
    return uniform(DEN) < coins[i][0] and uniform(factor.denominator) < factor.numerator


def likelihood(g, prob):
    """All terminal history likelihoods with a common integer denominator."""
    prob = tuple(map(native, prob))
    den = lcm(*(z.denominator for z in prob))
    nums = [int(den * z) for z in prob] + [
        int(den * (prob[0] + prob[1])),
        int(den * (prob[2] + prob[3])),
    ]
    vals = []
    for i in g.leaves:
        s = g.states[i]
        v = den ** (g.degree - sum(s))
        for k, e in enumerate(s):
            if e:
                v *= nums[k] ** e
        vals.append(v)
    return vals, den**g.degree


def upper(g, q, t, eta, dual):
    """Any nonnegative mixture on the null gives a rigorous dual upper bound."""
    t, eta = map(native, (t, eta))
    q = law(q)
    mixture = [F(0)] * len(g.leaves)
    weight = F(0)
    for row in dual:
        u, a, b, z = map(native, row)
        if z < 0 or min(u, a, b) < 0 or max(u, a, b) > 1:
            raise ValueError("invalid null")
        weight += z
        marks, den = likelihood(g, joint(t * u, a, b))
        for j, num in enumerate(marks):
            if num:
                mixture[j] += z * F(num, den)
    value = [F(0)] * len(g.states)
    num, den = likelihood(g, q)
    for idx, v, penalty in zip(g.leaves, num, mixture, strict=True):
        value[idx] = max(F(0), F(v, den) - penalty)
    for i in reversed(g.transient):
        value[i] = sum(
            max(value[links[0]], sum(value[h] for h in links[1:])) for links in g.branches[i]
        )
    return min(F(1), weight * eta + value[0])


@cache
def basis(budget, reserve, t):
    """Tensor Bernstein coefficients of terminal monomials on the entire null cube.

    Expand each draw in the unnormalized Bernstein basis. Multiplication by
    a multi-affine probability is then just convolution by its eight corners.
    """
    g = space(budget, reserve)
    n = g.degree
    t = native(t)
    if not 0 < t < 1:
        raise ValueError("invalid boundary")
    d = t.denominator
    bins = [comb(n, i) for i in range(n + 1)]
    big = lcm(*bins)
    # Unnormalized coefficients are bounded by this integer at every step.
    kind = np.int64 if d**n * max(bins) ** 3 < 2**63 else object
    corners = []
    for u, a, b in CORNERS:
        x = joint(t * u, a, b)
        corners.append([int(z * d) for z in (*x, x[0] + x[1], x[2] + x[3], 1)])
    tensors = []
    for leaf in g.leaves:
        counts = g.states[leaf]
        raw = np.ones((1, 1, 1), dtype=kind)
        for j, k in enumerate((*counts, n - sum(counts))):
            for _ in range(k):
                m = len(raw)
                enlarged = np.zeros((m + 1, m + 1, m + 1), dtype=kind)
                for (u, a, b), z in zip(CORNERS, corners, strict=True):
                    if z[j]:
                        enlarged[u : u + m, a : a + m, b : b + m] += raw * z[j]
                raw = enlarged
        tensors.append(raw)
    correction = np.asarray([big // v for v in bins], dtype=object)
    norm = correction[:, None, None] * correction[None, :, None] * correction[None, None, :]
    return np.asarray(tensors, dtype=object), norm, d**n * big**3


def tensor(g, t, coins):
    matrix, norm, base = basis(g.budget, g.reserve, t)
    # Use arbitrary precision integers after introducing policy weights.
    data = np.zeros(norm.shape, dtype=object)
    for coeff, values in zip(realization(g, coins), matrix, strict=True):
        if coeff:
            data += coeff * values
    return data * norm, base * DEN ** (g.degree + 1)


def bisect(data, axis):
    """de Casteljau split, with both children scaled by 2**degree."""
    buf = np.moveaxis(data, axis, 0)
    n = len(buf) - 1
    left, right = np.empty_like(buf), np.empty_like(buf)
    for j in range(n + 1):
        left[j] = buf[0] * 2 ** (n - j)
        right[n - j] = buf[-1] * 2 ** (n - j)
        buf = buf[:-1] + buf[1:]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def bound_size(g, t, coins, eta, splits=96, slack=F(1, 10**7)):
    """Adaptive Bernstein hull. Return an upper bound and violating null witnesses."""
    import heapq

    t, eta, slack = map(native, (t, eta, slack))
    if slack < 0:
        raise ValueError("negative slack")
    table, den = tensor(g, t, coins)
    boxes = []
    seen = {}
    lower = F(0)
    best = F(0)
    order = 0

    def add(matrix, div, lo, hi):
        nonlocal lower, best, order
        bound = F(int(matrix.max()), div)
        if bound <= max(lower, eta) + slack:
            best = max(best, bound)
            return
        for corner in CORNERS:
            point = tuple(hi[i] if k else lo[i] for i, k in enumerate(corner))
            prob = F(int(matrix[tuple(-k for k in corner)]), div)
            lower = max(lower, prob)
            if prob > eta + slack:
                seen[point] = prob
        if bound <= max(eta, lower) + slack:
            best = max(best, bound)
            return
        order += 1
        heapq.heappush(boxes, (-bound, order, matrix, div, lo, hi))

    add(table, den, (F(0),) * 3, (F(1),) * 3)
    for _ in range(splits):
        if not boxes or -boxes[0][0] <= max(lower, eta) + slack:
            break
        _neg, _, data, base, lo, hi = heapq.heappop(boxes)

        def curvature(j, data=data):
            v = np.moveaxis(data, j, 0)
            # A monotone fibre has its maximum on a face.
            if (v[1:] >= v[:-1]).all() or (v[1:] <= v[:-1]).all():
                return 0
            return int((2 * v[1:-1] - v[:-2] - v[2:]).max()) if len(v) > 2 else 0

        axis = max(range(3), key=curvature)
        mid = (lo[axis] + hi[axis]) / 2
        left, right = bisect(data, axis)
        mul = base * 2**g.degree
        add(left, mul, lo, hi[:axis] + (mid,) + hi[axis + 1 :])
        add(right, mul, lo[:axis] + (mid,) + lo[axis + 1 :], hi)
    best = max(best, -boxes[0][0] if boxes else F(0))
    if lower > best:
        raise ArithmeticError("invalid polynomial certificate")
    return best, sorted(seen, key=seen.get, reverse=True)
