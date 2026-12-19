"""Plan for reaching the confidence threshold by the local deadline.

Each direction gets a forecast tilted to a just-detectable alternative.
Checkpoint prices and stakes use this alternative even when the plug-in
forecast would place the entire bet in cash. The confidence gate is unchanged.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil, log, sqrt

from seedstep.evidence import Bet, Decision


def _rows(law, counts):
    """Partially pool sparse checkpoint cells using revealed outcomes only."""
    if counts is None:
        return law.conditional
    totals = [sum(col) + 0.5 for col in zip(*counts.paid)]
    strength = 2.0
    scale = strength / sum(totals)
    prior = [scale * v for v in totals]

    def smooth(row):
        total = sum(row) + strength
        return tuple((v + a) / total for v, a in zip(row, prior))

    return tuple(map(smooth, counts.paid))


def _projection(q, t):
    """Return the signed Kelly coefficient and the null likelihood ratios.

    For X = Y - t, solve sum(q X / (1 + k X)) = 0 via its quadratic.
    Then R = Q / (1 + k X) is a probability law of mean t, and
    R_s = R (1 + s X) is a family with known log-optimal full-data stake s.
    """
    x, y, z = -t, 0.5 - t, 1 - t
    a = x * y * z
    b = q[0] * x * (y + z) + q[1] * y * (x + z) + q[2] * z * (x + y)
    c = q[0] * x + q[1] * y + q[2] * z
    k = 2 * c / (sqrt(b * b - 4 * a * c) - b)
    return k, (1 / (1 + k * x), 1 / (1 + k * y), 1 / (1 + k * z))


def _growth(r, t, s):
    """D(R_s || R), increasing from zero on the nonnegative branch."""
    a, b, c = 1 - s * t, 1 + s * (0.5 - t), 1 + s * (1 - t)
    return r[0] * a * log(a) + r[1] * b * log(b) + r[2] * c * log(c)


def _stake(r, t, required, k, speed):
    # For a binary endpoint, this inversion minimizes the success fraction
    # needed at the deadline among constant full-observation stakes.
    low, high = 0.0, 0.995 / t
    for _ in range(18):
        mid = (low + high) / 2
        if _growth(r, t, mid) < required:
            low = mid
        else:
            high = mid
    # Speed up easy decisions where the forecast justifies a larger stake.
    return min(0.995 / t, high + speed * max(0.0, k - high))


def _last_block(q, t, gap, n, stake):
    """Compare frozen full-data bets by exact first passage within this block."""
    if gap <= 0 or gap > n * log(1 / t):
        return stake

    def evaluate(s):
        loss, tie, win = (log(1 + s * (y - t)) for y in (0.0, 0.5, 1.0))

        @lru_cache(None)
        def hit(i, j, k):
            total = i * loss + j * tie + k * win
            left = n - i - j - k
            if total >= gap:
                return 1.0, left
            if not left or total + left * win < gap:
                return 0.0, 0.0
            a, u = hit(i + 1, j, k)
            b, v = hit(i, j + 1, k)
            c, w = hit(i, j, k + 1)
            return q[0] * a + q[1] * b + q[2] * c, q[0] * u + q[1] * v + q[2] * w

        probability, saved = hit(0, 0, 0)
        hit.cache_clear()
        # At equal crossing probability, favor earlier passage.
        return round(probability, 12), round(saved, 12)

    cap = 0.999999 / t
    candidates = (stake, 0.75 * stake, 0.5 * stake, min(1.25 * stake, cap), cap)
    return max(dict.fromkeys(round(v, 9) for v in candidates), key=evaluate)


def _purchase(row, ratios, factors, price):
    """Optimize a checkpoint on the tilted law with a fixed skip prediction.

    Let L = E_R[W | checkpoint] and W = 1 + s X. If the purchase probability
    is p, pay L on a skip and G = L + (W-L)/p on a purchase. The derivative
    of conditional expected log growth in p is E[log(G/L) - 1 + L/G].
    It decreases with p. The price converts a purchase into foregone growth.
    """
    a, b, c = (v * u for v, u in zip(row, ratios))
    x, y, z = factors
    mass = a * x + b * y + c * z
    skip = mass / (a + b + c)
    q0, q1, q2 = a * x / mass, b * y / mass, c * z / mass
    dx, dy, dz = x / skip - 1, y / skip - 1, z / skip - 1

    def slope(p):
        l, m, h = 1 + dx / p, 1 + dy / p, 1 + dz / p
        return (
            q0 * (log(l) + 1 / l)
            + q1 * (log(m) + 1 / m)
            + q2 * (log(h) + 1 / h)
            - 1
        )

    if slope(1.0) >= price:
        return 1.0
    low, high = max(0.0, -dx), 1.0
    for _ in range(12):
        mid = (low + high) / 2
        if slope(mid) > price:
            low = mid
        else:
            high = mid
    return max(1 / 64, ceil(high * 65536) / 65536)


def _reserve(row, ratios, factors, p):
    """Reoptimize the split for the common rounded coin under the tilt."""
    if p == 1.0:
        return 0.0
    x, y, z = factors
    a, b, c = (v * u * f for v, u, f in zip(row, ratios, factors))
    skip = (1 - p) * (a + b + c)
    low, high = 0.0, x
    for _ in range(24):
        r = (low + high) / 2
        if skip > p * r * (a / (x - r) + b / (y - r) + c / (z - r)):
            low = r
        else:
            high = r
    return round((low + high) / 2, 12)


def plan(law, evidence, targets, side, c, d, b, method, planner_seed, counts=None):
    """Return a deterministic, pre-screen decision from the settled prefix.

    tuning = (pressure, speed). Pressure multiplies the required mean log
    gain. Speed interpolates toward faster forecast bets when ahead of pace.
    """
    pressure, speed = method.tuning or (0.9, 0.6)
    if b < c + d or pressure <= 0 or not 0 <= speed <= 1:
        raise ValueError("infeasible budget or challenger tuning")
    rows = _rows(law, counts)
    q = tuple(sum(v * w for v, w in zip(col, law.mass)) for col in zip(*rows))
    n = b // (c + d)
    late = n <= min(8, method.block)
    lo, hi = evidence.targets
    directions = (evidence.up, evidence.down)
    passed = [direction.peak[0] >= evidence.cut for direction in directions]
    both = not any(passed) and targets == (lo, lo)
    props = (0.0, 0.0, 0.0)
    specs = []
    for j, direction in enumerate(directions):
        # Once a nearer boundary is excluded, only the farther one remains.
        t = targets[j]
        if passed[j]:
            t = hi
        elif passed[1 - j]:
            t = lo
        gap = evidence.cut - direction.current[int(t == hi)]
        k, ratios = _projection(q, t)
        r = tuple(v * u for v, u in zip(q, ratios))
        s = _stake(r, t, pressure * gap / n, k, speed)
        if late:
            s = _last_block(q, t, gap, n, s)
        s = round(s, 9)
        factors = (1 - s * t, 1 + s * (0.5 - t), 1 + s * (1 - t))
        specs.append((t, s, rows, ratios, factors))
        if late:
            props = (1.0, 1.0, 1.0)
        elif (both or j == side) and min(props) < 1:
            price = d * _growth(r, t, s) / (c + d)
            # For two pending equivalence bounds require that each could
            # afford the randomization on its own tilted forecast.
            props = tuple(
                p if p == 1 else max(p, _purchase(row, ratios, factors, price))
                for p, row in zip(props, rows)
            )
        if j == 0:
            q = q[::-1]
            rows = tuple(row[::-1] for row in rows)

    bets = []
    for t, s, rows, ratios, factors in specs:
        reserve = tuple(_reserve(row, ratios, factors, p) for row, p in zip(rows, props))
        bets.append(Bet(t, s, reserve))
    return Decision(props, *bets)
