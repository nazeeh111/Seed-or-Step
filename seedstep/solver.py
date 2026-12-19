"""Optimal one-sided log growth under a hard training budget.

Y is 0, 1/2, 1 for a meaningful loss, practical tie or meaningful win.
Forecast probabilities are a planning aid only. Validity is pointwise,
including for completely reversed forecasts. See docs/theory.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

Row = tuple[float, float, float]
YS = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class Law:
    """Forecast of screen and endpoint, estimated from previously visible data."""

    mass: tuple[float, ...]
    conditional: tuple[Row, ...]

    def __post_init__(self):
        if not self.mass or len(self.mass) != len(self.conditional):
            raise ValueError("inconsistent number of bins")
        for row in (self.mass, *self.conditional):
            if any(not 0 < x <= 1 for x in row) or abs(sum(row) - 1) > 1e-10:
                raise ValueError("planning distributions need full support and unit sum")
        if any(len(r) != 3 for r in self.conditional):
            raise ValueError("expected loss, tie and win frequencies")

    @property
    def mean(self) -> float:
        return sum(w * (b / 2 + c) for w, (_, b, c) in zip(self.mass, self.conditional))

    def reflected(self) -> Law:
        return Law(self.mass, tuple(r[::-1] for r in self.conditional))


class Plan(NamedTuple):
    stake: float
    probability: tuple[float, ...]
    reserve: tuple[float, ...]  # z = (1-p) times the skip factor
    growth: float
    price: float

    def rate(self, law: Law, start: int, extra: int) -> float:
        return self.growth / (
            start + extra * sum(w * p for w, p in zip(law.mass, self.probability))
        )


def _validate(t: float, start: int = 1, extra: int = 1):
    if not 0 < t < 1 or any(type(k) is not int or k <= 0 for k in (start, extra)):
        raise ValueError("need a target in (0,1) and positive integral costs")


def _mean_log(row: Row, a: float, bet: float) -> float:
    return row[0] * math.log(a) + row[1] * math.log(a + bet / 2) + row[2] * math.log(a + bet)


def threshold(row: Row, stake: float, t: float) -> float:
    """Maximum opportunity price at which full continuation is optimal in this bin."""
    a = 1 - stake * t
    return _mean_log(row, a, stake) + math.log(
        row[0] / a + row[1] / (a + stake / 2) + row[2] / (a + stake)
    )


def _root(row: Row, h: float) -> tuple[float, float]:
    """Solve log(GM/HM)(u+Y) = h, returning u and HM(u+Y)-u."""
    if h <= 1e-14:
        return math.inf, row[1] / 2 + row[2]
    lo, hi = -90.0, 22.0
    q0, q1, q2 = row
    for _ in range(46):
        v = (lo + hi) / 2
        u = math.exp(v)
        inv = q0 / u + q1 / (u + 0.5) + q2 / (u + 1)
        if q0 * v + q1 * math.log(u + 0.5) + q2 * math.log(u + 1) + math.log(inv) > h:
            lo = v
        else:
            hi = v
    return u, (0.5 * q1 / (u + 0.5) + q2 / (u + 1)) / inv


def _derivative(row: Row, a: float, bet: float, t: float) -> float:
    return -row[0] * t / a + row[1] * (0.5 - t) / (a + bet / 2) + row[2] * (1 - t) / (a + bet)


def _growth(row: Row, t: float, stake: float, p: float, z: float) -> float:
    """Evaluate the stored branch factors, including the actual rounding of z."""
    measured = math.fsum(q * math.log((1 + stake * (y - t) - z) / p) for y, q in zip(YS, row))
    return measured if p == 1 else p * measured + (1 - p) * math.log(z / (1 - p))


@lru_cache(maxsize=16384)
def stage(law: Law, t: float, price: float) -> Plan:
    """Maximize E log W - price * P(extend), allowing cash."""
    _validate(t)
    if not (math.isfinite(price) and price >= 0):
        raise ValueError("invalid opportunity price")
    roots = tuple(_root(r, price) for r in law.conditional)
    cells = tuple(zip(law.mass, law.conditional, roots))
    if sum(w * v for w, _, (_, v) in cells) <= t + 2e-14:
        return Plan(0.0, (0.0,) * len(cells), (1.0,) * len(cells), 0.0, price)
    lo, hi = 0.0, (1 - 1e-12) / t
    for _ in range(44):
        bet = (lo + hi) / 2
        a = 1 - bet * t
        derivative = 0.0
        for w, r, (u, v) in cells:
            if bet * u >= a:
                derivative += w * _derivative(r, a, bet, t)
            else:
                derivative += w * (v - t) / (a + bet * v)
        if derivative > 0:
            lo = bet
        else:
            hi = bet
    bet = (lo + hi) / 2
    a = 1 - bet * t
    probs, reserves, growth = [], [], 0.0
    for w, r, (u, v) in cells:
        if bet * u >= a:
            p, z = 1.0, 0.0
        else:
            z = a - bet * u
            p = bet * (u + v) / (a + bet * v)
            # When bet*u is below half an ulp, subtraction can erase the
            # entire reserve left for an observed loss. Re-solve p at the
            # nearest admissible reserve and price the implemented branches.
            if z >= a:
                z = math.nextafter(a, 0.0)
                labeled = math.exp(_mean_log(r, a - z, bet) - price)
                p = labeled / (z + labeled)
            if z <= 0 or p >= 1:
                p, z = 1.0, 0.0
            else:
                p = max(p, 2.0**-52)
        value = _growth(r, t, bet, p, z)
        probs.append(p)
        reserves.append(z)
        growth += w * value
    return Plan(bet, tuple(probs), tuple(reserves), growth, price)


def split(row: Row, t: float, stake: float, p: float) -> float:
    """Best reserve at a prescribed extension propensity and stake."""
    if not 0 < t < 1 or not 0 <= stake < 1 / t or not 0 <= p <= 1:
        raise ValueError("invalid split parameters")
    if stake == 0:
        return 1 - p
    if p == 0:
        raise ValueError("a nontrivial bet needs positive support for extension")
    if p == 1:
        return 0.0
    lo, hi = 0.0, 1 - stake * t
    a = hi
    for _ in range(45):
        z = (lo + hi) / 2
        d = a - z
        if 1 - p > p * z * (row[0] / d + row[1] / (d + stake / 2) + row[2] / (d + stake)):
            lo = z
        else:
            hi = z
    return min((lo + hi) / 2, math.nextafter(a, 0.0))


@lru_cache(maxsize=16384)
def fixed(law: Law, t: float, probs: tuple[float, ...]) -> Plan:
    """Optimize both stake and skip factors for fixed propensities."""
    _validate(t)
    if len(probs) != len(law.mass) or not all(0 < p <= 1 for p in probs):
        raise ValueError("one nonzero propensity per bin required")
    if law.mean <= t + 2e-14:
        return Plan(0.0, probs, tuple(1 - p for p in probs), 0.0, 0.0)
    if all(p == 1 for p in probs):
        return stage(law, t, 0.0)
    lo, hi = 0.0, (1 - 1e-12) / t
    cells = tuple(zip(law.mass, law.conditional, probs))
    for _ in range(40):
        bet = (lo + hi) / 2
        a = 1 - bet * t
        slope = 0.0
        for w, r, p in cells:
            z = split(r, t, bet, p)
            slope += w * p * _derivative(r, a - z, bet, t)
        if slope > 0:
            lo = bet
        else:
            hi = bet
    bet = (lo + hi) / 2
    reserves, value = [], 0.0
    for w, r, p in cells:
        z = split(r, t, bet, p)
        reserves.append(z)
        value += w * _growth(r, t, bet, p, z)
    return Plan(bet, probs, tuple(reserves), value, 0.0)


def program(
    law: Law, t: float, start: int, extra: int, budget: int
) -> tuple[list[float], list[Plan]]:
    """Bellman recursion up to numerical root precision. Value is expected log wealth."""
    _validate(t, start, extra)
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    cash = Plan(0.0, (0.0,) * len(law.mass), (1.0,) * len(law.mass), 0.0, 0.0)
    values = [0.0] * (budget + 1)
    plans = [cash] * (budget + 1)
    for b in range(start + extra, budget + 1):
        skip = values[b - start]
        h = max(0.0, skip - values[b - start - extra])
        plan = stage(law, t, h)
        gain = plan.growth - h * sum(w * p for w, p in zip(law.mass, plan.probability))
        if skip + max(0.0, gain) < values[b - 1] - 1e-9:
            raise ArithmeticError("nonmonotone Bellman value")
        if gain < 0:
            plan, gain = cash._replace(price=h), 0.0
        plans[b], values[b] = plan, skip + gain
    return values, plans


@lru_cache(maxsize=4096)
def stationary(law: Law, t: float, start: int, extra: int) -> Plan:
    """Best stationary ratio of expected log gain to expected resource cost."""
    _validate(t, start, extra)
    plan = stage(law, t, 0.0)
    for _ in range(32):
        rate = plan.rate(law, start, extra)
        if rate == 0:
            return plan
        candidate = stage(law, t, extra * rate)
        if candidate.rate(law, start, extra) <= rate + 2e-13:
            return candidate if candidate.stake else plan
        plan = candidate
    raise ArithmeticError("stationary rate failed to converge")
