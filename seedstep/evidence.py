"""Time-uniform directional evidence. A seed enters exactly once, upon settlement."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, log1p

from .solver import YS


@dataclass(frozen=True)
class Bet:
    target: float
    stake: float
    reserve: tuple[float, ...]

    def validate(self, propensity: tuple[float, ...]) -> None:
        if not 0 < self.target < 1 or not 0 <= self.stake < 1 / self.target:
            raise ValueError("bad target or stake")
        if not propensity or len(self.reserve) != len(propensity):
            raise ValueError("incomplete bin plan")
        for p, z in zip(propensity, self.reserve):
            # p=0 is only allowed for cash. Make even the least favorable
            # completion strictly positive for a nontrivial bet.
            if p == 0 and self.stake == 0 and z == 1:
                continue
            if not 0 < p <= 1:
                raise ValueError("need extension support in every bin")
            if p == 1:
                if z != 0:
                    raise ValueError("full purchase must have zero reserve")
            elif not 0 < z < 1 - self.target * self.stake:
                raise ValueError("invalid reserve")
            if self.stake == 0 and z != 1 - p:
                raise ValueError("cash must remain cash")

    def factor(self, x: int, p: float, y: float | None) -> float:
        if not self.stake:
            return 1.0
        if y is None:
            return self.reserve[x] / (1 - p)
        return (1 + self.stake * (y - self.target) - self.reserve[x]) / p


@dataclass(frozen=True)
class Decision:
    """Announced before starting a seed, including what happens in every bin."""

    propensity: tuple[float, ...]
    up: Bet
    down: Bet
    price: float = 0.0

    def __post_init__(self):
        if not isfinite(self.price) or self.price < 0:
            raise ValueError("invalid price")
        self.up.validate(self.propensity)
        self.down.validate(self.propensity)

    def observe(self, x: int, y: float | None) -> tuple[float, float]:
        if type(x) is not int or not 0 <= x < len(self.propensity):
            raise ValueError("invalid checkpoint")
        p = self.propensity[x]
        if (y is None and p == 1) or (y is not None and (y not in YS or p == 0 or type(y) is bool)):
            raise ValueError("invalid or missing endpoint")
        return self.up.factor(x, p, y), self.down.factor(x, p, None if y is None else 1 - y)


class Direction:
    def __init__(self):
        self.increments = []
        self.current = [0.0, 0.0]
        self.peak = [0.0, 0.0]

    def add(self, bet: Bet, factor: float, targets: tuple[float, float]):
        if factor <= 0 or not isfinite(factor):
            raise ValueError("invalid evidence increment")
        g = log(factor)
        self.increments.append((g, bet.stake, bet.target))
        for i, u in enumerate(targets):
            self.current[i] += g - log1p(bet.stake * (u - bet.target))
            self.peak[i] = max(self.peak[i], self.current[i])

    def maximum(self, u: float) -> float:
        """Peak log wealth at candidate mean u over the entire visible prefix."""
        s = peak = 0.0
        for gain, stake, t in self.increments:
            s += gain - log1p(stake * (u - t))
            peak = max(peak, s)
        return peak

    def lower(self, cut: float) -> float:
        """Round the lower confidence limit outwards."""
        if self.maximum(0.0) < cut:
            return 0.0
        if self.maximum(1.0) >= cut:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(42):
            mid = (lo + hi) / 2
            if self.maximum(mid) >= cut:
                lo = mid
            else:
                hi = mid
        return lo


class Evidence:
    """Two monotone e-process families, one per direction."""

    def __init__(self, comparisons: int, alpha: float = 0.05, low: float = 0.35):
        if (
            type(comparisons) is not int
            or comparisons < 1
            or not 0 < alpha < 1
            or not 0 < low < 0.5
        ):
            raise ValueError("invalid family or thresholds")
        self.targets = (low, 1 - low)
        self.cut = log(2 * comparisons / alpha)
        self.up, self.down = Direction(), Direction()
        self.status = "unresolved"

    def interval(self):
        if self.status == "conflict":
            return None
        return self.up.lower(self.cut), 1 - self.down.lower(self.cut)

    def covered(self, m: float) -> bool:
        if not 0 <= m <= 1:
            raise ValueError("mean lies outside the support")
        return self.up.maximum(m) < self.cut and self.down.maximum(1 - m) < self.cut

    def witness(self, region: str) -> float | None:
        """Exhibit a retained point. Outward interval rounding can hide an empty set."""
        low, high = self.targets
        left, right = {"superior": (high, 1.0), "inferior": (0.0, low), "equivalent": (low, high)}[
            region
        ]
        for _ in range(55):
            mid = (left + right) / 2
            if not left < mid < right:
                return None
            up = self.up.maximum(mid) >= self.cut
            down = self.down.maximum(1 - mid) >= self.cut
            if not up and not down:
                return mid
            if up and down:
                return None
            if up:
                left = mid
            else:
                right = mid
        return None

    def add(self, decision: Decision, x: int, y: float | None) -> tuple[float, float]:
        u, d = decision.observe(x, y)
        self.up.add(decision.up, u, self.targets)
        self.down.add(decision.down, d, self.targets)
        above, below = self.up.peak, self.down.peak
        candidate = "unresolved"
        if above[1] >= self.cut:
            candidate = "superior"
        elif below[1] >= self.cut:
            candidate = "inferior"
        elif min(above[0], below[0]) >= self.cut:
            candidate = "equivalent"
        if candidate != "unresolved" and self.witness(candidate) is None:
            candidate = "conflict"
        self.status = candidate
        return u, d
