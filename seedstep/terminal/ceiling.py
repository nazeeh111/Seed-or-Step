"""How much can a checkpoint be worth? A binary power bound and matching policies.

One initial screen per fresh draw. Continuing it reveals that draw's label.
The optimizing alternative may have X = J. A hidden fair coin on a real tie
can make this ideal signal unattainable. Uniform size does not require X = J.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from random import SystemRandom

from . import Coin, Purchase


def rational(x):
    if not isinstance(x, F):
        raise TypeError("use fractions for probabilities")
    return F(int(x.numerator), int(x.denominator))


def trades(n: int, c: int, d: int, reserve=True):
    """Sharp integer conversion used by the upper bound, with all minimizers."""
    if type(reserve) is not bool or any(type(v) is not int or v < 1 for v in (n, c, d)) or n < 2:
        raise ValueError("need n >= 2 and positive integer screen and completion prices")
    costs = {j: F(j, j * (c + d) // c) for j in range(1, n + 1 - int(reserve))}
    beta = min(costs.values())
    return beta, tuple(j for j in costs if costs[j] == beta)


def root_above(x: F, k: int, bits=96):
    """Round the positive kth root in [0,1] upward to a dyadic rational."""
    x = rational(x)
    if not 0 <= x <= 1 or type(k) is not int or k <= 0 or type(bits) is not int or bits <= 0:
        raise ValueError("invalid root")
    scale = 1 << bits
    target = x.numerator * scale**k
    low, high = -1, scale
    while high - low > 1:
        j = (high + low) // 2
        if j**k * x.denominator >= target:
            high = j
        else:
            low = j
    return F(high, scale)


def exact_root(n, k):
    """Find a perfect kth power using only unbounded integer arithmetic."""
    if k == 1 or n < 2:
        return n
    lo, hi = 0, 1 << ((n.bit_length() + k - 1) // k)
    while hi - lo > 1:
        j = (hi + lo) // 2
        if j**k < n:
            lo = j
        else:
            hi = j
    return hi if hi**k == n else None


def point(t, q, beta, bits=96):
    """Use exact rational tangencies, else return a conservative upper bound."""
    j, m = beta.numerator, beta.denominator
    x = t**j * q ** (m - j)
    num = exact_root(x.numerator, m)
    if num is not None:
        den = exact_root(x.denominator, m)
        if den is not None:
            return F(num, den)
    return min(q, root_above(x, m, bits))


def envelope(n, t, r, q, c=1, d=1, reserve=True):
    """Complete power, best power with one extra start, and any-start upper bound.

    The second and third quantities optimize over alternative binary screen
    laws, subject to uniform size at most t^n * (1 + r * (1-t)).
    """
    t, r, q = map(rational, (t, r, q))
    beta, _ = trades(n, c, d, reserve)
    if not (0 < t < q <= 1 and 0 <= r <= 1):
        raise ValueError("outside the alternative or level band")
    if q == 1:
        return F(1), F(1), F(1)
    a = point(t, q, beta)
    base = q ** (n - 1) * (q + r * t * (1 - q))
    one = q**n * (1 + r * (1 - q))
    upper = min(F(1), q**n * (1 + r * (1 - t) * (1 - q) / (1 - a)))
    return base, one, upper


@dataclass(frozen=True)
class Witness:
    """Executable rational policy from the matching construction in the paper.

    A rational tangent point yields exact size control even when the ideal a
    is irrational. Use rejection(q, q) to certify attained power, separately
    from the envelope. Only the 0/1 screen and binary label may enter test().
    """

    n: int
    t: F
    r: F
    c: int
    d: int
    k: int
    a: F
    reserve: bool = True

    def __post_init__(self):
        for field in ("t", "r", "a"):
            object.__setattr__(self, field, rational(getattr(self, field)))
        _, choices = trades(self.n, self.c, self.d, self.reserve)
        if type(self.k) is not int or self.k not in choices:
            raise ValueError("not a minimizing trade")
        m = self.screens
        if not (
            0 < self.t < 1
            and 0 <= self.r <= 1
            and self.t <= self.a
            and F(m - 1, m + 1) <= self.a <= F(m, m + 1)
        ):
            raise ValueError("outside the tangent region")
        s, w = self.coefficients
        if s + w * self.t ** (m - self.k) > 1 or self.r * w > self.slots:
            raise ValueError("infeasible certificate or coin")

    @property
    def screens(self):
        return self.k * (self.c + self.d) // self.c

    @property
    def slots(self):
        return max(1, self.n - self.k)

    @property
    def coefficients(self):
        m, a, t = self.screens, self.a, self.t
        scale = (1 - t) / (m * (1 - a) ** 2)
        return scale * (m - (m + 1) * a), scale * t**self.k / a ** (m - 1)

    @classmethod
    def fit(cls, n, t, r, q, c=1, d=1, reserve=True):
        """Return a feasible ideal-screen witness if the construction applies."""
        t, r, q = map(rational, (t, r, q))
        if not (0 < t < q <= 1 and 0 <= r <= 1):
            raise ValueError("invalid band or alternative")
        beta, choices = trades(n, c, d, reserve)
        a = point(t, q, beta)
        for k in choices:
            m = k * (c + d) // c
            # Only a feasible candidate is ever returned. Clipping at a
            # rational endpoint preserves feasibility at an upper boundary.
            if t**k * q ** (m - k) > F(m, m + 1) ** m:
                continue
            # A binding coin constraint can rule out an upward-rounded
            # candidate. The adjacent lower point needs its own size check.
            for candidate in (min(a, F(m, m + 1)), a - F(1, 1 << 96)):
                try:
                    return cls(n, t, r, c, d, k, candidate, reserve)
                except ValueError:
                    continue
        return None

    def rejection(self, high, high_hit):
        x, p = map(rational, (high, high_hit))
        if not 0 <= p <= x <= 1:
            raise ValueError("invalid binary law")
        n, k, m = self.n, self.k, self.screens
        s, w = self.coefficients
        return p**n + self.r * (1 - x) * (s * p**n + w * x**m * p ** (n - k))

    def test(self, buy: Purchase, coin: Coin | None = None) -> bool:
        """A failed requirement ends the test without a rejection."""
        if coin is None:
            rng = SystemRandom()

            def sample(p):
                return rng.randrange(p.denominator) < p.numerator

            coin = sample

        def bit(op):
            z = buy(op)
            if type(z) is not int or z not in (0, 1):
                raise ValueError("only a binary screen or label can be disclosed")
            return bool(z)

        def high_hit():
            return bit("screen") and bit("extend")

        s, w = self.coefficients
        for i in range(self.n):
            if bit("screen"):
                if not bit("extend"):
                    return False
                continue
            if i == self.n - 1:
                return coin(self.r * s) and high_hit()
            if i >= self.slots or not coin(self.r * w / self.slots):
                return False
            if not all(bit("screen") for _ in range(self.screens)):
                return False
            return all(high_hit() for _ in range(self.n - self.k - i))
        return True
