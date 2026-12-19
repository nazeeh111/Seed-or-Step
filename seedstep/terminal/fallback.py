"""Spend the last spare screen, with a second chance after a specific miss."""

from dataclasses import dataclass
from fractions import Fraction as F
from random import SystemRandom

from . import Coin, Purchase, Rule


def profile(counts):
    """Return the marginal hit probability and each bin's (mass, hit mass)."""
    total = sum(sum(row) for row in counts)
    if not total:
        raise ValueError("an empirical law needs observations")
    cells = tuple((F(sum(row), total), F(row[1] + 2 * row[2], 2 * total)) for row in counts)
    return sum(z[1] for z in cells), cells


def complete(q, n, t, r, c=1, d=1):
    return (
        q ** (n - 1) * (q + r * t * (1 - q)),
        (c + d) * (sum(q**j for j in range(n)) - r * t * q ** (n - 1)),
    )


@dataclass(frozen=True)
class Fallback(Rule):
    """Binary test with a reserved fallback on a penultimate miss.

    The no-replacement case goes straight to the fast complete-only comparator.
    Price is foregone rejection probability per unit of additional work.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.n < 2:
            raise ValueError("the fallback requires at least two affordable endpoints")

    @classmethod
    def fit(cls, n, boundary, level, pilot=(), *, price=F(0), screen_cost=1, extension_cost=1):
        fast = super().fit(n, boundary, level, pilot)
        c, d = screen_cost, extension_cost
        if (
            any(type(k) is not int or k <= 0 for k in (c, d))
            or not isinstance(price, F)
            or price < 0
        ):
            raise ValueError("positive integer costs and nonnegative rational price required")
        price = F(int(price.numerator), int(price.denominator))
        if not sum(sum(row) for row in pilot):
            return cls(n, fast.t, fast.r, frozenset())
        q, cells = profile(pilot)
        t = fast.t
        low = set()
        if t < q < 1:
            fixed = c * t
            if n == 2:
                fixed += t * (1 - q) * c / q
            surplus = -price * fixed
            for x, (p, hits) in enumerate(cells):
                if not p:
                    continue
                u = hits / p
                cost = c + d * t
                if n == 2:
                    cost += t * (1 - q) * d / q
                else:
                    cost += (c + d) * t * (1 - q) * u / q**2
                score = (q - t) * (1 - u / q) - price * cost
                if score > 0:
                    low.add(x)
                    surplus += p * score
            if surplus <= 0:
                low.clear()
        return cls(n, t, fast.r, frozenset(low))

    def test(self, buy: Purchase, coin: Coin | None = None) -> bool:
        if not self.replace:
            return super().test(buy, coin)
        if coin is None:
            random = SystemRandom()

            def draw(p):
                return random.randrange(p.denominator) < p.numerator

            coin = draw

        def low():
            x = buy("screen")
            if type(x) is not int or x < 0:
                raise ValueError("invalid screen")
            return x in self.replace

        def hit(action):
            y = buy(action)
            if y not in (0, 1):
                raise ValueError("a binary endpoint is required")
            return bool(y)

        if self.n == 2:
            if not hit("direct"):
                return coin(self.r * self.t) and low() and hit("extend")
        else:
            remembered = low()
            if not hit("extend"):
                return False
            for _ in range(self.n - 3):
                if not hit("direct"):
                    return False
            if not hit("direct"):
                return remembered and coin(self.r * self.t) and hit("direct")

        if low():
            return hit("direct" if coin(self.r) else "extend")
        return coin(self.r * self.t) or hit("extend")

    def expectation(self, counts, screen_cost=1, extension_cost=1):
        """Evaluate a fixed policy on any empirical law, using exact arithmetic."""
        if any(len(row) != 3 or any(type(v) is not int or v < 0 for v in row) for row in counts):
            raise ValueError("expected rows of loss/tie/win counts")
        q, cells = profile(counts)
        n, r, t = self.n, self.r, self.t
        c, d = screen_cost, extension_cost
        if any(type(k) is not int or k <= 0 for k in (c, d)):
            raise ValueError("use positive integer costs")
        base, work = complete(q, n, t, r, c, d)
        if not self.replace:
            return base, work
        mass = sum(p for x, (p, _) in enumerate(cells) if x in self.replace)
        hits = sum(h for x, (_, h) in enumerate(cells) if x in self.replace)
        gain = r * q ** (n - 2) * (q - t) * (q * mass - hits)
        extra = r * q ** (n - 1) * (c * t + (c + d * t) * mass)
        if n == 2:
            extra += r * t * (1 - q) * (c + d * mass)
        else:
            extra += r * t * (1 - q) * q ** (n - 3) * (c + d) * hits
        return base + gain, work + extra
