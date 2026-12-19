"""An exact last-screen decision for a single one-sided comparison.

The controller sees only a discrete checkpoint X or a binary observation J.
The environment is responsible for purchases and for hiding any tie coin.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from random import SystemRandom
from typing import Literal

Purchase = Callable[[Literal["direct", "screen", "extend"]], int]
Coin = Callable[[Fraction], bool]


@dataclass(frozen=True)
class Rule:
    """A precommitted directional test with at most n endpoints and one extra screen."""

    n: int
    t: Fraction
    r: Fraction
    replace: frozenset[int]

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1:
            raise ValueError("n must be a positive endpoint cap")
        if not isinstance(self.t, Fraction) or not isinstance(self.r, Fraction):
            raise TypeError("use fractions for the boundary and mixing probability")
        for key in ("t", "r"):
            v = getattr(self, key)
            object.__setattr__(self, key, Fraction(int(v.numerator), int(v.denominator)))
        if not 0 < self.t < 1 or not 0 < self.r <= 1:
            raise ValueError("outside the one-screen band")
        if not isinstance(self.replace, frozenset) or any(
            type(v) is not int or v < 0 for v in self.replace
        ):
            raise ValueError("replacement bins must be a frozen set of nonnegative integers")

    @property
    def level(self):
        return self.t**self.n * (1 + self.r * (1 - self.t))

    @classmethod
    def fit(cls, n: int, boundary: Fraction, level: Fraction, pilot: Sequence[Sequence[int]] = ()):
        """Pilot rows are (loss, tie, win) counts by bin. No pilot means complete pairs.

        Use a separate pilot. Validation must hold at every possible pilot output.
        """
        if not isinstance(boundary, Fraction) or not isinstance(level, Fraction):
            raise TypeError("use exact rational arguments")
        boundary = Fraction(int(boundary.numerator), int(boundary.denominator))
        level = Fraction(int(level.numerator), int(level.denominator))
        if type(n) is not int or n < 1 or not 0 < boundary < 1:
            raise ValueError("invalid cap or boundary")
        r = (level / boundary**n - 1) / (1 - boundary)
        if any(len(row) != 3 or any(type(v) is not int or v < 0 for v in row) for row in pilot):
            raise ValueError("each row must contain three nonnegative counts")
        size = sum(sum(row) for row in pilot)
        if not size:
            return cls(n, boundary, r, frozenset())
        q = Fraction(sum(y + 2 * z for _, y, z in pilot), 2 * size)
        threshold = (q - boundary) / (1 - boundary)
        chosen = frozenset(
            i for i, (x, y, z) in enumerate(pilot) if y + 2 * z < threshold * 2 * (x + y + z)
        )
        return cls(n, boundary, r, chosen)

    def test(self, buy: Purchase, coin: Coin | None = None) -> bool:
        """Return rejection or no conclusion. False is never a reverse claim.

        'direct' buys a fresh full pair and 'extend' buys the open endpoint.
        Each must disclose only J in {0,1}. 'screen' opens a new pair and
        discloses only its bin. Starting fresh discards any open pair.
        """
        if coin is None:
            rng = SystemRandom()

            def sample(p):
                return rng.randrange(p.denominator) < p.numerator

            coin = sample

        def hit(action):
            result = buy(action)
            if result not in (0, 1):
                raise ValueError("endpoint must be a binary hit")
            return bool(result)

        for _ in range(self.n - 1):
            if not hit("direct"):
                return False
        if not self.replace:
            return coin(self.r * self.t) or hit("direct")
        x = buy("screen")
        if type(x) is not int or x < 0:
            raise ValueError("invalid bin")
        if x in self.replace:
            return hit("direct" if coin(self.r) else "extend")
        return coin(self.r * self.t) or hit("extend")
