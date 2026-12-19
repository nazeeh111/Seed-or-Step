"""Closed-loop policy runner. It never receives a simulator or a trace handle."""

from __future__ import annotations

import math
import random

from seedstep.evidence import Bet, Decision, Evidence
from seedstep.policy import Counts

from .common import seed
from .designs import planned
from .gates import declaration, fixed_cut, fixed_hits, mixture, mixture_peak


def pack(plan):
    def store(bet):
        return [bet.target, bet.stake, *bet.reserve]

    return [
        *[int(p * 65536) for p in plan.propensity],
        store(plan.up),
        store(plan.down),
        round(plan.price, 9),
    ]


def unpack(obj):
    if len(obj) != 6 or any(len(x) != 5 for x in obj[3:5]):
        raise ValueError("malformed plan")

    def bet(v):
        return Bet(v[0], v[1], tuple(v[2:]))

    return Decision(tuple(v / 65536 for v in obj[:3]), bet(obj[3]), bet(obj[4]), obj[5])


def looks(method, n, k, i):
    if method.kind == "fixed":
        ratio = (
            sum(method.tuning) / len(method.tuning)
            if k == 1
            else method.tuning[min(i, len(method.tuning) - 1)]
        )
        return (round(ratio * n),)
    if method.kind == "group":
        return tuple(sorted({round(r * n) for r in method.tuning if r <= k}))
    return ()


class Arm:
    """State of one registered comparison."""

    def __init__(self, k, method, grid):
        self.counts = Counts(3)
        self.evidence = Evidence(k)
        self.grid = grid
        self.error = 0.05 / (2 * k * max(1, len(grid)))
        self.kind = method.kind
        self.history = []
        self.status = "unresolved"
        self.hits = [False] * 4
        self.score = [0, 0, 0]
        self.looks = []
        self.spent = 0
        self.last_plan = None
        self.replan = 0

    def consume(self, x, y, plan, cost):
        # y is a ternary integer. -1 denotes no purchase.
        if y not in (-1, 0, 1, 2) or x not in (0, 1, 2):
            raise ValueError("unknown category")
        endpoint = y / 2 if y >= 0 else None
        self.counts.add(x, endpoint)
        self.history.append(y)
        self.spent += cost
        if y >= 0:
            self.score[y] += 1
        n = self.counts.n
        e = self.evidence
        if self.kind in ("fixed", "group", "mixture"):
            if y < 0:
                raise ValueError("full design omitted an endpoint")
            if self.kind == "mixture":
                for direction, r in ((e.up, self.score), (e.down, self.score[::-1])):
                    direction.current = [mixture(r, t) for t in e.targets]
                    direction.peak = list(map(max, direction.peak, direction.current))
                self.hits = [v >= e.cut for v in e.up.peak + e.down.peak]
            elif n in self.grid:
                total = self.score[1] + 2 * self.score[2]
                self.looks.append((n, total))
                hit = fixed_hits(n, total, self.error, e.targets[0])
                self.hits = [a or b for a, b in zip(self.hits, hit)]
            self.status = declaration(self.hits)
        else:
            # A common monotone family for all selective policies. Numerical
            # confidence limits are computed on demand, outside scheduling.
            f, g = plan.observe(x, endpoint)
            e.up.add(plan.up, f, e.targets)
            e.down.add(plan.down, g, e.targets)
            self.hits = [v >= e.cut for v in e.up.peak + e.down.peak]
            self.status = declaration(self.hits)
        return self.status

    def finalize(self):
        """Refuse a declaration if the intersection of confidence sets is empty.

        Any point in the running set is a witness. Try common witnesses first.
        If both directions exclude a point, monotonicity implies an empty set.
        """
        if self.status in ("unresolved", "conflict"):
            return
        e = self.evidence

        def excludes(m):
            if self.kind in ("fixed", "group"):
                return (
                    any(s >= fixed_cut(n, m, self.error) for n, s in self.looks),
                    any(2 * n - s >= fixed_cut(n, 1 - m, self.error) for n, s in self.looks),
                )
            if self.kind == "mixture":
                return (
                    mixture_peak(self.history, m) >= e.cut,
                    mixture_peak([2 - y for y in self.history], 1 - m) >= e.cut,
                )
            return e.up.maximum(m) >= e.cut, e.down.maximum(1 - m) >= e.cut

        left, right = {
            "equivalent": (0.35, 0.65),
            "superior": (0.65, 1.0),
            "inferior": (0.0, 0.35),
        }[self.status]
        for _ in range(30):
            mid = (left + right) / 2
            up, down = excludes(mid)
            if not up and not down:
                return
            if up and down:
                break
            if up:
                left = mid
            else:
                right = mid
        self.status = "conflict"

    def progress(self):
        e = self.evidence
        return max(e.up.peak[1], e.down.peak[1], min(e.up.peak[0], e.down.peak[0])) / e.cut


class Controller:
    def __init__(self, method, k, n, c, d, nonce):
        if k not in (1, 2) or not (n >= 1 and c >= 1 and d >= 1):
            raise ValueError("invalid workload")
        self.method, self.k, self.n, self.c, self.d = method, k, n, c, d
        self.budget = k * n * (c + d)
        self.cap = n * (c + d)
        self.left = self.budget
        self.nonce = nonce
        self.coins = [random.Random(seed("decision", nonce, i)) for i in range(k)]
        self.arms = [Arm(k, method, looks(method, n, k, i)) for i in range(k)]
        self.last = -1
        self.switches = 0
        self.steps = 0
        self.pending = None
        self.screened = None
        self.claims = []

    def _eligible(self, i):
        a = self.arms[i]
        if self.method.stop and a.status != "unresolved":
            return False
        if self.method.schedule == "split" and self.cap - a.spent < self.c + self.d:
            return False
        return not (a.grid and a.counts.n >= a.grid[-1])

    def _pick(self, pool):
        if self.method.schedule == "block":
            return pool[0]
        if self.method.schedule == "boundary":
            # A threshold analogue of sampling the most ambiguous active arm.
            def index(i):
                a = self.arms[i]
                n = a.counts.n
                if n < 4:
                    return (1, n * -1)
                m = (a.score[2] + a.score[1] / 2) / n
                distance = min(abs(m - 0.35), abs(m - 0.65))
                radius = math.sqrt(math.log(2 * self.k / 0.05) / (2 * n))
                return (0, radius - distance)

            return max(pool, key=index)
        if self.method.schedule == "finish":
            return max(pool, key=lambda i: (self.arms[i].progress(), -self.arms[i].spent))
        return next((i for i in pool if i > self.last), pool[0])

    def launch(self, supplied=None):
        if self.pending is not None:
            raise RuntimeError("an experiment is already pending")
        c, d = self.c, self.d
        pool = [i for i in range(self.k) if self._eligible(i)]
        if not pool or self.left < c + d:
            return None
        i = self._pick(pool)
        self.switches += int(self.last not in (-1, i))
        self.last = i
        arm = self.arms[i]
        n = arm.counts.n
        method = self.method
        # A receding-horizon estimate. The theorem is for a single known law.
        b = max(c + d, self.left // len(pool))
        if method.schedule == "split":
            b = self.cap - arm.spent
        refresh = n >= arm.replan or (
            b < 2 * c + d and arm.last_plan is not None and min(arm.last_plan.propensity) < 1
        )
        if refresh:
            arm.last_plan = (
                supplied
                if supplied is not None
                else planned(method, arm, c, d, b, seed("plan", self.nonce, i, n))
            )
            arm.replan = n + (method.block if n >= method.warm else method.warm)
        self.pending = (i, arm.last_plan)
        self.left -= c
        return i, n, arm.last_plan, refresh

    def screen(self, x):
        if self.pending is None or self.screened is not None:
            raise RuntimeError("unexpected checkpoint")
        if type(x) is not int or x not in (0, 1, 2):
            raise ValueError("unknown bin")
        i, plan = self.pending
        ticket = self.coins[i].getrandbits(16)
        buy = ticket < plan.propensity[x] * 65536
        self.screened = x, buy
        if buy:
            self.left -= self.d
        return buy, ticket

    def settle(self, y):
        if self.screened is None:
            raise RuntimeError("missing checkpoint")
        i, plan = self.pending
        x, buy = self.screened
        if type(y) is not int or (y >= 0) != buy:
            raise ValueError("outcome disclosure inconsistent with purchase")
        a = self.arms[i]
        prev = a.status
        a.consume(x, y, plan, self.c + self.d * buy)
        self.steps += 1
        self.pending = self.screened = None
        if a.status != prev and self.method.stop:
            a.finalize()
            self.claims.append([self.steps, self.budget - self.left, i, a.status])

    def finish(self):
        if self.pending is not None:
            raise RuntimeError("unsettled seed")
        claims = self.claims.copy()
        if not self.method.stop:
            for a in self.arms:
                a.finalize()
            claims = [
                [self.steps, self.budget - self.left, i, a.status]
                for i, a in enumerate(self.arms)
                if a.status != "unresolved"
            ]
        return {
            "answers": [a.status for a in self.arms],
            "claims": claims,
            "used": self.budget - self.left,
            "budget": self.budget,
            "starts": self.steps,
            "extensions": sum(sum(a.score) for a in self.arms),
            "switches": self.switches,
            "exhausted": self.left < self.c + self.d,
        }
