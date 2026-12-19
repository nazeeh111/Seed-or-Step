"""Policy library. Every entry receives the same public state."""

from __future__ import annotations

import math
from dataclasses import dataclass

from seedstep.evidence import Bet, Decision
from seedstep.policy import proposal
from seedstep.solver import Law

from .fast import solve

FULL = (1.0, 1.0, 1.0)
CASH = Decision(FULL, Bet(0.35, 0.0, (0.0,) * 3), Bet(0.35, 0.0, (0.0,) * 3))


@dataclass(frozen=True)
class Method:
    name: str
    kind: str
    stake: float = 1.0
    schedule: str = "cycle"
    stop: bool = True
    block: int = 8
    prior: float = 0.5
    warm: int = 4
    tuning: tuple = ()


def forecast(counts, prior):
    def smooth(r):
        total = sum(r) + 3 * prior
        return tuple((x + prior) / total for x in r)

    return Law(smooth(counts.seen), tuple(smooth(row) for row in counts.paid))


def variance_design(law, c, d):
    """Minimize (c+d E p)(Var E[Y|X]+E[Var(Y|X)/p]) with a saturation set."""
    mean = law.mean
    moments = [(0.5 * r[1] + r[2], 0.25 * r[1] + r[2]) for r in law.conditional]
    variances = [max(0.0, s - m * m) for m, s in moments]
    between = sum(w * (m - mean) ** 2 for w, (m, _) in zip(law.mass, moments))
    capped = set()
    while True:
        base = between + sum(law.mass[i] * variances[i] for i in capped)
        cost = c + d * sum(law.mass[i] for i in capped)
        if base < 1e-15:
            return FULL
        p = tuple(
            1.0 if i in capped else math.sqrt(cost * v / (d * base))
            for i, v in enumerate(variances)
        )
        new = {i for i, u in enumerate(p) if u > 1.0}
        if not new:
            return p
        capped.update(new)


def distribution(kind, law, t, c, d, b, options):
    if kind in ("full", "finite", "stationary"):
        sol = solve(law, t, c, d, b, kind)
        return (sol.probability if sol.stake > 1e-8 else FULL), sol.price
    if kind == "variance":
        return variance_design(law, c, d), 0.0
    if kind == "constant":
        return (options[0],) * 3, 0.0
    if kind == "rollout":
        price = solve(law, t, c, d, b, "full").growth * (
            (b - c) // (c + d) - (b - c - d) // (c + d)
        )
        sol = solve(law, t, c, d, b, "price", (price,))
        return (sol.probability if sol.stake > 1e-8 else FULL), price
    raise ValueError("unknown allocation")


def make_decision(law, targets, props, price, c, d, b, scale):
    # A representable coin, common to all compared acquisition policies.
    # Keep support in rare bins. Re-profile the stakes after this rounding.
    probs = tuple(min(1.0, max(1 / 64, round(p * 65536) / 65536)) for p in props)
    bets = []
    for q, t in zip((law, law.reflected()), targets):
        if q.mean <= t + 1e-9:
            bets.append(Bet(t, 0.0, tuple(1 - p for p in probs)))
            continue
        sol = solve(q, t, c, d, b, "fixed", (*probs, -1.0))
        adjusted = round(min(scale * sol.stake, 0.995 / t), 9)
        if adjusted < 1e-8:
            bets.append(Bet(t, 0.0, tuple(1 - p for p in probs)))
            continue
        s = solve(q, t, c, d, b, "fixed", (*probs, adjusted))
        # Rounding of the split never changes the pointwise identity.
        reserve = tuple(
            0.0 if p == 1.0 else max(1e-13, min(1 - t * adjusted - 1e-13, round(z, 12)))
            for p, z in zip(probs, s.reserve)
        )
        bets.append(Bet(t, adjusted, reserve))
    return Decision(probs, *bets, price)


def planned(method, arm, c, d, b, planner_seed):
    """The budget supplied here is the deployable local remaining allocation."""
    if method.kind in ("fixed", "group", "mixture"):
        return CASH
    law = forecast(arm.counts, method.prior)
    targets, side = proposal(law, arm.evidence)
    kind = method.kind
    if kind == "last":
        kind = "full" if b < 2 * c + d else "stationary"
    if arm.counts.n < method.warm:
        kind = "full"
    if kind == "challenger":
        from .challenger import plan

        return plan(law, arm.evidence, targets, side, c, d, b, method, planner_seed, arm.counts)
    if kind == "agent":
        from .agents import plan

        return plan(law, arm.evidence, targets, side, c, d, b, method, planner_seed, arm.counts)
    q = law.reflected() if side else law
    props, price = distribution(kind, q, targets[side], c, d, b, method.tuning)
    return make_decision(law, targets, props, price, c, d, b, method.stake)
