"""Policies see only counters, settled evidence and a registered budget."""

from __future__ import annotations

from .evidence import Bet, Decision, Evidence
from .solver import Law, Plan, fixed, program, stage, stationary


class Counts:
    """The screen frequencies use all seeds. Outcomes use completed seeds within a bin."""

    def __init__(self, bins: int):
        self.seen = [0] * bins
        self.paid = [[0, 0, 0] for _ in range(bins)]

    @property
    def n(self):
        return sum(self.seen)

    def add(self, x, y):
        self.seen[x] += 1
        if y is not None:
            self.paid[x][int(2 * y)] += 1

    def forecast(self) -> Law:
        def freq(row):
            return tuple((k + 0.5) / (sum(row) + len(row) * 0.5) for k in row)

        return Law(freq(self.seen), tuple(freq(r) for r in self.paid))


def proposal(law: Law, evidence: Evidence):
    """Plan for the forecast region. For equivalence, fund the weaker required side."""
    lo, hi = evidence.targets
    m = law.mean
    if m > hi:
        return (hi, lo), 0
    if m < lo:
        return (lo, hi), 1
    return (lo, lo), int(
        evidence.down.peak[0] < evidence.up.peak[0]
        or (evidence.down.peak[0] == evidence.up.peak[0] and m > 0.5)
    )


def action(law: Law, targets: tuple[float, float], side: int, plan: Plan) -> Decision:
    """Use one randomization for both directions and fit the other side at fixed p."""
    props = plan.probability
    if not plan.stake or min(props) < 1e-6:
        props = (1.0,) * len(law.mass)
    bets = []
    for j, q in enumerate((law, law.reflected())):
        sol = plan if j == side and props == plan.probability else fixed(q, targets[j], props)
        bets.append(Bet(targets[j], sol.stake, sol.reserve))
    return Decision(props, *bets, price=plan.price)


def choose(law: Law, evidence: Evidence, start: int, extra: int, remaining: int, method="finite"):
    if remaining < start + extra:
        raise ValueError("cannot fund a complete pair")
    targets, side = proposal(law, evidence)
    q = law.reflected() if side else law
    t = targets[side]
    if method == "finite":
        _, plans = program(q, t, start, extra, remaining)
        plan = plans[-1]
    elif method == "stationary":
        plan = stationary(q, t, start, extra)
    elif method == "full":
        plan = stage(q, t, 0.0)
    else:
        raise ValueError(f"unknown method {method}")
    return action(law, targets, side, plan)
