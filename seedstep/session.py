"""Sequential experiment protocol. The controller has no reference to a training source."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .evidence import Evidence
from .policy import Counts, choose


@dataclass(frozen=True)
class Design:
    comparisons: int = 2
    bins: int = 2
    budget: int = 640
    start: int = 1
    extra: int = 7
    alpha: float = 0.05
    low: float = 0.35
    coins: int = 41
    method: str = "finite"

    def __post_init__(self):
        for value in (self.comparisons, self.bins, self.budget, self.start, self.extra):
            if type(value) is not int or value < 1:
                raise ValueError("positive integer dimensions and costs required")
        if type(self.coins) is not int or self.method not in ("finite", "stationary", "full"):
            raise ValueError("bad coin seed or method")
        Evidence(self.comparisons, self.alpha, self.low)


class Controller:
    """The only public operations in a round are start, screen and settle."""

    def __init__(self, design: Design):
        self.design = design
        self.remaining = design.budget
        self.rng = random.Random(design.coins)
        self.counts = [Counts(design.bins) for _ in range(design.comparisons)]
        self.evidence = [
            Evidence(design.comparisons, design.alpha, design.low) for _ in self.counts
        ]
        self.pending = self.observed = None
        self.last = -1

    def available(self):
        return [i for i, e in enumerate(self.evidence) if e.status == "unresolved"]

    def start(self) -> dict:
        if self.pending is not None:
            raise RuntimeError("previous seed not settled")
        todo = self.available()
        d = self.design
        if not todo or self.remaining < d.start + d.extra:
            raise StopIteration
        # Cycle over unresolved comparisons. A new seed can only start if
        # completion is affordable regardless of what its checkpoint reveals.
        i = next((j for j in todo if j > self.last), todo[0])
        law = self.counts[i].forecast()
        plan = choose(law, self.evidence[i], d.start, d.extra, self.remaining, d.method)
        event = {
            "comparison": i,
            "seed_index": self.counts[i].n,
            "action": "switch" if self.last not in (-1, i) else "fresh",
            "before": self.remaining,
            "plan": asdict(plan),
        }
        self.last = i
        self.pending = (i, plan)
        self.remaining -= d.start
        return event

    def screen(self, x: int) -> dict:
        if self.pending is None or self.observed is not None:
            raise RuntimeError("screen out of order")
        if type(x) is not int or not 0 <= x < self.design.bins:
            raise ValueError("bad checkpoint bin")
        _, plan = self.pending
        p = plan.propensity[x]
        # Exact Bernoulli for the declared binary float. Independent from training.
        top, den = p.as_integer_ratio()
        ticket = self.rng.randrange(den)
        pay = ticket < top
        self.observed = (x, pay)
        if pay:
            self.remaining -= self.design.extra
        return {"bin": x, "propensity": p, "ticket": ticket, "extend": pay}

    def settle(self, y: float | None) -> dict:
        if self.observed is None:
            raise RuntimeError("no pending checkpoint")
        i, plan = self.pending
        x, paid = self.observed
        if paid != (y is not None) or (paid and type(y) not in (float, int)):
            raise ValueError("endpoint disclosure does not match purchase")
        e = self.evidence[i]
        factors = e.add(plan, x, y)
        self.counts[i].add(x, y)
        self.pending = self.observed = None
        return {
            "endpoint": y,
            "factors": factors,
            "after": self.remaining,
            "peak_up": list(e.up.peak),
            "peak_down": list(e.down.peak),
            "conclusion": e.status,
        }

    def report(self):
        if self.pending is not None:
            raise RuntimeError("cannot decide on an unsettled seed")
        return {
            "spent": self.design.budget - self.remaining,
            "reason": "budget"
            if self.available()
            else ("conflict" if any(e.status == "conflict" for e in self.evidence) else "settled"),
            "answers": [
                {
                    "status": e.status,
                    "interval": e.interval(),
                    "starts": c.n,
                    "extensions": sum(map(sum, c.paid)),
                }
                for e, c in zip(self.evidence, self.counts)
            ],
        }


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def seal(prev, event):
    return hashlib.sha256((prev + canonical(event)).encode()).hexdigest()


def run(design: Design, source, path: Path) -> dict:
    """source.start(i,n) returns an integer bin, source.finish() a purchased payoff.

    The environment never receives the controller's random coin. Refuse to
    overwrite a prior run. A prefix ending mid-round cannot support a new result.
    """
    controller = Controller(design)
    head = ""
    with path.open("x", encoding="utf-8") as stream:

        def write(event):
            nonlocal head
            head = seal(head, event)
            print(canonical({"event": event, "sha256": head}), file=stream, flush=True)

        write({"version": 1, "design": asdict(design)})
        while True:
            try:
                launch = controller.start()
            except StopIteration:
                break
            write(launch)
            x = source.start(launch["comparison"], launch["seed_index"])
            screen = controller.screen(x)
            write(screen)
            write(controller.settle(source.finish() if screen["extend"] else None))
        report = controller.report()
        write(report)
    return {"report": report, "sha256": head}


def audit(path: Path, until: int | None = None, expected: str | None = None, show=None):
    """Read forward only, without a training oracle. 'until' counts settled seeds."""
    if until is not None and (until < 1 or expected is not None):
        raise ValueError("choose a positive prefix length or an expected full-log digest")
    head, rounds = "", 0
    with path.open(encoding="utf-8") as stream:

        def read():
            nonlocal head
            line = stream.readline()
            if not line:
                raise ValueError("incomplete ledger")
            item = json.loads(line)
            event = item["event"]
            head = seal(head, event)
            if item != {"event": event, "sha256": head} or canonical(item) != line.rstrip("\n"):
                raise ValueError(f"broken chain after {rounds} seeds")
            return event

        def check(event, predicted):
            if canonical(event) != canonical(predicted):
                raise ValueError(f"invalid transition at seed {rounds + 1}")

        header = read()
        d = Design(**header["design"])
        check(header, {"version": 1, "design": asdict(d)})
        controller = Controller(d)
        while True:
            try:
                launch = controller.start()
            except StopIteration:
                break
            check(read(), launch)
            screen = read()
            check(screen, controller.screen(screen["bin"]))
            settled = read()
            check(settled, controller.settle(settled["endpoint"]))
            rounds += 1
            if show:
                show({"round": rounds, "launch": launch, "screen": screen, "settlement": settled})
            if until == rounds:
                return {
                    "rounds": rounds,
                    "sha256": head,
                    "prefix": True,
                    "answers": controller.report()["answers"],
                }
        if until:
            raise ValueError("requested prefix extends past stop")
        report = controller.report()
        check(read(), report)
        if stream.read(1):
            raise ValueError("data after stop")
        if expected is not None and expected != head:
            raise ValueError("ledger does not match published digest")
        return {"report": report, "rounds": rounds, "sha256": head}
