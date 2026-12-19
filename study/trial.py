"""An observation firewall between a training environment and a decision agent."""

from __future__ import annotations

from time import perf_counter_ns, thread_time_ns

from .common import SPEC, seed
from .controller import Controller, pack, unpack
from .gates import fixed_miss, mixture_peak
from .worlds import source, truth, truth_after


def parameters(key, k, c=1, d=7):
    n = SPEC["full_pairs_per_comparison"]
    # Fresh randomization namespace for decisions. No dataset or trace identifier
    # is passed to a policy. The same coins are used for matched designs.
    return k, n, c, d, seed("policy-coins", key)


def conduct(method, world, params, collect=True):
    """Only screen and settle convey scores. No timings enter policy state."""
    begin = perf_counter_ns()
    init_cpu = thread_time_ns()
    ctrl = Controller(method, *params)
    setup_cpu = thread_time_ns() - init_cpu
    setup_wall = perf_counter_ns() - begin
    decisions = []
    events = []
    timers = []
    agent_cpu, agent_wall, work_cpu, work_wall = setup_cpu, setup_wall, 0, 0
    w, c = perf_counter_ns(), thread_time_ns()
    while True:
        launch = ctrl.launch()
        if launch is None:
            agent_cpu += thread_time_ns() - c
            agent_wall += perf_counter_ns() - w
            break
        i, n, plan, refresh = launch
        agent_cpu += thread_time_ns() - c
        agent_wall += perf_counter_ns() - w
        if collect and refresh:
            decisions.append([len(events), i, *pack(plan)])
        w, c = perf_counter_ns(), thread_time_ns()
        x = world.start(i, n)
        cpu1 = thread_time_ns() - c
        wall1 = perf_counter_ns() - w
        w, c = perf_counter_ns(), thread_time_ns()
        buy, ticket = ctrl.screen(x)
        agent_cpu += thread_time_ns() - c
        agent_wall += perf_counter_ns() - w
        cpu2 = wall2 = 0
        if buy:
            w, c = perf_counter_ns(), thread_time_ns()
            y = world.finish()
            cpu2 = thread_time_ns() - c
            wall2 = perf_counter_ns() - w
        else:
            y = -1
        work_cpu += cpu1 + cpu2
        work_wall += wall1 + wall2
        if collect:
            events.append([i, x, y, ticket])
            if world.key[0] == "live":
                timers.append([cpu1, wall1, cpu2, wall2])
        w, c = perf_counter_ns(), thread_time_ns()
        ctrl.settle(y)
    w, c = perf_counter_ns(), thread_time_ns()
    result = ctrl.finish()
    agent_cpu += thread_time_ns() - c
    agent_wall += perf_counter_ns() - w
    elapsed = perf_counter_ns() - begin
    record = {
        "key": list(world.key),
        "method": method.name,
        "parameters": list(params),
        "events": events,
        "plans": decisions,
        "result": result,
        "clock_ns": [agent_cpu, agent_wall, work_cpu, work_wall, elapsed],
    }
    if timers:
        record["device_ns"] = timers
    if world.key[0] in ("zoo", "live"):
        record["origin"] = world.entries
    if world.key[0] == "zoo":
        record["serial_seconds"] = world.seconds
    return record, ctrl


def run(key, method, c=1, d=7, collect=True):
    world = source(key)
    return conduct(method, world, parameters(key, world.k, c, d), collect)


def classify(result, means):
    truths = [truth(m) for m in means]
    resolved = [a not in ("unresolved", "conflict") for a in result["answers"]]
    wrong = [ok and a != t for ok, a, t in zip(resolved, result["answers"], truths)]
    correct = int(all(resolved) and not any(wrong))
    return correct, int(any(wrong)), int(all(resolved)), truths


def score(record, ctrl):
    """Scoring is a separate phase. A controller never receives means or coverage."""
    means, ties = truth_after(tuple(record["key"]))
    result = record["result"]
    correct, false, resolved, truths = classify(result, means)
    misses = []
    for i, (arm, m) in enumerate(zip(ctrl.arms, means)):
        if arm.kind in ("fixed", "group"):
            miss = any(fixed_miss(n, s, m, arm.error) for n, s in arm.looks)
        elif arm.kind == "mixture":
            history = [y for j, _, y, _ in record["events"] if j == i]
            miss = (
                max(mixture_peak(history, m), mixture_peak([2 - y for y in history], 1 - m))
                >= arm.evidence.cut
            )
        else:
            miss = not arm.evidence.covered(m)
        misses.append(int(miss))
    if false and not any(misses):
        raise ValueError("false claim with covered target")
    return {
        "correct": correct,
        "false": false,
        "resolved": resolved,
        "coverage": 1 - int(any(misses)),
        "truths": truths,
        "means": means,
        "ties": ties,
        "charged": result["used"] if correct else result["budget"],
    }


def replay(record, method, until=None, verify_plans=True, show=None):
    """Rebuild the controller from a recorded prefix, with no simulator or truth input."""
    if record["method"] != method.name:
        raise ValueError("different policy")
    params = record["parameters"]
    ctrl = Controller(method, *params)
    if until is not None and not 1 <= until <= len(record["events"]):
        raise ValueError("invalid prefix")
    pi = 0
    for step, event in enumerate(record["events"]):
        # With --recorded, recover the exact historical stakes even on a
        # platform with a different math library. Always verify coin and gate.
        supplied = None
        if not verify_plans and pi < len(record["plans"]) and record["plans"][pi][0] == step:
            supplied = unpack(record["plans"][pi][2:])
        launch = ctrl.launch(supplied)
        if launch is None:
            raise ValueError("continued after stop")
        i, n, plan, refresh = launch
        if refresh:
            if pi >= len(record["plans"]) or record["plans"][pi] != [step, i, *pack(plan)]:
                raise ValueError(f"plan mismatch at step {step}")
            pi += 1
        if event[0] != i:
            raise ValueError("schedule mismatch")
        _, x, y, coin = event
        buy, ticket = ctrl.screen(x)
        if ticket != coin or buy != (y >= 0):
            raise ValueError("false disclosure")
        ctrl.settle(y)
        if show is not None:
            a = ctrl.arms[i]
            show(
                {
                    "step": step + 1,
                    "comparison": i,
                    "seed": n,
                    "plan": pack(plan),
                    "bin": x,
                    "ticket": ticket,
                    "bought": buy,
                    "terminal": y if buy else None,
                    "cost": ctrl.budget - ctrl.left,
                    "up": list(a.evidence.up.peak),
                    "down": list(a.evidence.down.peak),
                    "looks": list(a.looks),
                    "answer": a.status,
                }
            )
        if until == step + 1:
            return ctrl
    if pi != len(record["plans"]) or ctrl.launch() is not None or ctrl.finish() != record["result"]:
        raise ValueError("incomplete or inconsistent stop")
    return ctrl
