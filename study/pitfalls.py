"""Negative controls. These intentionally invalid analyses never enter the ranking."""

import json
from math import comb

from .common import RESULTS, atomic
from .gates import fixed_cut


def tail(n, m, cut):
    return sum(comb(n, k) * m**k * (1 - m) ** (n - k) for k in range(n + 1) if 2 * k >= cut)


def naive_experiments():
    t = 0.65
    n = 64
    per_tail = 0.05 / 4
    cutoff = fixed_cut(n, t, per_tail)
    # A checkpoint coincides with a binary win. Funding all early leaders
    # and a tenth of the others changes the law of a paid observation.
    conditional = t / (t + 0.1 * (1 - t))
    ordinary = tail(n, t, cutoff)
    biased = tail(n, conditional, cutoff)
    repeat = 5
    duplicated = tail(n, t, fixed_cut(n * repeat, t, per_tail) / repeat)
    # Exact propagation of unrejected mass for unadjusted reuse of a
    # fixed-look cutoff every eight pairs at the same boundary.
    state = [1.0]
    history = []
    for j in range(1, n + 1):
        state = [
            x + y
            for x, y in zip([0.0] + [a * t for a in state], [a * (1 - t) for a in state] + [0.0])
        ]
        if j % 8 == 0:
            boundary = fixed_cut(j, t, per_tail)
            state = [a if 2 * i < boundary else 0.0 for i, a in enumerate(state)]
            history.append([j, 1 - sum(state)])
    return {
        "m": t,
        "single_direction_allowance": per_tail,
        "independent_pairs": n,
        "correct_one_look": ordinary,
        "biased_completion_mean": conditional,
        "naive_completion_test": biased,
        "fivefold_pseudoreplication": duplicated,
        "repeat_single_tail": history[-1][1],
        "two_independent_comparisons_upper": 1 - sum(state) ** 2,
        "look_curve": history,
    }


if __name__ == "__main__":
    res = naive_experiments()
    atomic(RESULTS / "pitfalls.json", (json.dumps(res, indent=2) + "\n").encode())
    print(res)
