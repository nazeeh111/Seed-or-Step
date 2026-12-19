"""Post-study stopping ablation for history tests, keeping rejection probabilities fixed."""

from fractions import Fraction as F

from seedstep.terminal.history import DEN, evaluated, law, space


def expected(policy, distribution):
    """Buy only if one shared uniform draw still leaves both verdicts possible.

    Min/max include all lawful unseen outcomes, even absent cells in the
    forecast. The distribution argument enters integration, never the rule.
    """
    g = space(policy["budget"], policy["reserve"])
    coins = policy["coins"]
    factor = F(policy["factor"])
    p, work, *_ = evaluated(g, coins, factor, distribution)
    xs = [(F(0), F(0))] * len(g.states)
    for i in g.leaves:
        a = F(coins[i][0], DEN) * factor
        xs[i] = (a, a)

    def limits(states):
        return min(xs[k][0] for k in states), max(xs[k][1] for k in states)

    for i in reversed(g.transient):
        child = []
        for x, arcs in enumerate(g.branches[i]):
            if coins[i][x] < DEN:
                child.append(arcs[0])
            if coins[i][x]:
                child.extend(arcs[1:])
        xs[i] = limits(child)
    prob = law(distribution)
    reach = [F(0)] * len(g.states)
    reach[0] = F(1)
    cost = F(0)
    for i in g.transient:
        if not reach[i]:
            continue
        lo, hi = xs[i]
        cost += reach[i] * (hi - lo)
        for x, arcs in enumerate(g.branches[i]):
            a = F(coins[i][x], DEN)
            marginal = prob[2 * x] + prob[2 * x + 1]
            reach[arcs[0]] += reach[i] * marginal * (1 - a)
            if a:
                left, right = limits(arcs[1:])
                cost += reach[i] * marginal * a * (right - left)
                for y, nxt in enumerate(arcs[1:]):
                    reach[nxt] += reach[i] * prob[2 * x + y] * a
    if not 0 <= cost <= work:
        raise ArithmeticError("early-stop bill")
    return p, cost
