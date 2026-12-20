# Which observation should I buy?

Freeze the question first. In the study, an endpoint Y is 1 for a win larger than the practical margin, 0 for a loss larger than the margin, and ½ for a tie. The target is the mean over independent paired seeds. Each call to the trainer must create both sides from the registered distribution. Reserve enough money to finish before opening a seed. Keep failures in the accounting. If a funded outcome cannot be obtained, suspend that question at its last settled prefix.

## One deadline and one direction

Testing whether the mean exceeds t is a single directional question. Direct sampling buys a fresh full pair for C = c + d units. A screen costs c and completing that same pair costs d. For this section let the environment resolve a tie with a fresh fair coin. Give the policy a hit bit J and keep the coin and raw category in the audit log. No other endpoint information is available.

If at most n endpoints fit and the allowed error η is at most t to the power n, **no amount of screening can raise the optimal decision probability**. The unrestricted null can keep each screen unchanged while independently masking positive endpoints. A simple optimal test buys up to n fresh full pairs, ends on the first miss, and declares on all hits with probability η divided by t to the power n. This is a power statement for a prespecified deadline. If you also know a relationship between screen and endpoint that holds throughout the null, use a model that reflects that knowledge.

With one spare screen, n ≥ 2, and a level in the first band above that cutoff, define

$$
r=\frac{\eta/t^n-1}{1-t},\qquad 0<r\le1.
$$

The **fast complete test** needs n−1 hits. It then declares with probability rt or requires one last hit. It spends less on average than tolerating a miss at a randomly chosen position and has exactly the same power.

The **fallback rule** starts from a separate pilot. Let q be the fitted chance of a hit and u the fitted chance given this bin. If q ≤ t, or no bins qualify, use fast completion. For maximizing rejection probability, mark the bins with u < q for replacement. A reversed screen can be useful if the mapping is learned correctly.

1. Take full pairs through position n−1. Keep the first screen. Earlier misses end the test without rejection, except for the fallback below.
2. After n−1 hits, inspect the last screen. In a replacement bin, start a fresh full pair with probability r or finish the current pair otherwise. Outside those bins, declare immediately with probability rt or finish the current pair otherwise. Any purchase must yield a hit to declare.
3. On a miss at position n−1 following n−2 hits, allow one more route. If the first hit had a replacement-bin screen, buy the final pair with probability rt and require a hit. For n = 2 the first hit would be the last pair. Flip the coin before opening it, then require both a replacement-bin screen and a hit.

The gain for a known law depends on how well the low bins separate hits from misses. In this class the gain can be strictly positive for **every informative screen**. The extra decision probability costs additional expected work. These are conditional results, separate from the claim that learning will recover the right bins.

### Price the decision

For n ≥ 3, a price κ measures the acceptable sacrifice in rejection probability for one more unit of training. Score a bin by

$$
(q-t)(1-u/q)-\kappa\left(c+dt+Ct(1-q)u/q^2\right).
$$

Use just the positive bins, and only when the mean positive part of that score exceeds κct. This maximizes the specified power-minus-cost objective among these fallback policies and fast completion. It excludes calibration and solver costs. Charge those to the deployment separately. If your budget includes a pilot, recompute n after paying for it. A change of n can move the test outside this band.

### A calculation you can run

```python
from fractions import Fraction as F
from seedstep.terminal.fallback import Fallback, complete

# Two bins, each containing loss, tie and win counts.
pilot = [[55, 0, 5], [5, 0, 35]]
t = F(7, 20)
eta = t**4 * (2-t)
rule = Fallback.fit(4, t, eta, pilot)
print(sorted(rule.replace))
print(tuple(map(float, rule.expectation(pilot))))
print(tuple(map(float, complete(F(2, 5), 4, t, rule.r))))
```

Bin 0 is marked for replacement. Under this constructed law the fallback gives probability 0.04056 for 3.28584 expected units. Fast completion gives 0.03904 for 3.2032 units. The common cap is nine. Here evaluation on the input law is an analytic example. On real questions use an independent assessment.

Call `rule.test(buy)` on fresh data. The callback accepts `screen`, `extend` or `direct` and returns only an integer bin or a binary outcome as appropriate. A new purchase discards any unpaid endpoint. The default coin source uses operating-system randomness. For an auditable run supply a separate recorded coin function as well. [The confirmation runner](../study/confirm_trials.py) demonstrates how to pair methods, charge every purchase and replay that interface. A false return means unresolved. This lower-boundary test alone cannot establish equivalence or superiority at 0.65.

## More flexible scheduling

For one small binary problem the [history solver](../seedstep/terminal/optimize.py) considers every allowed ordering of screens, extensions and discards under the serial cap. The fitted test is valid only after checking its size over the entire null. Its dual compares the value of retaining the screen alone with the sum of the values of the two purchased branches. Use the computed randomization where those values tie. The [independent verifier](../verify_power.py) checks the reported bounds. A solver's success flag is insufficient. The reference implementation uses equal unit costs. The state space grows rapidly.

For repeated declarations, multiple comparisons or a longer horizon, use the [sequential controller](../seedstep/session.py). It cycles over unresolved questions, choosing a plan before each new screen. The plan commits to all continuation probabilities and the evidence payment on either outcome. A purchase settles the current seed. After settlement the controller can stop the comparison, switch to another or spend the balance on fresh pairs. The [inference argument](theory.md) explains why this remains safe. Predicted log evidence can be useful for planning, but more of it can mean **lower** probability of timely resolution.

## An upper limit for any binary policy

The [binary envelope](../seedstep/terminal/ceiling.py) is a way to check whether further optimization is worth attempting. It takes the true alternative hit rate as an input. Use it in evaluation or as a sensitivity calculation. Feeding a test-set estimate into a deployment would change the experiment.

The idealized alternative lets the checkpoint predict the hit perfectly. A hidden tie coin at a fixed raw tie frequency can make this impossible in practice. A controller for any weaker checkpoint law can be simulated by taking a perfect checkpoint and sampling the appropriate observed bin conditionally on it. Under the null this still induces an allowed law. Thus an upper bound on the ideal problem also bounds the actual one.

For the level band above, at most n + 1 starts allow power up to A = qⁿ[1 + r(1 − q)]. Complete-only power is B = qⁿ⁻¹[q + rt(1 − q)]. Selecting the optimal fallback bins recovers exactly the fraction TV of A − B, where TV is the total variation distance between the checkpoint distributions among hits and misses. If a bin is informative only because it reverses the ranking, the formula uses that reversal.

When more starts fit, let β be the smallest ratio of endpoints given up to screens those endpoints can finance. The maximum number of endpoints eligible for this trade depends on whether one must keep a final full pair affordable. The [integer bound](../paper/ceiling.tex) and [matching conditions](../paper/attain.tex) spell this out. Some matches require discarding several high screens in succession. The construction maximizes power while protecting against every null, including laws under which early wins frequently collapse.

```python
from fractions import Fraction as F
from seedstep.terminal.ceiling import Witness, envelope

q, t, r = F(11, 20), F(7, 20), F(1)
base, one, upper = envelope(4, t, r, q)
policy = Witness.fit(4, t, r, q)
print([float(x) for x in (base, one, upper)])
print(float(policy.rejection(q, q)))
print(policy.rejection(policy.a, t))
```

For a perfect screen, the ideal law has high probability q and high-hit probability q. The last line evaluates the witness at its most difficult constructed null. It equals the level 79233/3200000. Every feasible rational policy can be run using `policy.test(buy, coin)` with binary screens and endpoints. Under a different law with high probability x and high-hit probability p, use `policy.rejection(x, p)`. If no sufficient condition is certified, `Witness.fit` returns `None`. The bound can be loose. Neither the witness nor its upper bound certifies the economics of learning the law.

One example shows why the last-screen convention matters. With n = 2, screen price two, extension price one, q = 108/125, t = 1/2 and r = 1, both budgets are eight. Requiring a reserve gives optimal power 0.848019456. Allowing an unfunded final checkpoint gives 0.87340032. The latter can use all eight units on four checkpoints. This changes the allowable experiment. [Regression test](../tests/test_witness.py)
