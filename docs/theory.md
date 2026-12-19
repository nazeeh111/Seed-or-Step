# A finite budget for observing outcomes

Register a comparison group of size $K$, paired seed law, checkpoint cost $c$, remaining cost $d$, horizon, validation metric and practical margin. A seed pays $Y\in\{0,1/2,1\}$ for a loss, tie or win. Write $m=E Y$. A claim requires the entire confidence set above 0.65, below 0.35 or strictly inside these cutoffs. Equality at a cutoff is unresolved. This defines practical balance in frequency. It does not establish equality of mean accuracy or of tail risks.

## Selection and repeated looks

Before starting a seed, fix a target $t$, stake $0\le\lambda<1/t$ and $L(y)=1+\lambda(y-t)$. The checkpoint $X=x$ selects the extension probability $p_x$ and reserve $0\le z_x\le L(0)$. With an independent coin, report factor $(L(Y)-z_x)/p_x$ on extension and $z_x/(1-p_x)$ otherwise. Require $z_x=0$ at $p_x=1$. A cash round carries no evidence. The implementation requires positivity on all possible branches.

Conditional on the entire potential pair $(X,Y)$ the mean over the coin is $L(Y)$. For candidate $u$ divide this factor by $1+\lambda(u-t)$. The conditional expectation given the settled past is at most one when $E[Y\mid\mathrm{past}]\le u$. Thus the product is a nonnegative supermartingale under this null, even with predictable targets, learned propensities, comparison switching, or arbitrary dependence within a trace. Use $1-Y$ for the other side. This is an augmented inverse-probability bet, closely related to [prediction-powered e-values](https://proceedings.mlr.press/v267/csillag25a.html). No predictive calibration assumption enters the error argument.

Test only at settled pairs. Ville's inequality at $2K/\alpha$ and a union bound cover both directions of all comparisons, at all looks. Inverting the monotone products gives the running intersection interval. The decision rule abstains on a contradictory certificate. Drawing seeds without replacement, choosing after seeing terminal metrics, dropping slow outcomes and adapting the endpoint definition can invalidate this argument.

## Price of an extension

For a specified full-support forecast, consider **one direction of one comparison**, maximizing expected terminal log wealth. No crossing threshold is imposed in this objective. Under the null $m\le t$, a safe one-seed factor with arbitrary screen dependence has conditional coin averages dominated by some affine $L(y)$ as above, allowing the closed stake interval. This follows from finite linear-program duality applied to maximizing the average over all joint distributions with one mean constraint. A slack factor can be raised to the affine envelope when extension has positive probability. A deterministic skip in any bin is dominated by the closure of positive-probability rules.

Let $V(b)=0$ for $b<c+d$. With budget $b$ define $h=V(b-c)-V(b-c-d)$. For a fixed stake and bin, optimizing conditional log growth less $h p$ gives

$$
\max_{0\le z\le L(0)}\log\left[z+e^{-h}\operatorname{GM}_x(L(Y)-z)\right].
$$

Here GM and HM use the conditional probabilities of $Y$ given $X=x$. The maximizing $p$ is the second summand inside the logarithm divided by their sum. Concavity gives full continuation precisely when

$$
h\le\log\left(\operatorname{GM}_x(L)/\operatorname{HM}_x(L)\right)
$$

for a positive stake and full support. Otherwise reduce $L$ by a common reserve $z$ until equality. Average the optimized log expression over bins, optimize the common stake, take the positive part and add $V(b-c)$. The scalar search uses $u=(L(0)-z)/\lambda$ to solve the reserve condition once per bin and price. See [solver.py](../seedstep/solver.py).

The code uses the forecast fitted to settled observations as a working law. It funds one side at a time and fits a safe bet on the other side under the same propensities. If evidence stalls it can purchase full pairs. These operational choices have no joint optimality guarantee. Spending a finite budget to maximize expected log growth can lower the probability of crossing a decision threshold in time.
