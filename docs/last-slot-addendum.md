# A stronger terminal decision

This is an addendum to the [one-screen protocol](spare-protocol.md). It was written after the pilot commitment f3acce3879ef4124eddb47e57cfc5dbf5d8f18ff and while follow-up runs were in progress. Only progress, schema and pilot integrity have been inspected for this panel. No follow-up evaluation outcome, task-level effect or decision was inspected to derive this addendum. The original four policies and all primary comparisons stay fixed. Treat this as an additional test on the follow-up panel. Keep its timing measurements separate.

## A cheaper complete rule

In the registered one-sided problem let t be the null boundary, q the true mean, n the number of affordable endpoints, C = c + d and eta = t^n [1 + r (1 − t)]. After n − 1 successes, declare with probability rt without buying the last pair. Otherwise require one more success. Any earlier miss is final. This has exactly the power of the registered complete-only test and is cheaper than randomly tolerating a miss at any location. Compare every apparent scheduling gain against this version too.

## A better use of the same allowance

After n − 1 hits, consider a final screen. In bin x, the rule can declare immediately with probability l_x, buy a fresh pair with probability s_x, or complete this pair otherwise. After either purchase require a hit. Moving a constant part of s to completion leaves the rejection probability unchanged, so take min s = 0. The exact level constraint in each bin is l_x + t s_x ≤ rt. With conditional mean u_x, the full allowance spent on replacing a run buys r(q − u_x) and spending it on an immediate declaration buys rt(1 − u_x). Replace with probability r precisely in bins where q − t > (1 − t)u_x. Else declare with probability rt and complete otherwise. If no bins warrant replacement, use the cheaper complete rule without evaluating a screen.

A known-law positive power gain over the best complete binary test is possible in this family exactly when some positive-probability bin lies strictly below (q − t)/(1 − t). At the known law, the gain is r q^(n − 1) E[(q − t − (1 − t) u_X)_+]. This can never exceed r q^(n − 1) (q − t) (1 − q) when q > t by convexity in the conditional mean. Check the sharpness of this ceiling.

## Test without hindsight

Use the same two boundaries and all additional workloads, costs, pilots, test splits, paired streams and bootstrap clusters specified in the follow-up. Learn q and u_x by unsmoothed pilot frequencies alone. A missing bin never triggers replacement. Use strict inequality, which automatically prevents replacement if the pilot mean is at or below t. No tuning or dropped games. Test the forecast's sign by exact power on the held-out empirical law. Compare with the cheap complete rule, the registered calibrated and raw ternary opponents. Report all questions, the conditional effect on alternatives, a paired 95% interval, exact training work and pilot cost, and the gap to the known-law upper envelope. Treat the oracle only as a bound. A study of this family does not establish global optimality.

The fast complete and new conditional decisions can be run from the committed plans and pilots and the same sequence of potential pairs. Train each requested pair anew on the live datasets, interleaving these two policies. Preserve logs of decisions and compare every requested observation to the independent census. Do not pass a census, a replay trace or an unpaid score to either controller. Use the existing held-out Atari algorithms for matched replay. Report clock differences for the two contemporaneous methods only. Existing timing comparisons remain separate.
