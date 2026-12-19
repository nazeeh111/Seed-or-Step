# Independent transfer check after the counterexamples

This is the last new cohort. It tests the revised result developed after observing the one-screen and last-slot results. It does not amend the initial evaluation. All inputs are named in [confirmation.json](../study/confirmation.json). Source checks so far covered file format, size, labels, missingness and split availability. No model has been trained on these tasks here. Freeze all plans before the new evaluation streams. Report every designated workload, all nulls and failures. No redesign based on these results.

## Workloads

Six new LIAC tables and six classification problems from aeon are disjoint by name and problem from the tuning, primary and follow-up rosters. Treat one dataset as one question. In each collection use the three primary live recipe pairs twice in the listed order. Keep the same paired SGD, hidden-unit count, batch size, split seed for unsplit tables, training-only centering and scaling, 2 percentage point score tolerance and two boundaries, levels and endpoint counts from the [one-screen register](../study/spare.json).

* Use the declared class of the LIAC tables. For wine and spect this is the first column. Else use the last. For spect use the supplied train/test split. For bridges drop the identifier and the two unlabeled rows. Trim ARFF whitespace, read observed nominal levels without relying on the header spelling, and use sorted ordinal codes. Keep all other records.
* Use the original train/test folds in the aeon package. Linearly interpolate each channel at 16 equally spaced locations from start to end, concatenate the channels and fit scaling on training examples. This tests a change of workload and domain. No claim concerns classifier quality. Validation records never train a classifier.

Use 32 full pilot pairs and a separate 160-pair evaluation roster per task. Charge after 32 of 64 updates for a screen and a second unit for completion. A direct pair costs two. Measure elapsed and thread CPU time, including the controller. Run eight interleaved streams per task, threshold and method, drawing with replacement using common potential pairs. Train every requested pair anew, preserve checkpoints, and compare visible scores with a separately executed census after live decisions. Prior synthetic or Atari results cannot enter a fitted probability.

## Claim and falsifiers

At an upward boundary t, cap n complete pairs plus one optional screen and level t^n[1+r(1−t)], let J be the hidden-coin conversion of Y to a binary success. The fast complete rule requires n−1 successes, then declares with probability rt or requires one more success. A last-screen rule can replace in a set L with probability r, or declare with probability rt outside L, otherwise requiring a hit on the current run. A new fallback changes its power. After n−2 hits and a miss at position n−1, if the first hit's screen was in L, buy the last pair with probability rt and declare only on a hit. Other early misses end without rejection.

For an alternative mean q between t and 1, this rule gains r q^(n−1)(1−q)(q−t) times the difference between the probability of L on misses and on hits. The optimal L in this family contains bins whose success probability is strictly below q. Its gain uses the total variation between the two conditional screen distributions. This prediction assumes a known law. A fitted policy can lose power. A faster or cheaper answer is not a consequence of the theorem.

Compare fast completion, the original last-screen prescription, the new fallback rule with fixed L equal to an early loss, a pilot-learned L, a cost-sensitive L, and the certified full ternary optimizer. At the lower boundary also compare the full-history solver, with the same smoothing and binary channel as the [history check](history-check.md) and budget nine. Charge all fitting and pilots to methods using them. Do not charge the pilot to fixed low or fast completion.

Estimate the new L from unsmoothed pilot frequencies, excluding unobserved bins. If the pilot mean is at or below t, take the fast option. For cost sensitivity charge κ = .005 units of rejection probability per step. For each observed bin with estimated mean u use the score

    (q−t)(1−u/q) − κ [1+t+2t(1−q)u/q²].

Select positive-score bins only. Use fast completion unless the probability-weighted sum of positive scores exceeds κt. At zero price this is the learned rule. This price calculation targets operating cost after calibration. Include the calibration bill separately.

## Analysis

Integrate each frozen decision over the held-out finite law. At each boundary the designated comparison is the learned fallback against fast completion in mean rejection probability among alternatives, paired by dataset. Report both signs of predicted gains, missed and false opportunities and paired 95% intervals from 10,000 resamples. Require positive lower limits at 97.5% for both boundaries to claim transfer. This is separate from within-question testing. Report rejection on nulls, expected work, cost-adjusted utility after the pilot and including it, and performance relative to the stronger designs. Retain zero gains when a rule falls back to fast completion. A threshold exclusion by itself is not a new joint equivalence claim. The six and six split is exploratory.
