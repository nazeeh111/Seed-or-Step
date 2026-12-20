# What is worth buying?

**The general speedup failed its registered test.** An extra checkpoint can buy decision power under a hard cap. In the most informative live comparison, keeping the original tie outcomes was worth more than optimizing which runs to continue. The distinction survives giving the binary controller a perfect checkpoint under the alternative.

[Paper](../paper/main.pdf) · [Rules and prices](../docs/deciding.md) · [Audit a stop](../docs/audit.md) · [Reproduction](../docs/reproduce.md) · [Adversarial review](../docs/adversarial.md)

## The result in one experiment

At a one-sided boundary t = 0.35, hold the allowed false rejection probability at 0.0247603125. A fresh pair costs two units. Its halfway checkpoint costs one, and continuing the same pair costs one more. With probability 0.55 the terminal label is a hit. In this constructed case the checkpoint is perfectly predictive under the alternative. A valid test must work even when the checkpoint is misleading under the null.

| Policy class | Best power |
|---|---:|
| Complete pairs alone, four pairs | 11.7710% |
| All policies, eight units | 12.8978% |
| All policies, nine units | 13.9195% |

The extra unit never buys a fifth endpoint. Both optima allow sacrificing endpoints to inspect more starts. The [full-history calculation](history.json) bounds the optimum from both sides, and the [paper](../paper/perfect.tex) gives closed forms for these values. A frozen numerical policy trained for the perfect signal loses its advantage over complete sampling after a 5% chance of reversing each screen. This is a distribution shift at fixed endpoint quality.

The answer changes with the level. With at most n endpoints and allowance η ≤ tⁿ, independent full draws attain the best possible power even with unlimited extra screens. A null can hold every early trajectory fixed and independently erase positive endpoints. With just one additional start, the binomial tail levels are also points of no gain. Between adjacent positive tails any informative checkpoint can improve a binary test. Above the one-hit tail the screen must be strong enough to single out sufficiently unlikely hits. [Characterization and proof](../paper/frontier.tex) · [Rational checks](frontier.json)

### How much of the available gain can we capture?

For η = tⁿ[1 + r(1 − t)], 0 < r ≤ 1 and n ≥ 2, let q > t be the alternative hit rate. Let B be the best power with n complete binary observations. With at most n + 1 starts, even observing all n + 1 labels would yield only A = qⁿ[1 + r(1 − q)]. The fallback realizes exactly

$$
B + (A-B)\operatorname{TV}(P(X\mid J=1),P(X\mid J=0)).
$$

Here X is the screen and J is the terminal hit. Selecting the rule on a separate pilot keeps size valid but can lose this gain. [Try the worked example](../docs/deciding.md). The price of more power includes extra operating work, screening, fitting and the pilot.

For screen price c, completion price d and cap n(c + d) + c, the paper gives a ceiling U for **all** binary policies, even when many starts fit. The ideal screen first discloses the hit under the alternative. This relaxation preserves q and can change the raw tie frequency. An actual hidden coin on ties cannot be predicted by a checkpoint. Any less informative checkpoint can be simulated from it. The worst-case null need not preserve perfect prediction. This makes it possible to ask whether *any choice of which pair to finish* could make up for discarding the tie category.

## A stronger opponent

We tested one-sided rejection probability at each boundary separately. A binary policy observes only a fair coin outcome on a practical tie. Keeping the tie category gives a stronger observation channel at the same training charge. The table compares power on the empirical alternatives with equal within-test error allowances. The fitted full test uses the registered ternary policy minus its unconditional rejection probability. The pilot-free test allows no losses and a randomly chosen number of ties. This comparison against the ceiling is post hoc.

| Cohort | t | Fast binary | One extra start, best screen | Any starts, binary upper bound | Full with ties, fitted | Full with ties, pilot-free |
|---|---:|---:|---:|---:|---:|---:|
| Additional 16 live | .65 | 64.94% | 65.24% | 65.81% | 67.62% | 66.93% |
| | .35 | 39.57% | 41.04% | 41.95% | 43.13% | 42.61% |
| Additional Atari algorithms | .65 | 58.05% | 58.18% | 58.40% | 42.15% | 57.55% |
| | .35 | 53.03% | 54.63% | 55.61% | 53.41% | 53.77% |
| Final 12 live | .65 | 52.24% | 52.71% | 53.55% | 56.75% | 53.93% |
| | .35 | 37.58% | 39.74% | 41.14% | 43.65% | 42.49% |
| Same 12, disjoint seeds | .65 | 59.41% | 59.85% | 60.65% | 64.48% | 61.78% |
| | .35 | 38.60% | 40.45% | 41.64% | 43.79% | 42.69% |

On the final empirical alternatives the fitted complete test beat the ceiling by **3.20** and **2.51** percentage points. Paired pointwise 95% intervals were [1.33, 5.41] and [0.01, 5.90] points. The upper panel has only five eligible tasks, the lower twelve. An average above the ceiling proves a separation on these particular laws. A [small-panel sensitivity check](exact-tail.json) removes the two largest contributions and reduces the lower-threshold mean gap to 0.216 points. Exactly 2.232% of the ordered dataset bootstrap samples at that threshold have nonpositive mean. This is a resampling probability, separate from the within-test false rejection rate. An average below it, as on Atari, does not prove a feasible binary policy would be better. Fitting a full test from a small pilot can be costly and unreliable too.

[Proof](../paper/ceiling.tex) · [Matching construction](../paper/attain.tex) · [Paired summaries](channel.json) · [Per-comparison limits and exact upper fractions](channel.csv) · [Code](../study/channel.py)

### How the evidence developed

1. The [initial additional tests](spare.json) and [last-screen addendum](terminal.json) used 16 new live tasks and four held-out algorithms on 57 known games. Choosing whether to replace using just the last screen showed little benefit. In live training at the lower threshold, eight predicted gains split four to four between gains and losses. One of ten predicted gains was positive on the archive.
2. The [history analysis](history.json) reused these tasks after an earlier-screen counterexample. At nine units it gained 0.457 points over fast binary completion on live alternatives and lost 0.394 points on Atari. Even after pruning unnecessary observations, the live policy averaged 6.72 units versus 4.97 for fast completion. The fitting time makes the method mainly useful as a benchmark.
3. The [registered final transfer check](../docs/confirmation.md) used six new tables and six new time-series workloads. Conditional on its frozen pilots, the learned fallback beat fast completion by 0.114 and 0.592 points. Both adjusted intervals were positive. Just four nonzero upper differences gave a one-sided sign probability of 0.0625. The [pilot perturbations](sensitivity.json) include negative upper effects. The actual live rejection counts were 24 versus 25 and 35 versus 33. Integrated probabilities over finite test rosters remove stream noise from the power comparison. They do not remove pilot or task uncertainty.
4. In the [original final trials](confirmation.json) the ternary opponent made five errors in 56 upper null streams. Four came from randomized rejections before an observation. For each fixed test the exact null probability was at most 0.025. The probability of at least five was about 0.013 under independent tickets. The diagnostic was chosen after seeing the count. Suppressing unconditional rejection leaves the reported alternative powers on the final cohort unchanged. No lower-boundary nulls were available there.
5. A reviewer proposed replacing both early losses and ties and a mixture using a raw complete-only test. We [locked a repeat](../docs/replication.md) with new seeds on these same tasks. The [192 independent pilots and 1,920 new live decisions](replication.json) favor the fixed replacement rule over the learned rule by 0.105 and 0.225 points. Fresh decisions reused no original pilot or assessment seed. The final two rows above separately transport the original frozen ternary comparator to the new roster and isolate the raw branch of the mixture. Those two calculations are integrations without new timing observations.

The pilot is 32 complete pairs, or 64 units, against single decision caps of 19 and nine. On the repeat the learned rule cost 124.82 and 120.46 ms of CPU for one use including its pilot and joint fit. Fixed replacement needed 13.55 and 9.03 ms. Even with calibration supplied, no single rule dominated on operating work and power across panels.

## Primary joint decisions

The original controller optimizes expected log evidence under its forecast. This is a different objective from crossing by a deadline. One constructed example reduces the crossing probability from 51.6% to 34.6% while increasing the expected log wealth. [Log wealth versus crossing](theory.json) · [Counterexamples](counterexamples.json) · [Ignored selection, pseudoreplication and repeated looks](pitfalls.json)

The primary cap is 64 complete pairs per comparison. Each start costs one and a continuation costs seven. Each study question must resolve every comparison. The family error target is 5%, with 95% simultaneous coverage under the stated sampling model. The table shows **correct answers / attempts**, then questions with **any false claim**, then **joint coverage** across the looks and comparisons.

| Policy | Simulation | 57 Atari games, 12 streams each | Live datasets |
|---|---|---|---|
| Tuned fixed | 288/960 · 1 · 99.7% | 433/684 · 1 · 99.0% | 11/24 · 0 · 100% |
| Full sequential | 396/960 · 2 · 99.3% | 510/684 · 0 · 99.6% | 8/24 · 0 · 100% |
| Variance allocation | 471/960 · 1 · 99.5% | 511/684 · 0 · 99.6% | 9/24 · 0 · 100% |
| Stationary | 475/960 · 1 · 99.3% | 509/684 · 0 · 99.3% | 9/24 · 0 · 100% |
| Lookahead | 478/960 · 3 · 99.2% | 521/684 · 1 · 99.6% | 11/24 · 0 · 100% |
| Challenger | 511/960 · 7 · 98.0% | 539/684 · 0 · 98.5% | 11/24 · 0 · 100% |
| Finite log planner | 472/960 · 1 · 99.3% | 502/684 · 0 · 99.6% | 10/24 · 0 · 100% |

[All 18 designs](summary.csv) · [Paired intervals](paired.csv) · [Predeclared decision](verdict.json) · [Stress cases](stress.csv) · [Targets](targets.csv)

![Correct joint resolution as the original budget is spent on simulation, Atari and live questions.](../docs/deadlines.png)

The curves read prefixes of the original deployments at 64 equal budget increments. No counterfactual retuning at a shorter horizon is assumed. Each unsuccessful question stays in the denominator. [All curves](deadlines.csv)

Of eight conditions for a positive headline only the contrast with fixed sampling on Atari passed. Against full sequential sampling the planner gained 7.92 points [6.04, 9.90] on simulation, lost 1.17 points [−2.92, 0.58] on Atari and gained 8.33 points [0, 20.83] on live studies. These are paired pointwise intervals. The decision uses simultaneous intervals across four primary controls and both held-out panels. The game, dataset or independent simulated question is the unit. Bootstrap resampling is descriptive of task variability. It does not establish generalization from the measured seeds.

### Where savings disappear

* **Stopping and scheduling.** On Atari, changing the purchase rule with declarations deferred saved 3.40 actual work units on average. Holding selective purchasing fixed and permitting early declaration with reallocation saved 484.29. Separate caps used 87.89 fewer actual units than pooling, but resolved 5.70 percentage points fewer questions. They cost 9.77 more units once failures pay full price. In a single-comparison live task early stopping saved 100.21 units at unchanged resolution.
* **Global and local exhaustion.** The original receipt field `exhausted` means fewer than eight units left globally. With separate caps it misses 337 blocked simulation questions and 189 blocked Atari streams that cannot fund the pending arm. Including those cases yields 594 and 221 failed attempts under separate caps versus 488 and 182 with pooling. Using only the global remainder reverses this comparison. [All counts](caps.csv) · [Paired contrasts](cap-contrasts.csv)
* **Deadline convention.** The registration counts exhaustion as failure and also requires resolution by the deadline. Its wording is ambiguous about success on the last affordable pair. The locked scoring code credits correct answers by the inclusive cap. Also requiring the cost of a spare pair removes all fixed successes and one synthetic success from finite. It leaves the negative verdict unchanged.
* **Screen cost.** Live mean training and controller CPU was 142.36 ms for finite versus 121.94 for full, a paired difference of 20.4 ms [13.2, 29.3]. The checkpointed fixed baseline originally measured 153.71 ms. Applying direct timings from a separate pass brings the estimate to 126.43 ms. In the [randomized timing comparison](timing.csv) itself, training through a checkpoint took 12.33 ms [9.44, 15.98] more CPU per task. Its elapsed difference was 0.027 s [−0.258, 0.311]. Mean live elapsed time was 3.69, 2.98 and 4.16 seconds for finite, full and the checkpointed fixed rule. Host contention makes elapsed times noisy.
* **Prediction.** Every first-spare forecast was positive. Of 114 Atari pilots, 93 had a constant early bin and 109 had empirically independent early and terminal bins. Separate half-count smoothing can create dependence through unobserved bins. The 94 positive test differences therefore give no evidence of an ability to flag unprofitable cases. Only four of 13 positive long-horizon predictions transferred on the primary live panel. [Pilot composition](pilot-diagnostics.csv) · [Prediction intervals](prediction.csv)
* **Pilot accounting.** The log-evidence exercise charges four Atari Cartesian pairs. Counting the four unique training runs as two complete pairs changes mean matched gain from 0.166 to 0.171 nats. Charging that bill only to the selective rule changes −0.491 to −0.157. The direct power study uses distinct runs for calibration. [Alternate prices](pilot-prices.csv)
* **Hardware.** The [resource ledger](resources.csv) includes tuning, pilots, fitting, training, calibration controls and census work. Replay occupancy is the sum of recorded serial frame-rate charges, including repeat draws. It is a model of the work the algorithms requested. No new Atari device runs, hosted language models or GPU savings are claimed.

The release includes 49,832 logged decisions, with 17,280 simulated, 26,904 replayed and 5,648 live. These are repeated decisions on shared workloads. The [strict replay](verification.json) reconstituted 520,690 planning blocks for all 30,024 primary decisions. The [comparison register](../docs/locked-design.md) explains what each policy could see. The [inputs and receipts](../data/README.md) distinguish future-blind policy calls from the post-decision evaluation. Ledger integrity is checkable. It cannot, on its own, prove the physical provenance of an experiment.
