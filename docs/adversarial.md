# Attempts to disprove the advantage

This is an internal adversarial evaluation. Reviewers used separate contexts from the authoring session and the same model family. The reviewer who designed the primary challenger received an interface and a development objective before the held-out results. Review is distinct from replication by an external research group. The [paper](../paper/main.pdf) describes the technical contributions made during review.

The important unit here is an independent scientific question. A sequence of nearby checkpoints on the same training trajectory can be useful for deciding whether to continue. It does not supply the independent replications a test needs.

## What changed

| Challenge | Test and evidence | Consequence |
|---|---|---|
| The decision rule could be familiar active inference in different notation. | Compare the augmented inverse-propensity identity with [prediction-powered e-values](https://proceedings.mlr.press/v267/csillag25a.html), the [joint acquisition problem](https://arxiv.org/abs/2406.10490) and the [cost-optimal variance allocation](https://arxiv.org/abs/2506.07949). | No novelty claim for randomized acquisition, safe correction, variance allocation or confidence sequences. The specific contribution concerns finite-budget decision power and the continuation calculation. |
| Growth might proxy for decision power. | [Exact path calculation](../study/theory.py) at threshold 40 under a correctly specified two-bin law. Expected log evidence improves by 0.00234 nats. Power falls from 51.61% to 34.59%. | Separate the objectives. Report the original controller even though it loses. |
| The stationary rule might be enough. | Optimize growth per cost, finish the last full pair when necessary, and check the one-pair price ceiling. [Numerical checks](../results/theory.json) and [paired comparisons](../results/paired.csv). | Do not infer a persistent advantage of exact finite planning from a local price effect. |
| An agent can target declarations directly. | A separate implementation tilts toward detectable alternatives and enumerates crossings in the final block. The other agent samples 48 possible future paths from the fitted model. [Challenger](../study/challenger.py), [lookahead](../study/agents.py), [grid](../data/selection.json). | The challenger resolves more held-out replay streams under the same 5% family target (539 versus 502). No hosted agent was evaluated. |
| Floating point can change validity. | Tiny propensities made a subtraction round a loss factor to zero. Near equality could leave no strict survivor even though a rounded interval looked nonempty. [Regression tests](../tests/test_adversarial.py), [pinned repairs](../data/reviewed-replay.json). | Preserve positive support, require a surviving point, and verify both branches in all saved plans. The new history solver also canonicalizes fixed-width integers before rational arithmetic. |
| One more start may add no power. | Keep all screens intact and independently erase endpoints to construct a null. Compare with the attainable full-only test. At a binomial tail probability, give the challenger an entire extra *label*. [Rational witnesses](../results/frontier.json). | No gain below the masking threshold or at a tail knot with only one extra start. A fourth start can break the latter conclusion at the same serial cost. |
| The complete baseline might waste work. | Concentrate all tolerance for a miss on the final pair and end early when possible. [Last-slot experiment](../docs/last-slot-addendum.md). | Same rejection probability, lower expected cost. Use the faster comparator for the direct power results. |
| A last-screen rule could leave information unused. | Earlier screens and even the screen of a replacement can change the optimum. One written counterexample omitted an early declaration on a high screen. Its power would have been 0.039367 instead of 0.040419. [Both calculations](../results/counterexamples.json). | Correct the witness. Use the fallback after a specific miss. Qualify the sharpness theorem by the allowed memory. Bound the larger class separately. |
| Numerical optimization can overstate power. | Reconstruct latent outcomes in a separate Python program, certify the entire null by subdivision, and recompute the dual bound while allowing immediate rejection at every state. [Verifier](../verify_power.py), [92 policies](../results/raw/history/policies.json.gz). | Report feasible power and an upper bound, separately. A finite grid on its own is insufficient for validity. |
| A good pilot may be a lucky pilot. | The upper-boundary claim uses only four nonzero task differences. Perturbing two ArrowHead pilot outcomes reverses the aggregate gain. Score alternate pilot draws without changing the original result. [Sensitivity](../results/sensitivity.csv), [replication plan](replication.md). | Distinguish the conditional empirical win from repeatability of learning. |
| A stronger test can use all the raw information. | Retain ties, challenge with a monotone full-data optimizer and audit every false call, including four on empty observation lists. Suppress its unconditional randomization and recalculate. [Original ledger](../results/raw/confirmation/decisions.json.gz), [assessment](../study/sensitivity.py). | The learned binary effect disappears against the stronger information channel. The randomized comparator is a benchmark, never a recommendation to publish without evidence. |
| The apparent advantage may depend on a weak default. | A second reviewer proposed replacing all early nonwins and a pilot-free mixture of two complete-only tests. Both were suggested after inspection. [Precommitted additional seeds](replication.md), [executable rules](../study/replicate.py). | Keep the post hoc comparison separate. Reuse the workloads with disjoint seeds, and do not treat additional pilots as new tasks. |
| Time savings could be accounting artifacts. | Restore the same weights, optimizer and batches. Re-run each fixed live draw both directly and through a checkpoint. Charge failed questions and include the planning time. Price earlier stopping without changing final rejection probabilities. [Paired timings](../results/raw/bypass.json.gz), [pruning](../study/pruning.py). | Serial replay occupancy is a model. The primary cap is in training allocations. Calibration and controller bills eliminate several apparent savings. |

## Findings from the full ledger review

A fresh computational review reconstructed the 30,024 primary decisions with the recorded plans and all 19,808 additional decisions through the analysis paths. It checked the two-sided error accounting, the revealed observations and the independent per-task grouping. It also refitted all 24 finite live decisions separately. The main study replay went further by recomputing every primary plan. Both are checks of the saved measurements. The review did not retrain every classifier or independently establish the acquisition history.

The draft failed a numerical-match check. Two lower limits had been rounded twice. Fixed nonwin minus learned now starts at +0.028 percentage points in the upper test and learned minus mixture at −0.947 points. The [typesetting script](../study/tables.py) now generates these limits directly from [the stored contrasts](../results/replication.json). Neither change affects a comparison’s direction. The reviewer checked the revised numbers, accounting and interpretation and passed all six categories on the second review.

* **Nontransferable budgets.** On Atari game alien, repetition 3, one arm stopped after 136 units and the other ran out at 512. A balance of 376 remained globally. Counting only global exhaustion misses blocked questions and reverses a descriptive contrast. The [cap check](../study/accounting.py) reconstructs spending by arm from raw events. [Counts](../results/caps.csv) and [contrasts](../results/cap-contrasts.csv) preserve both interpretations.
* **Predicting every gain.** On 93 of 114 archival pilots the checkpoint had just one observed bin. Separate smoothing of screen frequencies and outcome rows can introduce dependence. The forecast was positive in every case, including every loss. [Support before smoothing](../results/pilot-diagnostics.csv)
* **What one pilot costs.** Counting unique recorded trajectories changes a four-pair Cartesian bill to two pair equivalents. The sign of the mean gain survives under each charging convention. [Estimates](../results/pilot-prices.csv)
* **Common guarantees.** The finite planner caps target times stake at 0.995 and the challenger allows 0.999999. Both meet the same validity condition. The audit now uses the fixed-look interval routine directly and intersects the sets over group looks. The statistical gate and the measured outcomes are unchanged.
* **Integer caps and exact roots.** Another reviewer found a matching construction for both equal-price study bands and challenged the price bound when costs differ. The revised result handles arbitrary positive integer prices and distinguishes a required reserve from permission to buy a last screen alone. A further attack found an exact tangent at 3/5 where rounding upward could violate a coin limit and return no witness. The [policy](../seedstep/terminal/ceiling.py) now detects rational roots, checks feasible neighboring points and reports achieved power separately. [The regression](../tests/test_witness.py) checks the binding coin and a case where reservation changes optimal power. No benchmark estimate changed.
* **A stronger full-only benchmark.** The [channel check](../scripts/verify_channel.py) reconstructs the empirical laws and certifies the raw test without using the policy optimizer. The [small-panel calculation](../scripts/exact_tail.py) counts the paired resamples in which the apparent average advantage over the binary ceiling disappears. The estimates are conditional on the measured rosters. These inequalities compare observation channels. Wall-clock performance remains a separate empirical question.

## Reproduce the attacks

Run the [offline analysis](reproduce.md) first if regenerating tables. The following checks target the largest changes to the conclusion.

```sh
python3 -B verify_power.py --case earlier
python3 -B verify_power.py --case independent
python -B -m study.check_limits
python -B -m study.frontier_checks
python -B -m study.critical_values
python -B -m study.sensitivity
python -B -m study.replication_results
python -B -m study.accounting
python -B -m study.channel
python3 -B scripts/verify_channel.py
python3 -B scripts/exact_tail.py
```

The independent-screen control has an exact full-only solution. The numerical method can undershoot that solution when the size certificate is conservative. This is a measured approximation gap. A reversal after freezing a plan is a different problem. The nominal error contract survives a wrong forecast as long as the fresh draws follow the applicable sampling model. Power can fall to zero.
