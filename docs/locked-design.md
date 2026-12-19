# Acquisition lock

This second lock records choices made using development only. The [evaluation contract](protocol.md) is unchanged. The benchmark may be rerun by following [the reproduction instructions](../README.md). The two files in `data/` at this lock provide a machine-readable selection and all configurations' development question results. These are development results only.

## Shared constraints

All policies receive the same independent, with-replacement draws within each comparison. Use a different random stream for the controller's uniform coin. The observation at the checkpoint is one ternary practical-loss, tie or win bin with the same threshold as at the endpoint. A discarded run cannot be reopened. A paid seed is settled once. The controller sees no trace identities, score magnitudes beyond the registered bin, wall times, optimizer states, unpurchased endpoints, future draws or scoring data. Identifiers are resolved for audit only.

Each study run has 64 complete-pair equivalents per comparison. Each screen costs one unit. Extending its pair to the endpoint costs seven more. In the two-comparison panels the default cycle moves to the next unresolved comparison with pooled remaining budget. If a full pair would exceed the budget, no new pair may start. The controller can change a design after four fully measured seeds and every eight starts thereafter unless specified by the method. A local finite forecast uses remaining budget divided equally among eligible comparisons, with at least one pair. Replan a previously selective block if only a single full pair fits locally. Full support is preserved by a 1/64 floor and 16-bit coins. Stakes stay below the ruin boundary. These deployment choices make the finite planner a heuristic in the learned, two-sided setting.

## Selection

We scored 28 settings of seven design families on the 144 development questions. Optimize correct complete resolution, then fewer false claims, lower failure-charged units, lower actual units, then grid order. The exact grid and scores are in [selection.json](../data/selection.json). Each entry in [the compressed development record](../data/development.json.gz) contains question rows in the order returned by `synthetic_keys(True)`. Columns give success, any false claim, actual units and failure-charged units. The selected full-only sequential comparator is `full`. The same settings appear in `matched` by design. The duplicate measures timing variability and is never treated as an independent replicate.

| ID | Method |
|---|---|
| fixed | Single fixed look. The grid permits unequal allocations. The winner uses 64 observations per comparison. |
| group | Prespecified looks at 32, 64, 96, 128 complete pairs per comparison if affordable. Spend equally across eligible looks. |
| full | Tuned full-observation betting with cycling and repeated looks. |
| mixture | Equal mixture of seven full-data constant-fraction bets. |
| constant | Tuned screen-independent completion probability with optimized safe splits. |
| challenge | Independently designed deadline agent. Tilt forecasts toward a detectable effect, price both directions and enumerate first-passage probabilities over a stake grid in the final block. |
| agent | Posterior predictive controller. At every replanning step use the fitted Dirichlet model to generate 48 imaginary paths. Choose among full, stationary, variance and half-purchase plans with different risk levels. Optimize correct hitting plus a speed reward and replan after 16 starts. |
| matched | Same split and stake fitting code as the proposed design, always continue. |
| race | Sample the unresolved arm with the largest confidence-radius-minus-distance score after warmup. Use the mixture gate. This is a threshold race, with no claim of implementing Track-and-Stop. |
| variance | Cost-optimized clipped conditional standard deviation, then reprofile the safe bets. |
| rollout | Use the value of always extending future pairs to calculate opportunity cost. |
| stationary | Optimize log growth per expected cost. |
| last | Same stationary rule except finish a last locally affordable full pair. |
| finite | Recompute the finite-horizon price and split under the forecast. |
| full_end, finite_end | Withhold all declarations until exhaustion using the running evidence. Keep both arms eligible. |
| finite_split | Reserve half per comparison with no transfer. |
| finite_block | Finish comparisons in index order with pooled remaining units. |

The two planning agents are deterministic or model-based programs. They do not invoke hosted language models. Count all decision computation including their local simulations. The log-growth formula is a one-sided design criterion. The agents target decisions directly.

## Live recipes and accounting

Use disjoint classification datasets from the [LIAC archive](https://github.com/renatopp/arff-datasets/tree/c59f172882592bb58982cc54d2d3c8a2b57e9b73/classification). Keep the last attribute as class, use numeric values or sorted ordinal codes for nominal inputs and fit scaling on training rows. Center missing numeric values at zero after subtracting training means, bound inputs at five standard deviations. Use the registered deterministic split. These encodings are a controlled workload, with no model-quality claim.

Use a one-hidden-layer ReLU classifier and softmax cross-entropy. Each pair has independent weight initialization and common minibatches. Cycle the following SGD comparisons by dataset order in the protocol, eight datasets each.

* Learning rate 0.16 versus 0.025, no momentum.
* Learning rate 0.035 with momentum 0.85 versus 0.1 without momentum.
* The same recipe on both sides, rate 0.05 with independent initializations.

The first checkpoint includes state serialization. Restore weights, velocity, batch indices and step for every purchased continuation. Count repeated roster draws in full. Recompute each roster exhaustively after the live study and verify each paid endpoint. In a separate timing control allow full-only fixed and mixture methods to bypass early evaluation and serialization. These methods have no use for intermediate scores. Report the time of the census separately.

The primary training cap is in work units. Also report serial time from logged frame rates in replay, actual live elapsed and CPU time, policy overhead and a fixed-charge sensitivity to setup and switching. Count failure as a full budget in the charged measure and preserve actual costs alongside it. Entire questions are checkpointed and validated on resume. No result on a held-out panel has been used for selection.
