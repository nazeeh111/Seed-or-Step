# Can earlier screens overturn the prescription?

The adversarial review produced a strict counterexample to generalizing the last-screen optimum to earlier screens. This check was specified after those counterexamples and after collecting follow-up trials. The score files exist. Their values have not yet been inspected. This is an exploratory analysis using the same held-out workloads. It does not alter the primary criterion or count as new independent replication.

## Target

Use only the lower boundary t = 7/20 with four affordable endpoints and level (7/20)^4 × 33/20. Compare equal unit screening and extension costs at caps eight and nine. Work in the binary channel with an early practical win versus all other early scores, and a terminal win with ties resolved by an independent fair coin. Use no raw tie indicators or tie randomness for decisions. A fresh draw is independent of the past. A controller may remember every paid screen and endpoint. Opening a new draw permanently discards any open draw. Reserve the cost of completion before opening, as in the original design. Treat an extra final screen without a reservation as a sensitivity check on the bounds.

Represent observation histories by full cell counts and screen-only counts. Compare the best possible power at the smaller and larger caps. Verify the error guarantee over the entire i.i.d. null by polynomial bounds. Use a nonnegative mixture of explicit nulls to bound the power of every competing policy by backward induction, independently of the fitted primal solution. Keep both bounds and their gaps, even if large. Resolve tied decisions without access to test data. A numerical optimizer by itself is insufficient for a claim.

## Stress cases

1. Binary screen equal to the endpoint under the alternative, with success probability .55.
2. Same marginal and an independent fair screen.
3. The reviewer's earlier-screen counterexample with counts 55, 5, 5, 35 in low-failure, low-success, high-failure, high-success order.
4. A reversed copy of the first case.
5. Perturb the perfect screen by flipping it independently at rates .05, .25, .50 and 1 while keeping fitted plans fixed.

## Workload check

Use all 16 new live questions and 114 new archival contrasts. Fit only on the committed pilots. Split each tie equally between terminal outcomes when tabulating the empirical binary law and add half a count in each of the four binary cells. If the smoothed pilot mean does not exceed the test boundary, default to the fast complete rule. Keep those questions. Solve at both caps on the pilot law, freeze the resulting distributions of actions, then integrate over the held-out laws. Report exact power on alternatives, false rejection on nulls, and expected training work. Count work through the cap, with a separate price for any saving due to early termination if used. Compare the same history policy at the smaller cap, the optimal complete binary comparator, the learned last-screen prescription and the fitted full ternary adversary. Use 10,000 paired bootstrap resamples of whole games and datasets as in the supplement. Report planner cost and the pilot bill. Count a computed upper bound as a bound only. A subsequent decline in power at a larger cap, gaps in the certificate or prohibitive planner costs are material negative findings.

The design space here allows a single directional test by a fixed deadline. This test is not a substitute for the primary two-sided family confidence sequences. Do not use the real evaluation distribution for optimizing the policies.
