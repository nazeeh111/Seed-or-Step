# Evidence and inputs

## Frozen choices

The [protocol](../study/protocol.json) is the registration. `selection.json` contains the development grids and 18 frozen benchmark configurations. The two differently named identical full-observation controls make timing variability visible. `development.json.gz` retains costs and per-question outcomes for all 28 tuning options. The test panels are disjoint from tuning.

## Training records

[The reduced Atari data](zoo.csv) derive from [DQN Zoo](https://github.com/google-deepmind/dqn_zoo/tree/45061f4bbbcfa87d11bbba3cfc2305a650a41c26), by John Quan and Georg Ostrovski at DeepMind. The source archive is `results.tar.gz` at that revision. Its SHA-256 is `e583e3f937231508204f0370147aa2968b844d62e5f545d67d65cd6556004b28`. This is a modified subset of the release under the [Apache 2.0 license](DQN-Zoo-LICENSE). The [extractor](../study/extract.py) selects DQN, Double DQN and Rainbow. For each of 855 training curves it averages the last five reported human-normalized returns through iterations 25 and 200, and sums frame counts divided by the corresponding per-iteration rates. All 57 games and five seeds per recipe are retained. The summary fields give game, recipe, seed, early and final score, seconds to the early observation, and additional seconds to completion. Only the evaluator has access to the complete file.

The [live metadata](live_manifest.json) identify the input files from the [LIAC ARFF collection](https://github.com/renatopp/arff-datasets/tree/c59f172882592bb58982cc54d2d3c8a2b57e9b73/classification) by SHA-256, training and validation counts and the paired SGD settings. No individual feature rows are distributed here. `census.json.gz` contains the post-decision census of 160 independently initialized pairs per dataset. Each four-integer array holds correct counts in candidate, reference order, first at step eight and then at step 64. Timing for obtaining that reference is separate. Controller inputs never include these arrays.

## Scope of truth

On the live and replay panels each question is about a particular finite seed distribution. With-replacement draws may repeat. Each repetition incurs its full cost. Replay is exact for this empirical distribution. Neither census nor replay establishes the behavior of a larger population of unmeasured seeds. A trace ID made public for checking is withheld from the policy during acquisition.

## One-screen follow-up

[Supplemental Atari summaries](spare-zoo.csv) are a second, modified subset of the same DQN Zoo archive and license. C51, prioritized replay, IQN and QR-DQN contribute 1,140 distinct curves. Average the five entries through 100 and 200. Use only IDs 1 and 2 for training the decision rule and only 3, 4 and 5 to evaluate it. In each part take the full Cartesian product. Four and nine pairs within a game are dependent. The analysis resamples games.

[The pilot commitment](spare-pilots.json) fixes the 32 paired observations on each of 16 additional live datasets, archive pilot counts, fitted policies and exact rejection tickets before the follow-up outcomes. Policy lists are in [boundary order](../study/spare.json). Archive keys are game name followed by comparison index. Each live entry contains the source digest, validation size, count pairs at 32 and 64 updates, then the fitted plans. A feature missing across the training fold is set to zero. This affects the TBG column in hypothyroid. The recheck produced identical scores and plans on all 16 pilots.

[Three compressed ledgers](../results/raw/spare/) contain the new live decisions and census, the new archive decisions, and the later head-to-head comparison of fast completion with conditional replacement. Each envelope carries its own checksum. All timers in these ledgers are nanoseconds except for modeled archive occupancy, which is in seconds. A direct purchase shows only the endpoint, an extension uses the current state or trace, and a new purchase discards any prior open state. On a tie the binary rule uses only the resulting hit. A raw ternary rule sees the tie. The ledger permits the auditor to see the conversion and original counts after the fact.

The [numerical compatibility record](numeric-replay.json) pairs exact source digests before and after canonicalizing fixed-width integer inputs to arbitrary precision. The released forecasts were ordinary Python integers. Both versions are checked explicitly, with no wildcard version allowance.
