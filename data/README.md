# Evidence and inputs

## Frozen choices

The [protocol](../study/protocol.json) is the registration. `selection.json` contains the development grids and 18 frozen benchmark configurations. The two differently named identical full-observation controls make timing variability visible. `development.json.gz` retains costs and per-question outcomes for all 28 tuning options. The test panels are disjoint from tuning.

## Training records

[The reduced Atari data](zoo.csv) derive from [DQN Zoo](https://github.com/google-deepmind/dqn_zoo/tree/45061f4bbbcfa87d11bbba3cfc2305a650a41c26), by John Quan and Georg Ostrovski at DeepMind. The source archive is `results.tar.gz` at that revision. Its SHA-256 is `e583e3f937231508204f0370147aa2968b844d62e5f545d67d65cd6556004b28`. This is a modified subset of the release under the [Apache 2.0 license](DQN-Zoo-LICENSE). The [extractor](../study/extract.py) selects DQN, Double DQN and Rainbow. For each of 855 training curves it averages the last five reported human-normalized returns through iterations 25 and 200, and sums frame counts divided by the corresponding per-iteration rates. All 57 games and five seeds per recipe are retained. The summary fields give game, recipe, seed, early and final score, seconds to the early observation, and additional seconds to completion. Only the evaluator has access to the complete file.

The [live metadata](live_manifest.json) identify the input files from the [LIAC ARFF collection](https://github.com/renatopp/arff-datasets/tree/c59f172882592bb58982cc54d2d3c8a2b57e9b73/classification) by SHA-256, training and validation counts and the paired SGD settings. No individual feature rows are distributed here. `census.json.gz` contains the post-decision census of 160 independently initialized pairs per dataset. Each four-integer array holds correct counts in candidate, reference order, first at step eight and then at step 64. Timing for obtaining that reference is separate. Controller inputs never include these arrays.

## Scope of truth

On the live and replay panels each question is about a particular finite seed distribution. With-replacement draws may repeat. Each repetition incurs its full cost. Replay is exact for this empirical distribution. Neither census nor replay establishes the behavior of a larger population of unmeasured seeds. A trace ID made public for checking is withheld from the policy during acquisition.
