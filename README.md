# Seed or Step

**When is it worth paying to finish a run, and when should the same compute buy an independent seed?** This repository contains a decision rule, an exact small-budget benchmark, and a larger test of adaptive stopping. Every record distinguishes the checkpoint the controller saw from an endpoint it chose to leave unmeasured.

[Paper (PDF)](paper/main.pdf) · [LaTeX source](paper/source.tar.gz) · [Results and limits](results/analysis.md) · [Raw decisions](results/raw) · [Reproduce](docs/reproduce.md)

![In a binary example the value of one spare screen vanishes below a level threshold. Reversing just five percent of checkpoints removes the learned policy's advantage over complete sampling.](docs/decision-value.png)

The left panel uses a true hit rate of 55%, a null boundary of 35% and four affordable endpoints. Each endpoint takes two steps. Adding a ninth step to eight increases optimal power from **12.898% to 13.920%** at the rightmost level. In the right panel we freeze the fitted policy and corrupt the screen. The underlying endpoint distribution stays the same. [Exact bounds and shift results](results/history.json)

**The hardest comparison gives the binary controller a perfect checkpoint.** On the final cohort its best mean power was 53.55% for the five alternatives above 0.65 and 41.14% for the twelve above 0.35. A complete test retaining ties reached 56.75% and 43.65%. This post hoc comparison is conditional on the measured seed rosters. It does not hold across the Atari panel. [Derivation](paper/ceiling.tex) · [Executable witnesses](seedstep/terminal/ceiling.py) · [Paired uncertainty](results/analysis.md#a-stronger-opponent)

## Check a real decision

Use Python 3.11 or later from the checkout. These checks need no package installation, network or training hardware.

```sh
python3 -B verify.py --through 28
python3 -B verify.py --show
python3 -B verify_power.py --case earlier
python3 -B scripts/verify_channel.py
```

In the first command the evidence is **31.1467**, short of the required 40. At the next checkpoint a recorded random draw buys the terminal measurement. The result is 24 versus 20 correct predictions on 37 examples. Evidence reaches **42.9027** and the controller stops. A tie would have left it unresolved. The ledger includes all 29 starts, 21 completions and eight withheld outcomes. [Inspect every observation and the calculation](docs/audit.md).

The third command independently bounds the highest possible rejection probability with eight and nine units on a constructed case. Try `python3 -B verify_power.py --all` to check all 92 numerical certificates. It uses latent cell counts and rational arithmetic, independent of the optimizer. The fourth command checks 308 comparisons and 203 rational policies against the binary power ceiling.

To watch a real **fresh seed** purchase, run `python3 -B verify_choice.py --through 5`, then omit the prefix limit. The fifth action sees a 194–164 lead. Under the 32-pair pilot, that checkpoint category slightly underperforms the average at completion. The controller discards the run and spends its last two units on a fresh pair. [Why the rule can replace an early winner](docs/audit.md#a-decision-to-leave-a-run-unfinished).

## What survived the comparisons?

| Question | Finding |
|---|---|
| Can another checkpoint help when the number of affordable endpoints is fixed? | Yes, for some laws and error levels. There is also a sharp range in which even perfect prediction cannot improve on independent full runs. The paper classifies the one-extra-start problem. |
| Can a small pilot reliably identify the right runs? | The fitted fallback gained 0.114 and 0.592 percentage points over a binary complete test on the final cohort. On disjoint seeds a simple rule with no pilot did better at both thresholds. A pilot can cost more than the entire decision budget. |
| Did planning for log evidence deliver a general speedup? | No. On 57 held-out Atari games it resolved 502 of 684 replay streams correctly, versus 510 for full sequential sampling and 539 for an independent planning agent. It resolved 10 of 24 live questions, versus 11 for fixed sampling. |
| What is the uncertainty unit? | A whole question, game or dataset. Repeated seeds, checkpoints, stream replicates and pilot blocks do not count as new workloads. |

The methods target the same prespecified error allowance within each comparison. An equal allowance does not ensure equal realized error. This is a research artifact with small CPU workloads and historical training records. No actual GPU saving or external replication is claimed. The raw ternary benchmark includes four randomized false calls before any assessment label. Suppressing that branch preserves its alternative power on the final cohort. Read [the strongest objections](docs/adversarial.md) before interpreting the numbers.

## Choose a controller

* For **one directional deadline**, read [the action rule and its price](docs/deciding.md). The lightweight [fallback](seedstep/terminal/fallback.py) uses one remembered screen. The [history optimizer](seedstep/terminal/optimize.py) gives checkable bounds for small binary problems.
* For **repeated looks and multiple comparisons**, the [sequential controller](seedstep/session.py) commits to probabilities for every screen bin, settles the evidence on either action, and cycles over unresolved comparisons. See [the assumptions and proof](docs/theory.md). The log-growth planner is heuristic for timely resolution.
* For **a benchmark or replication**, start from [the original contract](docs/protocol.md), [the locked designs](docs/locked-design.md), [input provenance](data/README.md) and [the reproduction commands](docs/reproduce.md).

To generate a new two-comparison teaching example, choose an unused receipt path.

```sh
mkdir -p work
python3 -B -m seedstep demo work/example.jsonl
python3 -B -m seedstep audit work/example.jsonl --until 5 --show
python3 -B -m seedstep audit work/example.jsonl
```

For real training, implement `start(comparison, seed_index)` to return the registered screen bin and preserve the paired state. Implement `finish()` to resume those same weights, optimizer and batch order. Return 1, ½ or 0 for a practical win, tie or loss. [The live trainer](study/training.py) shows how to serialize and restore a paired run. Keep future outcomes, identities and durations out of all controller calls. Never retry a purchased outcome based on its value.

The decision target is net frequency of important wins, rescaled to [0,1]. The main design declares superiority above 0.65, inferiority below 0.35, and practical equivalence strictly between them, only if the entire simultaneous confidence set supports the region. A boundary or conflicting evidence requires abstention. Equivalence in this sense can include offsetting large gains and losses.

## Relation to prior work

[ComputeWise](https://arxiv.org/abs/2611.31027v1) measures how efficiently research agents use compute. [Confidence sequences](https://doi.org/10.1214/20-AOS1991) protect repeated looks. [Best-arm identification](https://proceedings.mlr.press/v49/garivier16a.html) allocates observations among alternatives. [Active inference](https://proceedings.mlr.press/v235/zrnic24a.html) and [cost-aware evaluation](https://arxiv.org/abs/2506.07949) address selective measurement. Our question is how to price completion of **this same draw** under a hard cap, when stopping a run leaves its endpoint permanently unknown. The contribution is a finite-budget power calculation and an account of where its operational advantage vanishes.

The paper is an unrefereed preprint. The [study data notes](data/README.md) identify third-party sources and terms. Cite the paper and the exact Git revision for numerical work.
