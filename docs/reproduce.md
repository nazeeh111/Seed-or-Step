# Reproduce the evidence

The offline checks need a checkout and Python 3.11 or later. They require no package installation or training. Both stopping replays and the numerical history verifier work without a census. The channel checks and the primary tally use the post-decision reference data.

```sh
python3 -B verify.py --through 28
python3 -B verify.py --show
python3 -B verify_choice.py --through 5
python3 -B verify_choice.py
python3 -B verify_choice.py --all
python3 -B scripts/verify_channel.py
python3 -B scripts/exact_tail.py
python3 -B verify_power.py --case earlier
python3 -B verify_power.py --all
python3 -B scripts/verify_files.py
python3 -B scripts/tally.py --check
```

The first prefix is unresolved. The next paid label brings upward wealth to 42.902704 against a cutoff of 40. The earlier-screen example has disjoint power intervals near 3.985% and 4.128% at eight and nine steps. The remaining commands check all 92 numerical certificates, the released file inventory and every primary outcome tally. The history verifier uses latent cell counts, a different polynomial calculation from the optimizer. The purchase audit reveals the exact moment a fresh run is funded on optdigits. The channel check reads the frozen pilot policies, archive and censuses. It uses power-basis polynomials for ternary size and integer square roots for the upper bound. The tail diagnostic counts ordered resamples without a random seed. Its output is [recorded here](../results/exact-tail.json). The history verifier checks both sides of every power interval, including the upper bound on competitors. A Git revision or separately saved checksum supplies the reference point for integrity. None of these checks can authenticate an unobserved physical training job.

## Analysis environment

Use CPython 3.12 for the closest match. The reported run used 3.12.13 on ARM64 macOS with Apple Clang 21, C++17 and single-threaded training. No cloud accelerator, model API, container or scheduler is needed. Include compiler and math-library versions when comparing a new run. Costs vary with machine load. C++ kernels compile locally with contraction disabled. The reference controller and the terminal rule can also be imported from the checkout without installing the package.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-study.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/work/mpl"
python -B -m unittest discover -s tests -v
```

[Study versions](../requirements-study.txt) pin the direct packages used for analysis. The plotting command uses Matplotlib’s bundled DejaVu fonts so that the pinned build can start with an empty font cache, even if system fonts are inaccessible. [Compatible ranges](../requirements.txt) allow other machines to try the benchmark. Numerical solvers may choose different optimal points. The released decisions, random tickets and rational power certificates stay available independently of the solver.

## Recompute from the published observations

The replay paths are offline after installing dependencies. The first command displays both the controller state and the paid source data. Optional prefixes use one-based settled steps. The saved plan flag `--recorded` skips refitting, retaining the coin, evidence, scheduling and stop checks. Use it if a math library changes a last bit. The stronger verification below does replan. The released [primary summary](../results/verification.json) already records the strict pass on every method. An independent verification rebuilds the 54 local receipts before comparing it.

```sh
python -B -m study.audit live lymph 0 --method finite --show
python -B -m study.audit zoo alien 0 --method challenge --until 4 --show
python -B -m study.audit synthetic reversal 0 --method finite --until 4 --show
python -B -m study.score live --strict
python -B -m study.score zoo --strict
python -B -m study.score synthetic --strict
python -B -m study.verification
python -B -m study.critical_values
python -B -m study.theory
python -B -m study.pitfalls
python -B -m study.transfer
python -B -m study.analyze
python -B -m study.spare_analysis
python -B -m study.terminal_analysis
python -B -m study.history_analysis
python -B -m study.confirm_analysis
python -B -m study.sensitivity
python -B -m study.check_limits
python -B -m study.frontier_checks
python -B -m study.populations
python -B -m study.replication_results
python -B -m study.resources
python -B -m study.accounting
python -B -m study.channel
python -B scripts/verify_channel.py
python -B -m study.tables
python -B -m study.plots all
```

All scoring retains timed measurements from the logs. Omitting `--strict` uses recorded coefficients for faster scoring. For selected strict checks use, for example, `python -B -m study.score zoo --strict --methods finite challenge`. Method receipts go to `work/verify/`. If a long verification is interrupted, rerun that command with the remaining method names and then check the receipts. The original complete score tables stay in the checkout. Strict replay compares recorded schedules, fitted policies, randomization, scores, timing arithmetic and stopping. It does not expect the machine to reproduce a clock reading.

The primary receipts identify the frozen acquisition code. [The allowed transition](../data/reviewed-replay.json) names each source digest on either side of the numerical repairs. [The second transition](../data/numeric-replay.json) covers integer canonicalization in the follow-up. Any other change to an acquisition source breaks that exact replay check. The post-processing tables, statistical controls and plot scripts are separate from the acquisition contract.

## Acquire new observations

The next steps use new local CPU time and download the three public data repositories under `work/`. The checkout helper checks revisions before reuse. If a source already exists at a different revision it stops without replacing it. A fresh measurement tree includes the registered rules and the evaluator’s historical Atari summaries. It excludes benchmark decisions, live censuses, fitted pilot plans and measured local clocks. Use an unused run name if code or inputs have changed.

```sh
python -B scripts/sources.py
python -B scripts/sources.py --check
python -B scripts/study_copy.py --name repeat
cd work/repeat
export MPLCONFIGDIR="$PWD/work/mpl"
python -B -m study.extract
python -B -m study.tune --lock
python -B -m study.benchmark acquire live
python -B -m study.benchmark census live
python -B -m study.benchmark bundle live
python -B -m study.bypass
python -B -m study.score live --strict
python -B -m study.benchmark acquire zoo
python -B -m study.benchmark bundle zoo
python -B -m study.score zoo --strict
python -B -m study.benchmark acquire synthetic
python -B -m study.benchmark bundle synthetic
python -B -m study.score synthetic --strict
python -B -m study.verification --publish
python -B -m study.transfer
python -B -m study.analyze
```

The new tree starts with the frozen policy grid. Tuning on the development suite checks that grid and can be skipped for a fixed-policy replication. For an interrupted acquisition, repeat the same acquire command. It checks completed records before continuing. Full questions are the atomic checkpoint unit. A new process can handle a disjoint set of questions with `--shards 2 --shard 0` and another with `--shards 2 --shard 1`. Use the same configuration and checkout and wait for both before bundling. Run timing comparisons in a single process. Keep all streams, including exhausted and incorrect ones. Avoid interrupting a live pair deliberately, since individual unsettled optimizer states are held in memory.

## Repeat the direct power studies

Continue in the isolated measurement tree. The pilot ledger precedes actual evaluation. A newly fitted policy can differ from a published one, especially at optimization ties. Solver initialization matters. In a shared process the default HiGHS thread pool can send the history optimizer to its interior-point fallback. Use the separate processes shown here. The frozen search used up to ten rounds and retained both certified limits. The no-information regression also allows 32 rounds when necessary to check a tighter precision goal. No test changes a published pilot. For the recorded decisions, use the prior offline path. For a new test keep the exact pre-assessment commitment produced below together with its results.

```sh
python -B -m study.spare_live pilot
python -B -m study.spare_archive pilot
cp work/spare-v1/archive/lock.json data/spare-pilots.json
python -B -m study.spare_live live
python -B -m study.spare_live census
python -B -m study.spare_archive evaluate
python -B -m study.spare_analysis
python -B -m study.terminal_trials collect
python -B -m study.terminal_analysis
python -B -m study.history_fit fit
python -B -m study.history_trials collect
python -B -m study.history_analysis
python -B verify_power.py --all
python -B -m study.confirm_fit collect
python -B -m study.confirm_trials decisions
python -B -m study.confirm_trials census
python -B -m study.confirm_analysis
python -B -m study.sensitivity
python -B -m study.replicate pilots
python -B -m study.replicate decisions
python -B -m study.replicate census
python -B -m study.replication_results
python -B -m study.resources
python -B -m study.accounting
python -B -m study.channel
python -B scripts/verify_channel.py
```

A failed or missing stage stops the next one. The live pilot and evaluation panels checkpoint by dataset. The history search checkpoints each distribution and budget. Inspect the last completed file and rerun the corresponding stage. The analysis reads the held-out populations only after decisions are fixed. A zero observation count is allowed in the deliberately randomized ternary challenger. The sensitivity check strips its unconditional rejection component. It is never used to declare superiority in the joint controller.

## Build the paper

Return to the repository root. A recent TeX Live distribution with pdfLaTeX, Latin Modern, AMS packages, booktabs, graphics, geometry, xcolor and hyperref suffices. The figures are already vector PDFs. No bibliography download or shell escape is necessary.

```sh
python3 -B scripts/build_paper.py
```

This builds [the source archive](../paper/source.tar.gz), verifies its members and compiles a fresh extraction three times. The resulting [paper](../paper/main.pdf) is copied from that extraction. The build rejects overfull boxes, missing characters or unresolved references. Microtypography and hashes may vary across TeX distributions. The source is a single article with one root file `main.tex`.
