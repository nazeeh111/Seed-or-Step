# Seed or Step

A checkpoint can tell you which run to finish. Using just the finished runs to estimate how often a recipe wins can give the wrong answer. This controller commits to a randomized continuation rule **before** the next paired seed, accounts for the postponed measurement when updating evidence, and records every decision.

## Try a decision

The controller and the synthetic example require only Python 3.11 or later. Run these commands from the repository root. Choose a new output path for each experiment.

```sh
python3 -m seedstep demo example.jsonl
python3 -m seedstep audit example.jsonl
python3 -m seedstep audit example.jsonl --until 5 --show
python3 -m unittest discover -s tests -v
```

The first command creates a two-comparison teaching example. The audit recomputes the schedule, probability of extending each run, random draw, factors, confidence bounds and stopping decision. The prefix command reads only through the fifth settled pair. Use `--sha256 DIGEST` to check the final chain against a separately retained digest. A chain alone cannot authenticate a training result or prevent wholesale replacement of a log.

## Connect training

Implement `start(comparison, seed_index)` to start two paired recipes with a new independent seed and return a predeclared integer checkpoint bin. Keep the optimizer, data order and model states in the training process. Implement `finish()` to continue that same pair and return 1 for a meaningful win, 0 for a meaningful loss and 0.5 for a practical tie. Freeze the metric, horizon, per-seed margin and failure rule before use. Plan for independent streams across comparisons. An unpurchased endpoint stays absent.

```python
from pathlib import Path
from seedstep.session import Design, run

# trainer implements start and finish as described above
design = Design(comparisons=2, bins=2, budget=640, start=1, extra=7)
# receipt = run(design, trainer, Path("trial.jsonl"))
```

A unit is a registered training allocation. Allow for actual controller and restart overhead separately. Never retry or omit a purchased outcome because of its value or latency. A partial log can support an audit of its settled prefix only.

## What is guaranteed

For independent paired seeds, the default simultaneous confidence sequences target 95% family coverage across all registered comparisons and all settled looks. The estimand is the net frequency of practically important wins minus losses, rescaled to [0,1]. The default equivalence region is (0.35, 0.65) on that scale. The endpoints of the region require abstention when still plausible. A balanced mix of large gains and losses can have zero net advantage.

[Decision rule and assumptions](docs/theory.md) explains the opportunity price, the inference argument and the gap between log growth and decision power. The one-sided planning objective is a model-based calculation. This example supplies no evidence of empirical savings.
