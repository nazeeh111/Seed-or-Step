# Reconstruct a stop

Use a clean checkout and Python 3.11 or later. The worked example needs no compiler, packages, network, device or training corpus.

```sh
python3 -B verify.py --through 28
python3 -B verify.py --show
python3 -B -m unittest discover -s tests -p 'test_receipt.py'
```

The [standard-library verifier](../verify.py) uses a separate numerical implementation of the learning and planning calculation from the fast benchmark. It opens the selected, checksummed live record and uses only the validation size from the live manifest. It never reads the independent census. The tests also physically remove step 29, the last plan and the final result before checking step 28. To inspect another finite live run, pass `--task` and the dataset name from the register.

The paired scores below count correct predictions on 37 validation examples. A practical win requires an advantage greater than 0.02, so a difference of one suffices here. The live `lymph` trial cycled to the first recipe pair in the register. Each new start costs one, completion another seven. The evidence threshold is 40 for one comparison, two directions and a family error allowance of 0.05.

| Start | Roster index | Early counts | Coin and threshold | Final counts | Total units | Upward wealth at 0.65 |
|---:|---:|---:|---|---|---:|---:|
| 26 | 117 | 23 vs 7 | 54,584 ≥ 39,931 | Unavailable | 152 | 17.2720 |
| 27 | 104 | 21 vs 10 | 1,875 < 39,931 | 27 vs 25 | 160 | 22.8474 |
| 28 | 91 | 18 vs 20 | 32,787 < 51,389 | 25 vs 22 | 168 | 31.1467 |
| 29 | 18 | 19 vs 10 | 24,961 < 45,536 | 24 vs 20 | 176 | 42.9027 |

At start 28 the early loser reversed. The evidence remained unresolved. Start 29 used a plan based on the first 28 settled pairs. The ticket was drawn uniformly from 0 to 65,535 and paid for an extension. With stake 0.832669207 and reserve 0.334356556679 in this bin, the last update was

$$
31.146728\times\frac{1+0.832669207(1-0.65)-0.334356556679}{45536/65536}=42.902704.
$$

A last-pair loss or tie would have given 5.576830 or 24.239767. Neither crosses 40. The actual win yielded the first superiority declaration and a simultaneous interval with lower limit 0.653430. The ledger includes 29 starts, 21 extensions and eight unobserved endpoints. A repeated roster index is charged each time. The index is joined for the audit only.

## All designs

After installing the benchmark dependencies, the general replay supports any published question. For example,

```sh
python3 -m study.audit live lymph 0 --method finite --show
python3 -m study.audit live lymph 0 --method finite --until 28
```

Default mode regenerates the planning blocks. With `--recorded` the program uses the saved coefficients to recheck the coin, available observations, evidence and stopping rule when floating-point libraries differ. In both modes the source comparison runs after the controller replay. To examine a synthetic or Atari record use the panel name, family or game, and zero-based replicate. A full check also confirms that the controller did not accept data after termination.

## Raw format

Each file under `results/raw/PANEL/` ending in `.jsonl.gz` has one line per run. The `sha256` covers the sorted, compact JSON of `record` plus a newline. The panel contract binds the acquisition sources, settings and sample size. The Git revision supplies the external reference point. Hashes alone cannot prove honest measurement.

* `key` identifies the panel, task and replicate. `parameters` gives comparison count, cap in complete pairs per comparison, screen cost, extension cost and a private-to-the-controller coin seed.
* `plans` contains blocks in the form `[starts_already_settled, comparison, p0, p1, p2, up, down, price]`. Each integer probability is divided by 65,536. The directional arrays contain the target, stake and three reserves. For fixed-look and mixture controls the cash coefficients are unused. The registered test is reconstructed from their observed labels.
* `events` records `[comparison, early_bin, final_bin_or_minus_one, ticket]`. Bins 0, 1 and 2 mean a loss, tie or win, respectively. A paid factor is based on half the final bin. When the final bin is −1, only the skip factor enters.
* `origin` is evaluator-only provenance. Atari uses the zero-based Cartesian product index of two recorded seeds. Live rows contain a roster index, two early counts and, only after purchase, two final counts. Synthetic observations regenerate from the private evaluation stream. No method receives `origin`.
* `result.claims` lists the number of settled pairs, cumulative units, comparison and conclusion. `clock_ns` contains controller CPU, controller elapsed, executor CPU, executor elapsed and overall elapsed times. `device_ns` gives live CPU and elapsed for the screen and then for the extension, zero for an unfunded stage. Atari `serial_seconds` is reconstructed from frame rates.
* The separate `bypass.json.gz` records a matched check of 64 full pairs per dataset. Rows give roster index, direct-first flag, direct CPU, direct elapsed, checkpointed CPU and checkpointed elapsed, all in nanoseconds. These are extra diagnostic runs outside the policy competition.
