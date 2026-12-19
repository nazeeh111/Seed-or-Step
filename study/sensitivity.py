"""Post-registration attacks on binary gains and the full ternary opponent."""

import csv
import itertools
import json
from fractions import Fraction as F
from math import comb

import numpy as np

from seedstep.terminal.fallback import Fallback

from . import confirm_fit as cf
from . import confirm_trials as ct
from . import spare_live as live
from .common import RESULTS, atomic, seed
from .confirm_data import NAMES, SPEC
from .deadline import GRID, law, mean, power
from .gates import fixed_cut
from .score import csv_bytes

PILOT_DRAWS = 5000


def tail(probs, k):
    """Poisson-binomial upper tail for fixed tasks under independent fresh streams."""
    pmf = [1.0]
    for a in probs:
        nextrow = [0.0] * (len(pmf) + 1)
        for i, p in enumerate(pmf):
            nextrow[i] += p * (1 - a)
            nextrow[i + 1] += p * a
        pmf = nextrow
    return sum(pmf[k:])


def perturbed(task, bi, counts, table):
    """Choose only from resamples of the *pilot*. Then integrate over test outcomes."""
    b = cf.BANDS[bi]
    rng = np.random.default_rng(seed("pilot-stability", SPEC["seed"], task, bi))
    w = np.array(counts, dtype=float).reshape(-1)
    draws = rng.multinomial(SPEC["pilot"], w / w.sum(), PILOT_DRAWS).reshape(-1, 3, 3)
    sizes = draws.sum(axis=2)
    hits = draws[:, :, 1] + 2 * draws[:, :, 2]
    total = hits.sum(axis=1)
    active = total * b.t.denominator > 2 * SPEC["pilot"] * b.t.numerator
    select = (hits * SPEC["pilot"] < sizes * total[:, None]) & active[:, None]
    labels = select @ np.array([1, 2, 4])
    empirical = []
    for code in range(8):
        action = frozenset(i for i in range(3) if code & (1 << i))
        empirical.append(float(Fallback(b.n, b.t, b.r, action).expectation(table)[0]))
    return np.array(empirical)[labels] - empirical[0]


def deterministic(b, table):
    probs = np.asarray(table, dtype=float).sum(axis=0) / np.sum(table)
    pmf = np.array([1.0])
    for _ in range(b.n):
        pmf = np.convolve(pmf, probs)
    cutoff = fixed_cut(b.n, float(b.t), float(b.eta))
    return float(pmf[cutoff:].sum())


def main():
    plans = cf.load(full=False)
    decisions = live.read(ct.PUBLIC / "decisions.json.gz")["items"]
    census = live.read(ct.PUBLIC / "census.json.gz")["items"]
    with (RESULTS / "confirmation.csv").open() as f:
        summary = {(r["task"], r["method"], int(r["n"])): r for r in csv.DictReader(f)}
    table_out = []
    panels = []
    for bi, b in enumerate(cf.BANDS):
        gains = []
        refits = []
        nulls = []
        false = early = 0
        fallback_adv = []
        empirical = []
        for name in NAMES:
            record = plans[name]
            counts = live.matrix(record["observations"], record["nv"])
            table = live.matrix(census[name], record["nv"])
            q = mean(law(table))
            frozen = record["plans"][bi]
            rule = Fallback(b.n, b.t, b.r, frozenset(frozen["learned"]["rule"]["replace"]))
            learned = rule.expectation(table)[0]
            fast = Fallback(b.n, b.t, b.r, frozenset()).expectation(table)[0]
            gain = learned - fast
            entry = summary[name, "learned", b.n]
            if abs(float(gain) - float(entry["gain"])) > 1e-14:
                raise ValueError("wrong effect")
            nominal = frozen["ternary"]["rule"]["raw"]
            raw = power(law(table), b, nominal)
            no_data = F(nominal["tickets"][0], GRID)
            # Couple the test to the same ticket, suppressing only unconditional rejection.
            without = raw - no_data
            if without < 0:
                raise ValueError("nonmonotone")
            group = [r for r in decisions[name] if r["boundary"] == bi and r["method"] == "ternary"]
            hits = sum(r["reject"] for r in group)
            empty = sum(r["reject"] and not r["actions"] for r in group)
            if empty != sum(F(z["coins"][0][1], GRID) < no_data for z in group):
                # confirm_trials uses [denominator, draw] pairs.
                raise ValueError("unconditional branch changed")
            trial = perturbed(name, bi, counts, table)
            shifts = [rule.expectation(list(p))[0] - fast for p in itertools.permutations(table)]
            prior = deterministic(b, table)
            if q > b.t:
                gains.append(float(gain))
                refits.append(trial)
                fallback_adv.append(float(learned - without))
                empirical.append(
                    [float(min(shifts)), float(learned) - prior, float(raw), float(no_data)]
                )
            else:
                nulls.extend([float(raw)] * len(group))
                false += hits
                early += empty
            table_out.append(
                {
                    "task": name,
                    "n": b.n,
                    "q": float(q),
                    "alternative": int(q > b.t),
                    "gain": float(gain),
                    "worst_permutation": float(min(shifts)),
                    "pilot_bootstrap_mean": float(trial.mean()),
                    "pilot_negative": float(np.mean(trial < 0)),
                    "raw_rejection": float(raw),
                    "raw_no_data": float(no_data),
                    "observed_raw": hits,
                    "observed_no_data": empty,
                    "raw_guarded": float(without),
                    "fixed_sum": prior,
                }
            )
        nz = sum(g != 0 for g in gains)
        win = sum(g > 0 for g in gains)
        leave = [np.mean(gains[:j] + gains[j + 1 :]) for j in range(len(gains))]
        changes = np.mean(refits, axis=0)
        aux = np.mean(empirical, axis=0)
        panels.append(
            {
                "n": b.n,
                "positive": win,
                "nonzero": nz,
                "one_sided_sign": sum(comb(nz, i) for i in range(win, nz + 1)) / 2**nz,
                "leave_one_out_range": [float(min(leave)), float(max(leave))],
                "pilot_resamples": PILOT_DRAWS,
                "mean_across_pilots": float(changes.mean()),
                "pilot_quantiles": np.quantile(changes, [0.025, 0.975]).tolist(),
                "adversarial_permutation": float(aux[0]),
                "learned_minus_fixed": float(aux[1]),
                "learned_minus_guarded": float(np.mean(fallback_adv)),
                "raw_no_data_alt": float(aux[3]),
                "raw_null_decisions": len(nulls),
                "raw_false": false,
                "raw_false_no_data": early,
                "raw_expected_false": sum(nulls),
                "raw_false_tail": tail(nulls, false) if nulls else None,
            }
        )
    atomic(
        RESULTS / "sensitivity.json",
        (json.dumps(panels, indent=2, allow_nan=False) + "\n").encode(),
    )
    atomic(RESULTS / "sensitivity.csv", csv_bytes(table_out))
    print(panels)


if __name__ == "__main__":
    main()
