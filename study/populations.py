"""Describe the finite benchmark targets and check a log-versus-power separation."""

import json
from fractions import Fraction as F
from statistics import mean

from seedstep.solver import Law, program, stage, threshold

from .benchmark import keys
from .common import RESULTS, atomic
from .score import csv_bytes
from .worlds import truth, truth_after


def comparison_rows(suite):
    for key in keys(suite):
        _, task, rep = key
        if suite == "zoo" and rep:
            continue
        means, ties = truth_after(key)
        for index, (m, tie) in enumerate(zip(means, ties, strict=True)):
            yield {
                "panel": suite,
                "task": task,
                "question": rep,
                "comparison": index,
                "mean": m,
                "win": m - tie / 2,
                "tie": tie,
                "loss": 1 - m - tie / 2,
                "truth": truth(m),
            }


def spare():
    t = F(13, 20)
    eta = F(1, 80)
    q = F(9, 10)
    n = 8
    law = Law((0.5, 0.5), ((0.04, 0.02, 0.94), (0.14, 0.02, 0.84)))
    price = stage(law, float(t), 0)
    v, _ = program(law, float(t), 1, 1, 2 * n + 1)
    minimum = min(threshold(row, price.stake, float(t)) for row in law.conditional)
    if not (
        eta <= t**n
        and v[-1] > v[-2] + 1e-8
        and minimum > price.growth / 2
        and abs(v[-2] - n * price.growth) < 1e-8
        and abs(law.mean - float(q)) < 1e-10
    ):
        raise ArithmeticError("growth and power example failed")
    return {
        "t": str(t),
        "q": str(q),
        "eta": str(eta),
        "n": n,
        "two_n_log": v[-2],
        "two_n_plus_one_log": v[-1],
        "power_either_cap": str(eta * (q / t) ** n),
        "power": float(eta * (q / t) ** n),
        "full_rate": price.growth / 2,
        "minimum_price": minimum,
    }


def main():
    rows = []
    report = {}
    for panel in ("live", "zoo", "synthetic"):
        comp = list(comparison_rows(panel))
        rows.extend(comp)
        report[panel] = {
            "questions": len(keys(panel)) // (12 if panel == "zoo" else 1),
            "comparisons": len(comp),
            "ties": mean(r["tie"] for r in comp),
            **{
                z: sum(r["truth"] == z for r in comp)
                for z in ("superior", "inferior", "equivalent", "boundary")
            },
        }
    report["log_and_power"] = spare()
    atomic(RESULTS / "targets.csv", csv_bytes(rows))
    atomic(
        RESULTS / "targets.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    print(report)


if __name__ == "__main__":
    main()
