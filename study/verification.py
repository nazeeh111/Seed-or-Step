"""Build or check the strict replay summary against public records and metric rows."""

import argparse
import csv
import gzip
import json

from .benchmark import SUITES, archive_path, stream
from .common import RESULTS, WORK, atomic, digest
from .tune import lineup

PATH = RESULTS / "verification.json"


def gather():
    checks = {}
    for suite in SUITES:
        checked = {}
        with gzip.open(RESULTS / f"{suite}.csv.gz", "rt") as fh:
            rows = list(csv.DictReader(fh))
        for method in lineup():
            name = method.name
            receipt = json.loads((WORK / "verify" / suite / f"{name}.json").read_text())
            raw = archive_path(suite, method)
            subset = [r for r in rows if r["method"] == name]
            if (
                receipt["sha256"] != digest(raw)
                or receipt["count"] != len(subset)
                or receipt["claims"] != sum(int(r["n_claimed"]) for r in subset)
                or receipt["observations"] != sum(int(r["starts"]) for r in subset)
                or receipt["blocks"] != sum(len(r["plans"]) for r in stream(suite, method))
                or not receipt["exact_plans"]
                or not 0 <= receipt["max_identity_error"] <= 1e-11
            ):
                raise ValueError(f"strict replay receipt mismatch on {suite}, {name}")
            checked[name] = receipt
        if sum(r["count"] for r in checked.values()) != len(rows):
            raise ValueError("unverified records")
        checks[suite] = {
            "methods": checked,
            "totals": {
                key: sum(r[key] for r in checked.values())
                for key in ("count", "observations", "claims", "blocks")
            },
            "max_error": max(r["max_identity_error"] for r in checked.values()),
        }
    return checks


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--publish", action="store_true", help="write a new summary after all strict replays"
    )
    args = p.parse_args()
    current = gather()
    if args.publish:
        if PATH.exists() and json.loads(PATH.read_text()) != current:
            raise ValueError("published replay summary differs")
        atomic(PATH, (json.dumps(current, indent=2, sort_keys=True) + "\n").encode())
    elif current != json.loads(PATH.read_text()):
        raise ValueError("strict replay summary differs")
    for suite, panel in current.items():
        print(suite, panel["totals"], panel["max_error"])


if __name__ == "__main__":
    main()
