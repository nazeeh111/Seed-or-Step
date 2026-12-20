"""Account once for each recorded measurement, including pilots and reference runs."""

import csv
import gzip
import json

from .common import DATA, RESULTS, atomic
from .score import csv_bytes
from .spare_live import read

RAW = RESULTS / "raw"
NS = 1e-9


def tabulate():
    table = []

    def add(name, units, count, train=0.0, control=0.0, duration=0.0, modeled=0.0, combined=0.0):
        table.append(
            {
                "measurement": name,
                "unit": units,
                "count": count,
                "executor_cpu_s": train,
                "controller_cpu_s": control,
                "combined_cpu_s": combined,
                "local_elapsed_sum_s": duration,
                "modeled_serial_s": modeled,
            }
        )

    development = json.loads(gzip.decompress((DATA / "development.json.gz").read_bytes()))
    pool = [z for group in development.values() for z in group]
    add(
        "development",
        "policy-question",
        sum(len(r["questions"]) for r in pool),
        combined=sum(r["cpu_ns"] for r in pool) * NS,
        duration=sum(r["elapsed_ns"] for r in pool) * NS,
    )
    for suite in ("synthetic", "zoo", "live"):
        with gzip.open(RESULTS / f"{suite}.csv.gz", "rt") as f:
            z = list(csv.DictReader(f))
        add(
            suite,
            "policy-question",
            len(z),
            sum(float(r["executor_cpu"]) for r in z),
            sum(float(r["controller_cpu"]) for r in z),
            sum(float(r["runner_elapsed"]) for r in z),
            sum(float(r["device"]) for r in z) if suite == "zoo" else 0.0,
        )
    cens = json.loads(gzip.decompress((DATA / "census.json.gz").read_bytes()))
    add(
        "primary-census",
        "pair",
        sum(len(t["pairs"]) for t in cens.values()),
        sum(t["cpu_ns"] for t in cens.values()) * NS,
        duration=sum(t["wall_ns"] for t in cens.values()) * NS,
    )
    pairs = json.loads(gzip.decompress((RAW / "bypass.json.gz").read_bytes()))
    runs = [z for task in pairs for z in task["times"]]
    for name, k in (("direct", 2), ("interrupted", 4)):
        add(
            "timing-" + name,
            "pair",
            len(runs),
            sum(r[k] for r in runs) * NS,
            duration=sum(r[k + 1] for r in runs) * NS,
        )

    def measure(name, group):
        rows = [z for part in group for z in part]
        add(
            name,
            "pair",
            len(rows),
            sum(z[2] + z[4] for z in rows) * NS,
            duration=sum(z[3] + z[5] for z in rows) * NS,
        )

    def fitting(name, times):
        rows = list(times)
        add(
            name,
            "fit",
            len(rows),
            control=sum(v[0] for v in rows) * NS,
            duration=sum(v[1] for v in rows) * NS,
        )

    def executions(name, groups, arc=False, field="actions"):
        rows = [z for group in groups for z in group]
        events = [a for z in rows for a in z["actions" if field == "terminal-actions" else field]]
        cpu = sum(z["controller"][0] for z in rows) * NS
        wall = sum(z["controller"][1] for z in rows) * NS
        if arc:
            charge = sum(z[3] if field == "actions" else z[2][1] for z in events)
            add(name, "policy-question", len(rows), control=cpu, duration=wall, modeled=charge)
        else:
            add(
                name,
                "policy-question",
                len(rows),
                sum(a[-2] for a in events) * NS,
                cpu,
                wall + sum(a[-1] for a in events) * NS,
            )

    live = read(RAW / "spare/live.json.gz")["cases"]
    arcade = read(RAW / "spare/archive.json.gz")
    measure("supplement-pilot", [v["pilot"]["pilot"] for v in live.values()])
    fitting(
        "supplement-live-fit",
        (
            (v["cpu"], v["wall"])
            for task in live.values()
            for row in task["pilot"]["plans"]
            for v in row.values()
        ),
    )
    with (DATA / "spare-zoo.csv").open() as f:
        curves = [z for z in csv.DictReader(f) if int(z["seed"]) in (1, 2)]
    add(
        "supplement-archive-pilot",
        "single-curve",
        len(curves),
        modeled=sum(float(z["early_seconds"]) + float(z["remaining_seconds"]) for z in curves),
    )
    fitting(
        "supplement-archive-fit",
        (
            (v["cpu"], v["wall"])
            for task in arcade["pilots"].values()
            for row in task["plans"]
            for v in row.values()
        ),
    )
    executions("supplement-live", [v["logs"] for v in live.values()])
    executions("supplement-archive", arcade["runs"].values(), True)
    measure("supplement-census", [v["truth"] for v in live.values()])
    terminal = read(RAW / "spare/terminal.json.gz")
    for phase in ("live", "archive"):
        fitting(
            "terminal-fit-" + phase,
            (
                v["fit"]
                for task in terminal[phase].values()
                for row in task["plans"]
                for v in row.values()
            ),
        )
        executions(
            "terminal-" + phase,
            [v["runs"] for v in terminal[phase].values()],
            phase == "archive",
            "actions" if phase == "live" else "terminal-actions",
        )

    designs = read(RAW / "history/policies.json.gz")
    fitting("history-search", (z["clock"] for z in designs.values()))
    records = read(RAW / "history/decisions.json.gz")
    for phase in ("live", "archive"):
        executions("history-" + phase, records[phase].values(), phase == "archive", "observations")

    confirm = read(DATA / "confirmation-pilots.json.gz")["roster"]
    measure("confirmation-pilot", [z["observations"] for z in confirm.values()])
    fitting(
        "confirmation-fit",
        (v["clock"] for z in confirm.values() for row in z["plans"] for v in row.values()),
    )
    executions("confirmation", read(RAW / "confirmation/decisions.json.gz")["items"].values())
    measure("confirmation-census", read(RAW / "confirmation/census.json.gz")["items"].values())

    rep = read(RAW / "replication/pilots.json.gz")["data"]
    blocks = [v for item in rep.values() for v in item["blocks"]]
    measure("replication-pilot", [v["rows"] for v in blocks])
    fitting("replication-joint-fit", (v["clock"] for v in blocks))
    executions("replication", read(RAW / "replication/decisions.json.gz")["data"].values())
    measure("replication-census", read(RAW / "replication/census.json.gz")["data"].values())
    return table


def main():
    rows = tabulate()
    atomic(RESULTS / "resources.csv", csv_bytes(rows))
    print(
        "CPU seconds",
        sum(r["controller_cpu_s"] + r["executor_cpu_s"] + r["combined_cpu_s"] for r in rows),
    )
    print("Serial replay days", sum(r["modeled_serial_s"] for r in rows) / 86400)


if __name__ == "__main__":
    main()
