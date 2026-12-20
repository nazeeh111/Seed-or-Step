"""Generate the paper's main comparisons directly from the checked score files."""

import csv
import json

from .common import RESULTS, ROOT, atomic

PAPER = ROOT / "paper"
METHODS = (
    ("fixed", "Fixed"),
    ("group", "Group sequential"),
    ("full", "Full sequential"),
    ("mixture", "Mixture"),
    ("race", "Threshold race"),
    ("constant", "Constant"),
    ("variance", "Variance"),
    ("rollout", "One-step price"),
    ("stationary", "Stationary"),
    ("last", "Last full"),
    ("agent", "Lookahead"),
    ("challenge", "Challenger"),
    ("finite", "Finite"),
    ("matched", "Matched full"),
    ("full_end", "Full at cap"),
    ("finite_end", "Finite at cap"),
    ("finite_split", "Separate caps"),
    ("finite_block", "Blocked"),
)


def read(name):
    with (RESULTS / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def publish(name, title, align, head, rows, small="footnotesize", sep=3.7):
    body = "\n".join(rows)
    table = (
        "\\begin{table}[tb]\n\\centering\n"
        f"\\caption{{{title}}}\n\\label{{tab:{name}}}\n\\{small}\n"
        f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
        f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )
    atomic(PAPER / (name + ".tex"), table.encode())


def line(parts):
    return " & ".join(parts) + r" \\"


def replication_intervals():
    """Avoid double rounding when reversing an interval or converting to points."""
    panels = json.loads((RESULTS / "replication.json").read_text())["new_pilots_fresh"]
    if [p["n"] for p in panels] != [9, 4]:
        raise ValueError("changed boundary order")

    def fmt(val):
        return f"{val * 100:.3f}".replace("-0.", "-.").removeprefix("0")

    def est(i, key, reverse=False):
        pair = panels[i]["paired"]["learned-" + key]["power"]
        mean, lo, hi = (pair[v] for v in ("mean", "lo", "hi"))
        if reverse:
            mean, lo, hi = -mean, -hi, -lo
        return f"{fmt(mean)}$ ($[{fmt(lo)},{fmt(hi)}]$)"

    upper, lower = (fmt(p["paired"]["learned-fast"]["power"]["mean"]) for p in panels)
    # The sign of each contrast is explicit to keep future measurements interpretable.
    text = (
        f"Learned minus fast completion was ${upper}$ and ${lower}$ points at the two boundaries. "
        f"Fixed nonwin minus learned was ${est(0, 'nonwin', True)} and ${est(1, 'nonwin', True)} points. "
        f"Learned minus the complete mixture was ${est(0, 'mixture')} and ${est(1, 'mixture')} points.\n"
    )
    atomic(PAPER / "replication-pairs.tex", text.encode())


def main():
    replication_intervals()
    items = read("summary")
    data = {(r["suite"], r["method"]): r for r in items}
    if len(data) != 54:
        raise ValueError("missing primary arm")
    rows, bills = [], []
    for code, title in METHODS:
        if code in ("constant", "agent", "finite", "matched"):
            rows.append(r"\midrule")
        name = r"\textbf{Finite}" if code == "finite" else title
        record = [name]
        for suite, cap in (("synthetic", 1024), ("zoo", 1024), ("live", 512)):
            r = data[suite, code]
            record.extend(
                [
                    r["correct_count"],
                    r["false_count"],
                    f"{100 * float(r['coverage']):.1f}",
                    f"{100 * float(r['charged']) / cap:.1f}",
                ]
            )
        rows.append(line(record))
        a, b = data["zoo", code], data["live", code]
        if code in ("constant", "agent", "finite", "matched"):
            bills.append(r"\midrule")
        bills.append(
            line(
                [
                    name,
                    f"{float(a['device']) / 86400:.1f}",
                    f"{1000 * float(a['controller_cpu']):.2f}",
                    f"{float(a['starts']):.1f}",
                    f"{float(a['extends']):.1f}",
                    f"{1000 * float(b['device']):.1f}",
                    f"{1000 * float(b['controller_cpu']):.2f}",
                    f"{float(b['elapsed']):.2f}",
                    f"{1000 * float(b['fast_path']):.1f}",
                ]
            )
        )
    publish(
        "primary-table",
        r"Primary results. $R$ counts complete correct answers. $F$ counts questions with any false claim. $C$ is the percentage with joint coverage at all relevant looks. $W$ is mean work as a percentage of the cap, charging the full budget for any failed question. All attempts are retained. Repeated Atari streams are counted here but clustered for intervals.",
        "l" + "r" * 12,
        r"""& \multicolumn{4}{c}{Synthetic (960)} & \multicolumn{4}{c}{Atari (684)} & \multicolumn{4}{c}{Live (24)}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}
Design & $R$ & $F$ & $C$ & $W$ & $R$ & $F$ & $C$ & $W$ & $R$ & $F$ & $C$ & $W$ \\""",
        rows,
        sep=3.0,
    )
    publish(
        "cost-table",
        r"Per-question resources including unsuccessful attempts. Atari days model serial device occupancy. Plan is controller CPU in milliseconds. Start and paid count pairs. The live columns show training CPU in milliseconds, controller CPU in milliseconds, elapsed seconds and total CPU in milliseconds allowing eligible controls to run directly. Measured wall times include machine contention.",
        "lrrrrrrrr",
        r"""& \multicolumn{4}{c}{Replay} & \multicolumn{4}{c}{Live training}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Design & Days & Plan & Start & Paid & Train & Plan & Elapsed & Direct \\""",
        bills,
        sep=4.4,
    )


if __name__ == "__main__":
    main()
