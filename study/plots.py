"""Produce the paper's vector plots directly from experimental or enumerated data."""

from __future__ import annotations

import argparse
import csv
import json
import os
from io import BytesIO

from .common import RESULTS, ROOT, WORK, atomic

os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl"))
# Use the bundled fonts even on hosts where system font discovery is unavailable.
os.environ["MPL_IGNORE_SYSTEM_FONTS"] = "1"
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seedstep.solver import Law, program, stage, threshold

from .theory import branches, crossing, evaluate

INK = "#1c3346"
SEA = "#006e70"
RUST = "#aa4427"
GRAY = "#536877"
GRID = "#d8e0e3"
OUT = ROOT / "paper" / "figures"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 9.6,
        "axes.titlepad": 9,
        "axes.axisbelow": True,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8.1,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.55,
    }
)


def frame():
    fig, axes = plt.subplots(1, 2, figsize=(6.44, 2.45))
    fig.subplots_adjust(left=0.089, right=0.976, bottom=0.205, top=0.832, wspace=0.34)
    for ax in axes:
        ax.grid(axis="y")
    return fig, axes


def render(fig, path, **options):
    """Only publish complete images, even when a rerun is interrupted."""
    data = BytesIO()
    fmt = path.suffix[1:]
    fig.savefig(data, format=fmt, **options)
    blob = data.getvalue()
    if not blob.startswith({"pdf": b"%PDF-", "png": b"\x89PNG"}[fmt]):
        raise ValueError("invalid render")
    if not path.exists() or path.read_bytes() != blob:
        atomic(path, blob)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    render(
        fig,
        OUT / f"{name}.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None},
    )
    render(fig, WORK / f"{name}.png", dpi=175)
    if name == "frontier":
        render(fig, ROOT / "docs/decision-value.png", dpi=225, facecolor="white")
    plt.close(fig)


def price():
    t = 0.65
    q = Law((0.5, 0.5), ((0.04, 0.02, 0.94), (0.14, 0.02, 0.84)))
    full = stage(q, t, 0.0)
    cut = min(threshold(row, full.stake, t) for row in q.conditional)
    horizons = np.arange(2, 19)
    values, _ = program(q, t, 1, 1, 18)
    fig, (a, b) = frame()
    a.set_title("a   When to pay for the endpoint")
    x = np.linspace(0, 0.205, 151)
    y = np.asarray([stage(q, t, h).probability for h in x])
    a.axvspan(0, cut, color=GRID, alpha=0.48, lw=0)
    a.plot(x, y[:, 0], color=SEA, lw=2, label="94% wins in bin")
    a.plot(x, y[:, 1], color=RUST, lw=1.6, ls="--", label="84% wins in bin")
    a.set(
        xlim=(0, 0.207),
        ylim=(0, 1.07),
        xlabel="Opportunity price (nats)",
        ylabel="Extension probability",
    )
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0", ".05", ".10", ".15", ".20"])
    a.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.02))
    a.text(cut / 2, 0.85, "Always extend", ha="center", color=INK, fontsize=8.1)
    b.set_title("b   Value of having a spare screen")
    gain = np.array(values)[horizons] - (horizons // 2) * full.growth
    b.vlines(horizons, 0, gain, color=SEA, lw=1.2)
    odd = horizons % 2 == 1
    b.scatter(horizons[odd], gain[odd], s=19, color=SEA, zorder=4, label="Spare screen")
    b.scatter(
        horizons[~odd],
        np.zeros(sum(~odd)),
        marker="s",
        s=12,
        color=INK,
        zorder=5,
        label="Whole pairs",
    )
    b.set(
        xlim=(1.4, 18.5),
        ylim=(-0.001, 0.026),
        xlabel="Budget in equal-cost steps",
        ylabel="Gain over full pairs (nats)",
    )
    b.set_yticks(
        [0, 0.005, 0.01, 0.015, 0.02, 0.025], ["0", ".005", ".010", ".015", ".020", ".025"]
    )
    b.set_xticks([2, 5, 8, 11, 14, 17])
    b.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.02))
    save(fig, "price")


def power_curve(law, target, policies, levels):
    """All crossing probabilities from one pruned traversal (equal unit costs)."""
    bmax = len(policies) - 1
    top = [1.0] * (bmax + 1)
    options = [()] * (bmax + 1)
    for b in range(2, bmax + 1):
        options[b] = list(branches(law, target, policies[b]))
        top[b] = max(1.0, max(f * top[b - 1 - pay] for _, f, pay in options[b]))
    mass = np.zeros(len(levels) + 1)

    def visit(b, wealth, peak, prob):
        if b < 2 or wealth * top[b] < max(peak, levels[0]) * (1 - 1e-12) or peak >= levels[-1]:
            if peak >= levels[0]:
                mass[np.searchsorted(levels, peak, side="right")] += prob
            return
        for p, f, paid in options[b]:
            visit(b - 1 - paid, wealth * f, max(peak, wealth * f), prob * p)

    visit(bmax, 1.0, 1.0, 1.0)
    return np.cumsum(mass[:0:-1])[::-1]


def limits():
    fig, (a, b) = frame()
    t = 0.65
    a.set_title("a   Swapping the early signal")
    q = Law((0.5, 0.5), ((0.01, 0.01, 0.98), (0.4, 0.01, 0.59)))
    values, plans = program(q, t, 1, 1, 3)
    x = np.linspace(0, 1, 101)
    vals = []
    for f in x:
        rows = tuple(
            tuple((1 - f) * u + f * v for u, v in zip(row, opp))
            for row, opp in zip(q.conditional, q.conditional[::-1])
        )
        vals.append(evaluate(Law(q.mass, rows), t, plans, 1, 1))
    a.axhline(0, color=GRAY, lw=0.7)
    a.plot(x, vals, color=SEA, lw=1.8, label="Selective")
    a.axhline(values[2], color=RUST, ls="--", lw=1.6, label="Full pairs")
    a.set(
        xlim=(0, 1),
        ylim=(-0.036, 0.065),
        xlabel="Chance of swapping the bins",
        ylabel="Expected log wealth (nats)",
    )
    a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    a.set_yticks([-0.02, 0, 0.02, 0.04, 0.06], ["−.02", "0", ".02", ".04", ".06"])
    a.legend(loc="lower left", bbox_to_anchor=(-0.04, -0.02))
    b.set_title("b   Evidence versus crossing")
    law = Law((0.5, 0.5), ((0.05, 0.005, 0.945), (0.068, 0.005, 0.927)))
    _, policy = program(law, t, 1, 1, 21)
    full = [stage(law, t, 0.0)] * 22
    x = np.arange(3770, 4201) / 100
    for pol, j, col in [(policy, 0, SEA), (full, 1, RUST)]:
        y = power_curve(law, t, pol, x)
        assert abs(y[230] - crossing(law, t, pol, 1, 1, 40)) < 1e-10
        b.step(x, y, color=col, lw=1.65, ls="--" if j else "-", where="post")
        b.scatter([40], [crossing(law, t, pol, 1, 1, 40)], s=19, color=col, zorder=5)
    b.axvline(40, color=GRAY, lw=0.9, ls=":", zorder=1)
    b.set(
        xlim=(37.7, 42),
        ylim=(-0.025, 0.6),
        xlabel="Evidence threshold",
        ylabel="Probability of crossing",
    )
    b.set_xticks([38, 39, 40, 41, 42])
    b.set_yticks([0, 0.2, 0.4, 0.6], ["0", "20%", "40%", "60%"])
    b.text(39.88, 0.283, "34.6%", ha="right", color=SEA, fontsize=8)
    b.text(39.88, 0.54, "51.6%", ha="right", color=RUST, fontsize=8)
    save(fig, "limits")


def frontier(report=None):
    """Exact formulas independent of the numerical search, plus a shift check."""
    if report is None:
        report = json.loads((RESULTS / "history.json").read_text())
    t, q, n = 0.35, 0.55, 4
    eta = np.linspace(0.006, t**n * (2 - t), 400)
    x = 100 * eta
    r = np.maximum(0, (eta / t**n - 1) / (1 - t))
    complete = np.minimum(q**n, eta * (q / t) ** n) + r * q ** (n - 1) * t * (1 - q)
    paired = np.minimum(q**n, eta * (q / t) ** n) + q**n * 4 * r * t * (1 - t) * (1 - q)
    spare = np.minimum(q**n, eta * (q / t) ** n) + q**n * r * (1 - t) * (1 - q) / (
        1 - (q * t) ** 0.5
    )
    fig, (a, b) = frame()
    fig.subplots_adjust(bottom=0.219, wspace=0.40, left=0.085, right=0.973)
    a.set_title("a   Gain over complete sampling")
    a.axvspan(0, 100 * t**n, color=GRID, alpha=0.5, lw=0)
    a.plot(x, 100 * (spare - complete), color=SEA, lw=2, label="Nine steps")
    a.plot(x, 100 * (paired - complete), color=RUST, lw=1.5, ls="--", label="Eight steps")
    a.scatter(x[-1], 100 * (spare[-1] - complete[-1]), s=19, color=SEA, zorder=3)
    a.scatter(x[-1], 100 * (paired[-1] - complete[-1]), s=19, color=RUST, zorder=3)
    a.set(
        xlim=(0.6, 2.55),
        ylim=(-0.13, 2.45),
        xlabel="Allowed false rejection (%)",
        ylabel="Power gain (percentage points)",
    )
    a.set_xticks([0.6, 1, 1.5, 2, 2.5])
    a.set_yticks([0, 0.5, 1, 1.5, 2])
    a.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.055))
    a.text(1.04, 0.32, "No gain", ha="center", fontsize=8, color=INK)
    curve = [row for row in report["shift"] if row["budget"] == 9]
    b.set_title("b   When checkpoints mislead")
    b.set(
        xlim=(-0.035, 1.025),
        ylim=(-0.6, 15.7),
        xlabel="Chance of reversing the screen",
        ylabel="Rejection probability (%)",
    )
    b.axhline(100 * complete[-1], color=RUST, ls="--", lw=1.4)
    b.plot(
        [d["flip_rate"] for d in curve],
        [100 * d["power"] for d in curve],
        marker="o",
        ms=4,
        color=SEA,
        lw=1.6,
    )
    b.text(0.98, 12.4, "Complete", color=RUST, ha="right", fontsize=8.25)
    b.text(0.48, 5.1, "Frozen policy", color=SEA, ha="left", fontsize=8.25)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    b.set_yticks([0, 5, 10, 15])
    save(fig, "frontier")


def outcomes():
    with (RESULTS / "paired.csv").open() as file:
        table = {
            (z["suite"], z["contrast"]): z for z in csv.DictReader(file) if z["metric"] == "correct"
        }
    labels = [
        ("fixed", "Fixed"),
        ("full", "Full sequential"),
        ("variance", "Variance"),
        ("stationary", "Stationary"),
        ("agent", "Lookahead"),
        ("challenge", "Challenger"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.44, 2.40), sharey=True)
    fig.subplots_adjust(left=0.187, right=0.968, top=0.817, bottom=0.248, wspace=0.15)
    for ax, suite, title in zip(axes, ("zoo", "live"), ("a   Atari games", "b   Live datasets")):
        ax.set_title(title)
        ax.axvline(0, color=INK, lw=0.85)
        ax.grid(axis="x")
        for y, (m, label) in enumerate(labels[::-1]):
            r = table[suite, "finite-" + m]
            center, lo, hi = [100 * float(r[k]) for k in ("difference", "lo", "hi")]
            color = SEA if center >= 0 else RUST
            ax.hlines(y, lo, hi, lw=1.4, color=color)
            ax.scatter(center, y, c=color, s=18, zorder=3, marker="o" if center >= 0 else "s")
        ax.set_xlim(-22, 24)
        ax.set_xticks([-20, -10, 0, 10, 20], ["−20", "−10", "0", "10", "20"])
        ax.set_yticks(range(len(labels)), [m[1] for m in labels[::-1]])
        ax.set_ylim(-0.55, len(labels) - 0.42)
    fig.text(
        0.57, 0.038, "Difference in correct resolution (percentage points)", ha="center", color=INK
    )
    save(fig, "paired")


def deadlines():
    """Joint success at each earlier prefix of the fixed deployment."""
    with (RESULTS / "deadlines.csv").open() as f:
        rows = list(csv.DictReader(f))
    panels = [
        ("synthetic", "a   Synthetic"),
        ("zoo", "b   Atari"),
        ("live", "c   Live"),
    ]
    controls = [
        ("finite", "Finite", SEA, "-", "o"),
        ("full", "Full sequential", RUST, "--", "s"),
        ("challenge", "Challenger", INK, "-.", "^"),
        ("fixed", "Fixed", GRAY, ":", "D"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.44, 2.66), sharey=True)
    fig.subplots_adjust(left=0.099, right=0.986, bottom=0.339, top=0.84, wspace=0.17)
    for ax, (suite, title) in zip(axes, panels, strict=True):
        ax.set_title(title)
        ax.grid(axis="y")
        ax.set_xlim(-2, 104)
        ax.set_ylim(-2, 84)
        ax.set_xticks([0, 25, 50, 75, 100], fontsize=7.3, labels=["0", "25", "50", "75", "100"])
        ax.set_yticks([0, 20, 40, 60, 80])
        for i, (method, label, color, ls, marker) in enumerate(controls):
            rr = [r for r in rows if r["suite"] == suite and r["method"] == method]
            x = np.array([float(r["fraction"]) for r in rr])
            y = np.array([int(r["correct"]) / int(r["runs"]) for r in rr])
            if len(x) != 65 or np.any(np.diff(y) < 0):
                raise ValueError("incomplete decision curve")
            ax.step(
                x * 100,
                y * 100,
                where="post",
                color=color,
                lw=1.55 if i == 0 else 1.26,
                label=label,
                ls=ls,
                marker=marker,
                ms=3.4,
                markevery=[64] if i == 3 else [16, 32, 48, 64],
                zorder=5 - i,
            )
    axes[0].set_ylabel("Correct resolution (%)")
    fig.text(0.54, 0.169, "Training budget used (%)", ha="center", color=INK)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.008),
        columnspacing=1.35,
    )
    render(fig, ROOT / "docs/deadlines.png", dpi=228, facecolor="white")
    save(fig, "deadlines")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("theory", "study", "all"))
    args = parser.parse_args()
    if args.panel in ("theory", "all"):
        price()
        limits()
    if args.panel in ("study", "all"):
        frontier()
        outcomes()
        deadlines()
