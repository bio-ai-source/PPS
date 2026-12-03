"""Supplementary figure: collection schedules of single-cell time-course series in GEO.

    python plot_survey.py      (reads results/series.csv and results/summary.csv)
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402

CLASSES = [("equal", "Equally spaced", fs.SLATE), ("lattice", "Common lattice", fs.VERMILLION),
           ("geometric", "Geometric", fs.GREEN), ("irregular", "Irregular", fs.BLUE)]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def main():
    fs.apply()
    rows = list(csv.DictReader((HERE / "results" / "series.csv").open(encoding="utf-8")))
    n = len(rows)
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 52 * fs.MM))
    axes = [fs.place(fig, 14 + 58 * i, 9, 44, 32) for i in range(3)]

    # a: number of distinct collection times
    counts = Counter(min(int(r["n_times"]), 12) for r in rows)
    xs = np.arange(3, 13)
    axes[0].bar(xs, [counts.get(x, 0) for x in xs], color=fs.SLATE, width=.75)
    axes[0].set_xticks(xs, [str(x) if x < 12 else "≥12" for x in xs])
    axes[0].set_xlabel("Distinct collection times")
    axes[0].set_ylabel("Series")
    fs.panel(axes[0], "a", f"Collection times ({n} series)", dx=-28)

    # b: schedule classes with Wilson intervals
    ax = axes[1]
    for j, (key, label, color) in enumerate(CLASSES):
        k = sum(r["schedule_class"] == key for r in rows)
        lo, hi = wilson(k, n)
        ax.barh(j, 100 * k / n, color=color, height=.62, alpha=.9)
        ax.errorbar(100 * k / n, j, xerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], color=fs.INK,
                    lw=.7, capsize=1.8)
        ax.text(100 * hi + 1.5, j, f"{k}", va="center", fontsize=fs.SMALL_SIZE)
    ax.set_yticks(range(len(CLASSES)), [c[1] for c in CLASSES])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of series (%), Wilson 95% interval")
    fs.panel(ax, "b", "Schedule class", dx=-52)

    # c: lattice gaps of equal and lattice schedules
    ax = axes[2]
    gaps = np.array([float(r["step_h"]) for r in rows if r["schedule_class"] in ("equal", "lattice")])
    bins = np.logspace(np.log10(0.08), np.log10(2e3), 23)
    ax.hist(gaps, bins=bins, color=fs.VERMILLION, alpha=.85)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    for line, label, ha in ((6, "6 h: alias 30°/h", "right"), (24, "24 h: 7.5°/h", "left")):
        ax.axvline(line, color=fs.INK, lw=.7, ls=(0, (2, 1.5)))
        ax.text(line * (0.88 if ha == "right" else 1.12), top * 1.18, label, fontsize=fs.SMALL_SIZE - .3,
                va="top", ha=ha)
    ax.set_xlabel("Common gap g (hours)")
    ax.set_ylabel("Equal or lattice series")
    fs.panel(ax, "c", "Common gap; half-turn alias at 180/g °/h", dx=-28)
    fs.save(fig, HERE / "fig-survey.pdf", "Collection schedules in single-cell time courses")
    fig.savefig(HERE / "fig-survey.png", dpi=200)


if __name__ == "__main__":
    main()
