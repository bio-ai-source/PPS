"""Fig. 9: a practical guide to choosing visit times and cell numbers.

Panel b converts the divergence per cell at the hardest rival into cells per visit using the
divergences at 80% exclusion or joint retention and exclusion at the 5% level, read from achievability/results
(88 schedules): the universal lower bound, the most powerful test between the closest
laws, the calibrated profile-likelihood set and the branch-complete projection set.

    python figures-main/plot_fig9_guide.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

# Divergence (nats) for each curve at its 80% endpoint and the 5% level
# (achievability/results; 88 three-visit schedules, interpolated; Supplementary Note 2).
NEEDED = [("Universal lower bound (Theorem 2)", 1.65, fs.MUTED, (0, (1.2, 1.5))),
          ("Closest-law Neyman–Pearson oracle for a specified rival", 3.11, fs.INK, (0, (4, 2))),
          ("Calibrated profile-likelihood set (joint endpoint)", 5.08, fs.BLUE, "-"),
          ("Projection set (joint endpoint)", 9.68, fs.VERMILLION, (0, (5, 1.5, 1.2, 1.5)))]
STEPS = [("1  Range", "admissible rate interval (e.g. ±90°/h)\nand rival rates of interest"),
         ("2  Inputs", "signal (axis or mean), information over time,\ncurvature: history, fixed snapshots or pilot"),
         ("3  Check", "exact aliases, an unambiguous short pair\nand separation from the hardest rival"),
         ("4  Design", "visit times and cell shares matched to loss:\nlarge errors, MSE or a named rival"),
         ("5  Budget", "cells per visit from per-cell separation (b);\nintervals calibrated across experiments"),
         ("6  Analyse", "calibrated branch-complete rate set;\nwiden arcs by the declared tolerance")]


def flowchart(cv):
    x0, w, h, gap = 4.0, 74.0, 8.4, 2.4
    for i, (title, body) in enumerate(STEPS):
        y = 11 + i * (h + gap)
        patch = FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                               facecolor=fs.WASH if i % 2 == 0 else "white", edgecolor=fs.FAINT, lw=.6)
        cv.add_patch(patch)
        cv.text(x0 + 2, y + h / 2, title, fontsize=fs.BASE_SIZE, fontweight="bold", va="center",
                color=fs.BLUE if i in (2, 3, 4) else fs.INK)
        cv.text(x0 + 17, y + h / 2, body, fontsize=fs.SMALL_SIZE - .3, va="center", color=fs.INK,
                linespacing=1.15)
        if i < len(STEPS) - 1:
            cv.add_patch(FancyArrowPatch((x0 + 8, y + h), (x0 + 8, y + h + gap), arrowstyle="-|>",
                                         mutation_scale=5, color=fs.MUTED, lw=.6))
    cv.text(x0 + w, 9.0, "ppsdesign check · design · cells", fontsize=fs.SMALL_SIZE - .4, ha="right",
            color=fs.MUTED, family="monospace")


def nomogram(ax, rows):
    per_cell = np.logspace(-4, 1, 200)
    for label, needed, color, ls in NEEDED:
        cells = needed / per_cell
        display_name = {1.65: "Universal lower bound", 3.11: "Oracle, one rival (3.11 nats)",
                        5.08: "Profile likelihood, joint event", 9.68: "Projection, joint event"}[needed]
        ax.loglog(per_cell, cells, color=color, ls=ls, lw=1.2, label=display_name)
        for x, y in zip(per_cell[::20], cells[::20]):
            rows.append(dict(panel="b", procedure=label, kl_needed_nats=needed,
                             kl_per_cell_nats=x, cells_per_visit=y))
    sys.path.insert(0, str(PAPER.parent / "src"))
    import ppsdesign as pd
    profile = list(csv.DictReader((PAPER.parent / "examples" / "rpe1-pilot-anisotropy.csv").open()))
    model = pd.table_anisotropy([float(r["time"]) for r in profile], [float(r["anisotropy"]) for r in profile])
    times = np.array([0.0, 1.5, 6.0])
    q = pd.angular_information(np.ones(3), model(times))
    rpe1 = float(pd.closest_kl(np.deg2rad([60.0]), times, q)[0])
    rows.append(dict(panel="b", procedure="example RPE1 (0, 1.5, 6) h, rival 60 deg/h",
                     kl_needed_nats="", kl_per_cell_nats=rpe1, cells_per_visit=""))
    benchmark_file = PAPER / "design-benchmark-v2" / "results" / "selected-schedules.csv"
    with benchmark_file.open(newline="", encoding="utf-8") as stream:
        benchmark, = (row for row in csv.DictReader(stream)
                      if row["rule"] == "PPS" and row["cells_per_visit"] == "1600")
    benchmark_kl = float(benchmark["min_remote_psi"]) / (2 * int(benchmark["cells_per_visit"]))
    rows.append(dict(panel="b", procedure="Four-visit targeted PPS example, minimum on remote band (0, 8/24, 12/24, 1)",
                     kl_needed_nats="", kl_per_cell_nats=benchmark_kl, cells_per_visit=""))
    examples = [("RPE1, visit at a quarter\nturn, rival 60°/h", rpe1),
                ("benchmark, targeted PPS,\nhardest rival", benchmark_kl)]
    for text, x in examples:
        ax.vlines(x, .3, 3e2, color=fs.FAINT, lw=.6, zorder=0)
        ax.text(x / 1.35, .38, text, fontsize=fs.SMALL_SIZE - .7, color=fs.MUTED, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    ax.set_xlim(1e-4, 10)
    ax.set_ylim(.3, 1e5)
    ax.set_xlabel("Divergence from the hardest rival per cell and visit (nats)")
    ax.set_ylabel("Cells per visit for 80% target probability")
    ax.legend(loc="upper right", fontsize=fs.SMALL_SIZE - .5, handlelength=2.4)


def rules(cv):
    x0, y0 = 104, 70
    cv.text(x0, y0, "Three practical design principles", fontsize=fs.TITLE_SIZE, va="baseline")
    entries = [
        ("Keep one short pair early", [0, .7, 6],
         "unambiguous across the full rate domain,\nplaced where elongation is largest"),
        ("Guard named rivals with a quarter turn", [0, 1.5, 6],
         "angular-departure threshold: 22.5°\nagainst rivals 60°/h away"),
        ("Follow the information", [0, .85, 1.0],
         "angular information is highest early\nin the treated RPE1 cohort"),
    ]
    for i, (title, times, note) in enumerate(entries):
        y = y0 + 6 + i * 9.6
        cv.text(x0, y, title, fontsize=fs.SMALL_SIZE, fontweight="bold", va="center")
        left, width = x0 + 1, 26
        cv.plot([left, left + width], [y + 3.8, y + 3.8], color=fs.FAINT, lw=3, solid_capstyle="butt")
        for t in times:
            cv.plot(left + width * t / 6, y + 3.8, marker="o", ms=3.2, color=fs.BLUE)
        cv.text(left + width + 3, y + 3.8, note, fontsize=fs.SMALL_SIZE - .6, va="center", color=fs.MUTED,
                linespacing=1.1)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 102 * fs.MM))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set_xlim(0, 180)
    cv.set_ylim(102, 0)
    cv.axis("off")
    cv.text(2, 5.5, "a", fontsize=fs.LABEL_SIZE, fontweight="bold", va="baseline")
    cv.text(6.5, 5.5, "From question to experiment", fontsize=fs.TITLE_SIZE, va="baseline")
    flowchart(cv)
    ax = fs.place(fig, 112, 10, 64, 44)
    rows = []
    nomogram(ax, rows)
    fs.panel(ax, "b", "Required cells per visit", dx=-34)
    cv.text(98, 70, "c", fontsize=fs.LABEL_SIZE, fontweight="bold", va="baseline")
    rules(cv)
    fs.save(fig, HERE / "fig9-guide.pdf", "Planning destructive snapshot experiments")
    fig.savefig(HERE / "fig9-guide.png", dpi=220)
    with (HERE / "fig9-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
