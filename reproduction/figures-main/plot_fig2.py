"""Fig. 2 (what the covariance axis reports).

Recomposes the panels drawn by rpe1-biology/figures.py, which reads the tables in
rpe1-biology/results and the label arrays.

    python figures-main/plot_fig2.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-biology"))
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402
import figures as bio  # noqa: E402
from common import load_groups  # noqa: E402


def fig2(groups):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 118 * fs.MM))
    a = fs.place(fig, 13, 9, 43, 40)
    b = fs.place(fig, 76, 9, 42, 40)
    c = fs.place(fig, 135, 9, 42, 40)
    d1 = fs.place(fig, 21, 67, 48, 24)
    d2 = fs.place(fig, 21, 93, 48, 15)
    e = fs.place(fig, 85, 67, 39, 41)
    f = fs.place(fig, 139, 67, 38, 41)

    bio.panel_plane(a, groups)
    bio.panel_alignment(b)
    bio.panel_g1(c)
    bio.panel_drug(d1, d2)

    fs.style_grid(e, axis="y")
    markers = bio.rows("track-markers.csv")
    medians = {}
    for g, colour, label in (("0303", bio.CONTROL, "Untreated (0303)"), ("drug", bio.DRUG, "Palbociclib")):
        v = bio.num(r["cycle"] for r in markers if r["group"] == g)
        medians[g] = float(np.median(v))
        e.hist(v, bins=np.arange(5, 60, 2), density=True, histtype="stepfilled",
               color=colour, alpha=0.20, lw=0, zorder=2)
        e.hist(v, bins=np.arange(5, 60, 2), density=True, histtype="step",
               color=colour, lw=1.25, label=label, zorder=3)
        e.axvline(medians[g], color=colour, lw=0.85, ls=(0, (2.5, 1.5)), zorder=4)
    e.annotate(f"{medians['0303']:.1f} h", (medians["0303"], 0.132), xytext=(-3, 0),
               textcoords="offset points", fontsize=6.2, fontweight="bold", color=bio.CONTROL, va="top", ha="right")
    e.annotate(f"{medians['drug']:.1f} h\n(1.91×)", (medians["drug"], 0.088), xytext=(3, 0),
               textcoords="offset points", fontsize=6.2, fontweight="bold", color=bio.DRUG, va="top")
    e.set_xlabel("Cycle duration (h)")
    e.set_ylabel("Density")
    e.set_ylim(0, 0.142)
    e.legend(fontsize=6.4, loc="upper right", handlelength=1.2, borderaxespad=0,
             frameon=True, framealpha=1, edgecolor="none")
    e.set_xlim(5, 60)

    fs.style_grid(f, axis="y")
    info = bio.rows("information-profiles.csv")
    for label, colour, name in (("0303 control", bio.CONTROL, "Untreated (0303)"), ("drug", bio.DRUG, "Palbociclib")):
        sel = [r for r in info if r["group"] == label]
        t = bio.num(r["window_time_h"] for r in sel) + 0.5
        q = bio.num(r["per_cell_information"] for r in sel)
        f.plot(t, q, color=colour, lw=1.35, label=name, zorder=3)
        if label == "drug":
            f.fill_between(t, 4e-4, q, color=colour, alpha=0.07, lw=0, zorder=1)
    f.annotate(">1,000×\ndecay", xy=(6.2, 1.2e-2), xytext=(4.4, 2.2e-2),
               fontsize=6.2, fontweight="bold", color=bio.DRUG, ha="center", va="center",
               arrowprops=dict(arrowstyle="-|>", color=bio.DRUG, lw=0.75, mutation_scale=5.5))
    f.set_yscale("log")
    f.set_ylim(4e-4, 300)
    f.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
    f.set_xlim(0.5, 6.5)
    f.set_xticks([1, 2, 3, 4, 5, 6])
    f.set_xlabel("Hours after division")
    f.set_ylabel("Angular information per cell")
    f.legend(loc="lower left", fontsize=6.4, handlelength=1.2)

    fs.panel(a, "a", "Untreated progression path", dx=-25)
    fs.panel(b, "b", "Axis follows progression", dx=-33)
    fs.panel(c, "c", "Longer G1 tracks slower rotation", dx=-26)
    fs.panel(d1, "d", "Slower axis rotation with palbociclib", dx=-48)
    fs.panel(e, "e", "Cycle duration", dx=-26)
    fs.panel(f, "f", "Angular information per cell", dx=-28)
    fs.save(fig, HERE / "fig2-axis-biology.pdf", "What the covariance axis reports")
    plt.close(fig)


if __name__ == "__main__":
    fig2(load_groups())
