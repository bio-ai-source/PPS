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
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-biology"))
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402
import figures as bio  # noqa: E402  (rpe1-biology/figures.py)
from common import load_groups  # noqa: E402


def fig2(groups):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 116 * fs.MM))
    a = fs.place(fig, 13, 8, 42, 40)
    b = fs.place(fig, 77, 8, 40, 40)
    c = fs.place(fig, 136, 8, 41, 40)
    d1 = fs.place(fig, 22, 66, 46, 24)
    d2 = fs.place(fig, 22, 92, 46, 15)
    e = fs.place(fig, 90, 66, 38, 41)
    f = fs.place(fig, 145, 66, 33, 41)
    bio.panel_plane(a, groups)
    bio.panel_alignment(b)
    bio.panel_g1(c)
    bio.panel_drug(d1, d2)
    markers = bio.rows("track-markers.csv")
    for g, colour, label in (("0303", bio.CONTROL, "Untreated (0303)"), ("drug", bio.DRUG, "Palbociclib")):
        v = bio.num(r["cycle"] for r in markers if r["group"] == g)
        e.hist(v, bins=np.arange(5, 60, 2), density=True, histtype="step", color=colour, lw=1.0, label=label)
    e.set_xlabel("Cycle duration (h)")
    e.set_ylabel("Density")
    e.legend(fontsize=fs.SMALL_SIZE - .4, loc="upper right")
    info = bio.rows("information-profiles.csv")
    for label, colour, name in (("0303 control", bio.CONTROL, "untreated"), ("drug", bio.DRUG, "treated")):
        sel = [r for r in info if r["group"] == label]
        t = bio.num(r["window_time_h"] for r in sel) + 0.5
        q = bio.num(r["per_cell_information"] for r in sel)
        f.plot(t, q, color=colour, lw=1.0, label=name)
    f.set_yscale("log")
    f.set_ylim(5e-3, 100)
    f.set_xlim(0.5, 6.5)
    f.set_xticks([1, 2, 3, 4, 5, 6])
    f.set_xlabel("Hours after division")
    f.set_ylabel("Angular information per cell")
    f.legend(loc="lower left", fontsize=fs.SMALL_SIZE - .4, handlelength=1.2)
    fs.panel(a, "a", "Untreated progression path", dx=-25)
    fs.panel(b, "b", "Axis follows progression", dx=-33)
    fs.panel(c, "c", "Longer G1, slower turn", dx=-26)
    fs.panel(d1, "d", "Slower axis rotation with palbociclib", dx=-50)
    fs.panel(e, "e", "Cycle duration", dx=-28)
    fs.panel(f, "f", "Information per cell", dx=-30)
    fs.save(fig, HERE / "fig2-axis-biology.pdf", "What the covariance axis reports")
    fig.savefig(HERE / "fig2-axis-biology.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig2(load_groups())
