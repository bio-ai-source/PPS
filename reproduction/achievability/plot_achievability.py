"""Figure: what can be achieved against a rival pi away, compared with the bounds.

a  exclusion of the rival against the closest-law KL divergence, 88 schedules
b  exclusion against cells per visit for the nonuniform schedule (0, 0.29, 0.73)
c  cells per visit needed for 80% exclusion, both named schedules, by procedure

    python plot_achievability.py   (reads results/*.csv; writes fig-achievability.pdf/.png)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import common as cm

sys.path.insert(0, str(cm.PAPER))
import figstyle as fs

STYLE = {  # colour, marker, filled, line pattern, legend label
    "cap": (fs.MUTED, None, True, "-", "Universal lower bound (Theorem 2)"),
    "np": (fs.SLATE, "s", False, (0, (1.2, 1.4)), "Bound: test between the closest laws"),
    "maximin": (fs.GREEN, "D", False, (0, (4, 1.6)), "Best test of a specified rival (maximin)"),
    "plr": (fs.BLUE, "o", True, "-", "Calibrated profile-likelihood set"),
    "gated": (fs.VERMILLION, "^", True, (0, (5, 1.5, 1.2, 1.5)), "Projection set (branch-complete)"),
}
ORDER = ("cap", "np", "maximin", "plr", "gated")


def number(x):
    x = float(x)
    if x >= 1e6:
        return f"{x / 1e6:.2f} M"
    if x >= 1e4:
        return f"{x / 1e3:.0f} k"
    return f"{x:,.0f}"


def main():
    rows = cm.read_rows(cm.RESULTS / "gap-decomposition.csv")
    curves = cm.read_rows(cm.RESULTS / "cell-count-curves.csv")
    counts = cm.read_rows(cm.RESULTS / "cell-counts.csv")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 66 * fs.MM))
    a = fs.place(fig, 12.0, 8.0, 46.0, 40.0)
    b = fs.place(fig, 72.0, 8.0, 46.0, 40.0)
    c = fs.place(fig, 140.0, 8.0, 37.0, 40.0)

    kl = np.array([float(r["KL"]) for r in rows])
    grid = np.logspace(-2.4, 2.6, 400)
    a.plot(grid, 100 * cm.tv_cap(2 * grid), color=STYLE["cap"][0], lw=1.4, zorder=1)
    series = {"maximin": "maximin", "gated": "gated_joint", "plr": "plr_joint", "np": "neyman_pearson"}
    for key, column in series.items():
        colour, marker, filled, _, _ = STYLE[key]
        y = 100 * np.array([float(r[column]) for r in rows])
        if key == "np":   # drawn last as small dots: it nearly coincides with the maximin test
            a.plot(kl, y, ls="none", marker=".", ms=2.2, color=colour, zorder=5)
            continue
        a.plot(kl, y, ls="none", marker=marker, ms=3.4 if key == "maximin" else 2.9,
               mfc=colour if filled else "white", mec="white" if filled else colour,
               mew=.35 if filled else .7, color=colour, zorder=3 if key == "plr" else 2, alpha=.95)
    a.set(xscale="log", xlim=(4e-3, 4e2), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
          xlabel="Divergence between closest laws (nats)", ylabel="Target achieved (%)")
    a.set_xticks([1e-2, 1e-1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.minorticks_off()
    fs.panel(a, "a", "88 three-visit schedules", dx=-27)

    label = "Nonuniform"
    for key in ORDER:
        colour, marker, filled, pattern, _ = STYLE[key]
        sel = sorted((r for r in curves if r["schedule"] == label and r["procedure"] == key),
                     key=lambda r: int(r["cells_per_visit"]))
        x = np.array([int(r["cells_per_visit"]) for r in sel])
        y = 100 * np.array([float(r["exclusion"]) for r in sel])
        b.plot(x, y, ls=pattern, color=colour, lw=1.2 if key != "cap" else 1.4, zorder=2)
    b.axhline(80, color=fs.FAINT, lw=.6, ls=(0, (1, 1.5)), zorder=0)
    for key in ORDER:
        hit = next((r for r in counts if r["schedule"] == label and r["procedure"] == key
                    and r["event"] == "exclusion" and float(r["target_power"]) == .8), None)
        if hit and hit["cells_per_visit"] not in ("", "nan"):
            colour, marker, filled, _, _ = STYLE[key]
            b.plot(float(hit["cells_per_visit"]), 80, marker=marker or "|", ms=4.2,
                   mfc=colour if filled else "white", mec=colour if not filled else "white",
                   mew=.8 if not filled else .4, color=colour, ls="none", zorder=4, clip_on=False)
    b.set(xscale="log", xlim=(55, 9000), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
          xlabel="Cells per visit", ylabel="Rival excluded (%)")
    b.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
    b.minorticks_off()
    fs.panel(b, "b", "Schedule (0, 0.29, 0.73)", dx=-27)

    labels = {"Nonuniform": "(0, 0.29, 0.73)", "Near alias": "(0, 1, 1.01)"}
    ypos = {key: i for i, key in enumerate(reversed(ORDER))}
    offsets = {"Nonuniform": .17, "Near alias": -.17}
    for schedule, offset in offsets.items():
        for key in ORDER:
            hit = next((r for r in counts if r["schedule"] == schedule and r["procedure"] == key
                        and r["event"] == "exclusion" and float(r["target_power"]) == .8), None)
            if hit is None or hit["cells_per_visit"] in ("", "nan"):
                continue
            colour, marker, filled, _, _ = STYLE[key]
            x = float(hit["cells_per_visit"])
            y = ypos[key] + offset
            if hit["bootstrap_low"] not in ("", "nan"):
                c.plot([float(hit["bootstrap_low"]), float(hit["bootstrap_high"])], [y, y],
                       color=colour, lw=.9, zorder=2)
            c.plot(x, y, marker=("o" if schedule == "Nonuniform" else "s"), ms=3.6,
                   mfc=colour if schedule == "Nonuniform" else "white", mec=colour, mew=.8,
                   ls="none", zorder=3)
            c.annotate(number(x), (x, y), xytext=(4, 0), textcoords="offset points",
                       fontsize=fs.SMALL_SIZE - .3, va="center", ha="left", color=fs.INK)
    c.set(xscale="log", xlim=(60, 3e10), ylim=(-.6, len(ORDER) - .4),
          xlabel="Cells per visit for 80% exclusion")
    c.set_yticks(range(len(ORDER)), ["Theorem 2 bound", "Closest-law test", "Maximin test",
                                     "Profile-likelihood set", "Projection set"][::-1])
    c.set_xticks([1e2, 1e4, 1e6, 1e8], ["10²", "10⁴", "10⁶", "10⁸"])
    c.minorticks_off()
    fs.panel(c, "c", "Cells needed for 80%", dx=-58)

    handles = [Line2D([], [], color=STYLE[k][0], ls=STYLE[k][3], marker=STYLE[k][1], ms=3.2,
                      mfc=STYLE[k][0] if STYLE[k][2] else "white", mec=STYLE[k][0] if not STYLE[k][2] else "white",
                      mew=.7, lw=1.2, label=STYLE[k][4]) for k in ORDER]
    handles += [Line2D([], [], marker="o", ls="none", color=fs.INK, ms=3.6,
                       label=f"c: schedule {labels['Nonuniform']}"),
                Line2D([], [], marker="s", ls="none", mfc="white", mec=fs.INK, ms=3.6, mew=.8,
                       label=f"c: schedule {labels['Near alias']}")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .0), ncols=4,
               columnspacing=1.4, handlelength=2.6)
    for suffix in ("pdf", "png"):
        target = cm.HERE / f"fig-achievability.{suffix}"
        if suffix == "pdf":
            fs.save(fig, target, "Achievable rival exclusion")
        else:
            fig.savefig(target, dpi=200)
    plt.close(fig)
    print("wrote fig-achievability.pdf and .png")


if __name__ == "__main__":
    main()
