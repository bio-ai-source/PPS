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

STYLE = {
    "cap": (fs.MUTED, None, True, "-", "Bound for any valid set (Theorem 2)"),
    "np": (fs.SLATE, "s", False, (0, (1.4, 1.4)), "Known-phase test (Neyman–Pearson)"),
    "maximin": (fs.GREEN, "D", False, (0, (4, 1.6)), "Phase-invariant test (maximin)"),
    "plr": (fs.BLUE, "o", True, "-", "Profile-likelihood set (calibrated)"),
    "gated": (fs.VERMILLION, "^", True, (0, (5, 1.5, 1.2, 1.5)), "Interval-projection set"),
}
SHORT = {"cap": "Bound (Thm. 2)", "np": "Known-phase test", "maximin": "Phase-invariant test",
         "plr": "Profile-likelihood set", "gated": "Interval projection"}
ORDER = ("cap", "np", "maximin", "plr", "gated")


def number(x):
    x = float(x)
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e4:
        return f"{x / 1e3:.0f}k"
    return f"{x:,.0f}"


def main():
    rows = cm.read_rows(cm.RESULTS / "gap-decomposition.csv")
    curves = cm.read_rows(cm.RESULTS / "cell-count-curves.csv")
    counts = cm.read_rows(cm.RESULTS / "cell-counts.csv")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 74 * fs.MM))
    a = fs.place(fig, 12.5, 8.5, 45.0, 44.0)
    b = fs.place(fig, 70.5, 8.5, 44.0, 44.0)
    c = fs.place(fig, 141.5, 8.5, 36.0, 44.0)

    # Panel a
    fs.style_grid(a, axis="y")
    kl = np.array([float(r["KL"]) for r in rows])
    grid = np.logspace(np.log10(4e-3), np.log10(4e2), 400)
    cap_y = 100 * cm.tv_cap(2 * grid)
    a.fill_between(grid, cap_y, 104, color=fs.WASH, lw=0, zorder=0)
    a.plot(grid, cap_y, color=STYLE["cap"][0], lw=1.55, zorder=2)
    a.text(0.06, 86, "Unattainable\n(Theorem 2)", fontsize=6.1, color=fs.MUTED, ha="left", va="top")
    series = {"maximin": "maximin", "gated": "gated_joint", "plr": "plr_joint", "np": "neyman_pearson"}
    for key, column in series.items():
        colour, marker, filled, _, _ = STYLE[key]
        y = 100 * np.array([float(r[column]) for r in rows])
        if key == "np":
            a.plot(kl, y, ls="none", marker=".", ms=2.4, color=colour, zorder=5)
            continue
        a.plot(kl, y, ls="none", marker=marker, ms=3.8 if key == "maximin" else 3.2,
               mfc=colour if filled else "white", mec="white" if filled else colour,
               mew=.4 if filled else .8, color=colour, zorder=3 if key == "plr" else 2, alpha=.95)
    a.set(xscale="log", xlim=(4e-3, 4e2), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
          xlabel="Closest-law KL divergence (nats)", ylabel="Endpoint attained (%)")
    a.set_xticks([1e-2, 1e-1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.minorticks_off()
    fs.panel(a, "a", "88 three-visit schedules", dx=-27)

    # Panel b
    fs.style_grid(b, axis="y")
    label = "Nonuniform"
    b.axhspan(80, 104, color=fs.WASH, alpha=.55, lw=0, zorder=0)
    b.axhline(80, color=fs.MUTED, lw=.7, ls=(0, (2, 1.5)), zorder=1)
    for key in ORDER:
        colour, marker, filled, pattern, _ = STYLE[key]
        sel = sorted((r for r in curves if r["schedule"] == label and r["procedure"] == key),
                     key=lambda r: int(r["cells_per_visit"]))
        x = np.array([int(r["cells_per_visit"]) for r in sel])
        y = 100 * np.array([float(r["exclusion"]) for r in sel])
        b.plot(x, y, ls=pattern, color=colour, lw=1.35 if key != "cap" else 1.5, zorder=2)
    for key in ORDER:
        hit = next((r for r in counts if r["schedule"] == label and r["procedure"] == key
                    and r["event"] == "exclusion" and float(r["target_power"]) == .8), None)
        if hit and hit["cells_per_visit"] not in ("", "nan"):
            colour, marker, filled, _, _ = STYLE[key]
            if marker is None:
                b.plot(float(hit["cells_per_visit"]), 80, marker="|", ms=5.5, mew=1.2, color=colour,
                       ls="none", zorder=4, clip_on=False)
                continue
            b.plot(float(hit["cells_per_visit"]), 80, marker=marker, ms=4.5,
                   mfc=colour if filled else "white", mec=colour if not filled else "white",
                   mew=.9 if not filled else .45, color=colour, ls="none", zorder=4, clip_on=False)
    b.text(7200, 82, "80%", fontsize=6.2, color=fs.MUTED, ha="right", va="bottom")
    b.set(xscale="log", xlim=(55, 8500), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
          xlabel="Cells per visit", ylabel="Rival excluded (%)")
    b.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
    b.minorticks_off()
    fs.panel(b, "b", "Schedule (0, 0.29, 0.73)", dx=-25)

    # Panel c: Dumbbell log-span plot highlighting ~10,000x timing gap with zero wasted right whitespace
    fs.style_grid(c, axis="x")
    labels = {"Nonuniform": "(0, 0.29, 0.73)", "Near alias": "(0, 1, 1.01)"}
    ypos = {key: i for i, key in enumerate(reversed(ORDER))}
    for key in ORDER:
        colour = STYLE[key][0]
        y = ypos[key]
        h_non = next(r for r in counts if r["schedule"] == "Nonuniform" and r["procedure"] == key
                     and r["event"] == "exclusion" and float(r["target_power"]) == .8)
        h_near = next(r for r in counts if r["schedule"] == "Near alias" and r["procedure"] == key
                      and r["event"] == "exclusion" and float(r["target_power"]) == .8)
        x1, x2 = float(h_non["cells_per_visit"]), float(h_near["cells_per_visit"])
        c.plot([x1, x2], [y, y], color=colour, lw=1.4, alpha=0.35, zorder=1)
        c.plot(x1, y, marker="o", ms=4.4, mfc=colour, mec="white", mew=.5, ls="none", zorder=3)
        c.plot(x2, y, marker="s", ms=4.2, mfc="white", mec=colour, mew=1.0, ls="none", zorder=3)
        c.annotate(number(x1), (x1, y), xytext=(0, 5.5), textcoords="offset points",
                   fontsize=6.1, va="bottom", ha="center", color=fs.INK, fontweight="bold" if key == "plr" else "normal")
        c.annotate(number(x2), (x2, y), xytext=(5, 0), textcoords="offset points",
                   fontsize=6.2, va="center", ha="left", color=fs.SLATE)
    c.text(5.5e4, 4.38, "~4,000–13,000× gap", fontsize=5.9, color=fs.MUTED, ha="center", va="bottom")
    c.set(xscale="log", xlim=(45, 9e7), ylim=(-1.35, len(ORDER) + .05),
          xlabel="Cells/visit for 80% exclusion")
    c.set_yticks(range(len(ORDER)), [SHORT[k] for k in ORDER][::-1])
    c.set_xticks([1e2, 1e4, 1e6], ["10²", "10⁴", "10⁶"])
    c.minorticks_off()
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    fs.panel(c, "c", "Budget by procedure", dx=-56)

    c.legend(handles=[Line2D([], [], marker="o", ls="none", color=fs.INK, ms=4.0, label=labels["Nonuniform"]),
                      Line2D([], [], marker="s", ls="none", mfc="white", mec=fs.INK, ms=3.8, mew=.9,
                             label=labels["Near alias"])],
             loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=.8, borderaxespad=.15,
             fontsize=6.2, ncols=1, labelspacing=.2)

    handles = [Line2D([], [], color=STYLE[k][0], ls=STYLE[k][3], marker=STYLE[k][1], ms=3.6,
                      mfc=STYLE[k][0] if STYLE[k][2] else "white", mec=STYLE[k][0] if not STYLE[k][2] else "white",
                      mew=.8, lw=1.35, label=STYLE[k][4]) for k in ORDER]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.01), ncols=3,
               columnspacing=1.5, handlelength=2.4, fontsize=6.6)
    fs.save(fig, cm.HERE / "fig-achievability.pdf", "Achievable rival exclusion")
    plt.close(fig)


if __name__ == "__main__":
    main()
