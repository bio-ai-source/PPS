"""Supplementary Fig. 2. Draw directly from the fold-level and held-out replay outputs."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from design_menu import HERE, PAPER
sys.path.insert(0, str(PAPER))
import figstyle as fs


def main():
    fs.apply()
    d = pd.read_csv(HERE / "rpe-folds.csv").query("split=='acquisition' and budget==150")
    scn = pd.read_csv(HERE / "scn-designs.csv").query("budget==600").set_index("rule")
    liver = pd.read_csv(HERE / "liver-summary.csv").query("readout=='Clock plane'").set_index(["rule", "budget"])

    fig = plt.figure(figsize=(fs.FULL_WIDTH, 114 * fs.MM))
    gs = GridSpec(2, 2, figure=fig, left=.08, right=.98, bottom=.10, top=.92, wspace=.26, hspace=.60)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, 0])
    dax = fig.add_subplot(gs[1, 1])

    def series(start, shape, rule):
        g = d.query("start_min==@start and shape==@shape and rule==@rule").sort_values("acquisition")
        assert len(g) == 9
        return g.joint.to_numpy()

    def paired(ax, groups, labels, label_below=None):
        points = np.asarray(groups) * 100
        x = np.arange(len(points))
        ax.plot(x, points, color=fs.FAINT, lw=.7, alpha=0.85, zorder=1)
        for ix, vals in enumerate(points):
            ax.scatter(np.full(len(vals), ix), vals, s=14, facecolor="white", edgecolor=fs.SLATE,
                       lw=.65, zorder=2)
        meds = np.median(points, axis=1)
        ax.scatter(x, meds, marker="D", s=28, color=fs.BLUE, edgecolor="white", lw=0.5, zorder=4)
        for ix, med in enumerate(meds):
            below = (label_below and ix in label_below) or med > 88
            dy = -9.5 if below else 7.5
            va = "top" if below else "bottom"
            ax.annotate(f"{np.floor(med * 10 + 0.500001) / 10:.1f}%", (ix, med), xytext=(0, dy), textcoords="offset points",
                        ha="center", va=va, fontsize=6.0, fontweight="bold", color=fs.BLUE,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
        ax.set(xticks=x, xticklabels=labels, xlim=(-.42, len(x) - .58))
        ax.tick_params(axis="x", labelsize=6.3, length=0, pad=3)

    def frame(ax, letter, title, ylabel, dx=-24):
        fs.style_grid(ax, axis="y")
        fs.panel(ax, letter, title, dx=dx, dy=7)
        ax.set(ylim=(-6, 108), yticks=(0, 25, 50, 75, 100), ylabel=ylabel)

    early, late = [series(30, 0, r) for r in ("Early quarter", "Late quarter")]
    paired(a, [series(30, 0, "Historical, equal counts"), (early + late) / 2,
               series(30, 0, "Late quarter, middle-heavy"), series(30, 0, "Joint forecast")],
           ["Historical\n(equal)", "Random\nquarter", "Late quarter\n(38/75/37)", "Joint\nforecast"],
           label_below={0, 1, 2, 3})
    frame(a, "a", "RPE1, 30 min after mitosis (150 cells)", "Joint success (%)")

    paired(b, [series(0, 0, "Joint forecast"), series(0, 1, "Joint forecast"),
               series(0, 1, "Late quarter, middle-heavy")],
           ["Forecast\nstraight", "Forecast\ncurvature", "Late quarter\ncurvature"],
           label_below={1, 2})
    frame(b, "b", "RPE1, starting at mitosis (150 cells)", "Joint success (%)")

    labels = ["Named\nPPS", "Broad\nPPS", "Band PPS\n(allocated)", "Combined\nforecast"]
    methods = ["Named-rival PPS, equal counts", "Broad-band PPS, equal counts", "Combined analytic PPS",
               "Combined forecast, equal counts"]
    colors_c = [fs.SLATE, fs.MUTED, fs.GREEN, fs.BLUE]
    x = np.arange(len(methods))
    vals_c = scn.loc[methods].named_and_localized_4.to_numpy() * 100
    cax.bar(x, vals_c, width=0.50, color=colors_c, alpha=0.88, edgecolor="none", zorder=3)
    for xi, v, col in zip(x, vals_c, colors_c):
        cax.text(xi, max(v, 1.0) + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2,
                 fontweight="bold" if col == fs.BLUE else "normal",
                 color=col if col in (fs.BLUE, fs.GREEN) else fs.INK)
    cax.set(xticks=x, xticklabels=labels, xlim=(-.55, 3.55))
    cax.tick_params(axis="x", length=0, pad=3)
    frame(cax, "c", "SCN combined exclusion & ±4°/h localization (600 neurons)", "Combined success (%)")

    fs.style_grid(dax, axis="y")
    for rule, label, mark, color in [
        ("Local Fisher", "Local Fisher", "^", fs.VERMILLION),
        ("Equal-count PPS", "Equal-count PPS", "o", fs.SLATE),
        ("Distant forecast", "Joint forecast", "D", fs.BLUE),
    ]:
        v = 100 * np.array([liver.loc[(rule, n), "joint_exclude_distant"] for n in (300, 600)])
        dax.plot([0, 1], v, marker=mark, color=color, label=label, lw=1.4, ms=4.8,
                 mec="white", mew=0.5, zorder=3)
    dax.annotate("94.8% (+5.4 pp;\n35/36 splits)", xy=(0.02, 95.1), xytext=(0.14, 99.0),
                 fontsize=6.1, fontweight="bold", color=fs.BLUE, va="center", ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=fs.BLUE, lw=0.75, mutation_scale=5.5))
    dax.annotate("89.4%", xy=(0, 89.38), xytext=(0.05, 86.2), fontsize=6.1, color=fs.SLATE)
    dax.annotate("75.4%", xy=(0, 75.41), xytext=(0.06, 74.2), fontsize=6.1, color=fs.VERMILLION)
    dax.set(xticks=[0, 1], xticklabels=["300 cells", "600 cells"], xlim=(-.16, 1.16))
    fs.panel(dax, "d", "Mouse liver, held-out animals", dx=-24, dy=7)
    dax.set(ylim=(71, 103.5), yticks=[75, 80, 85, 90, 95, 100], ylabel="Distant-rival success (%)")
    dax.legend(loc="lower right", fontsize=6.4, handlelength=1.4)

    fs.save(fig, HERE / "fixed-budget.pdf", "Fixed-budget design across held-out acquisitions, cells and mice")
    plt.close(fig)


if __name__ == "__main__":
    main()
