"""Draw Supplementary Fig. 3 from the 600-neuron 220-schedule SCN comparison in the shared figure style."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402


def main():
    fs.apply()
    df = pd.read_csv(HERE / "scn-all-triples.csv")
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_WIDTH, 76 * fs.MM))
    fig.subplots_adjust(left=0.085, right=0.980, top=0.86, bottom=0.25, wspace=0.25)

    panels = [
        ("shared", "a", "600 neurons, shared 3.68° allowance"),
        ("own", "b", "600 neurons, schedule-specific allowance"),
    ]
    for i, (regime, letter, title) in enumerate(panels):
        ax = axes[i]
        fs.style_grid(ax, axis="y")
        dat = (
            df[(df.budget == 600) & (df.allowance == regime)]
            .sort_values(["both", "schedule"], ascending=[False, True])
            .reset_index(drop=True)
        )
        dat["rank"] = np.arange(1, 221)
        dat["pct"] = dat.both / 10.0
        highest = dat[dat.regular == 1].iloc[0]
        assert dat.iloc[0].selected_combined == 1

        ax.set_xscale("log")
        ax.set_xlim(0.86, 254)
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 220], labels=[1, 2, 5, 10, 20, 50, 100, 220])
        ax.minorticks_off()
        ax.set_ylim(-4, 104)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(axis="y", color=fs.GRID, lw=0.55)
        ax.set_axisbelow(True)

        ax.plot(dat["rank"], dat.pct, color=fs.FAINT, lw=0.75, zorder=1)
        series = [
            (dat.regular == 0, "o", fs.FAINT, "Unequal intervals", 11, 2),
            (dat.regular == 1, "s", fs.VERMILLION, "Equal intervals", 14, 3),
            (dat.selected_band == 1, "D", fs.GREEN, "Band PPS", 24, 4),
            (dat.selected_combined == 1, "o", fs.BLUE, "Combined forecast", 32, 5),
        ]
        for sel, marker, color, name, size, z in series:
            ax.scatter(
                dat["rank"][sel], dat.pct[sel],
                s=size, c=color, marker=marker, label=name,
                edgecolors="white", linewidths=0.45, zorder=z,
            )

        top_row = dat.iloc[0]
        ax.annotate(
            f"{top_row.pct:.1f}%  CT18, 42, 54",
            (top_row["rank"], top_row.pct),
            xytext=(8, 0), textcoords="offset points",
            color=fs.BLUE, fontweight="bold", va="center", ha="left", fontsize=6.5,
        )
        ax.annotate(
            f"{highest.pct:.1f}%  best regular",
            (highest["rank"], highest.pct),
            xytext=(9, 8), textcoords="offset points",
            color=fs.VERMILLION, fontweight="bold", va="center", ha="left", fontsize=6.5,
        )
        if i == 0:
            ax.set_ylabel("Combined success (%)")
        ax.set_xlabel("Observed rank among 220 schedules")
        ax.text(
            0.98, 0.90, f"{int((dat.both == 0).sum())} at zero",
            ha="right", va="top", color=fs.MUTED, transform=ax.transAxes, fontsize=6.5,
        )
        fs.panel(ax, letter, title, dx=-25, dy=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1], labels[::-1],
        loc="lower center", frameon=False, ncol=4,
        handletextpad=0.35, columnspacing=2.0, bbox_to_anchor=(0.52, 0.02),
    )
    fs.save(fig, HERE / "Supplementary-Figure-03.pdf",
            "Whole-set localization and rival exclusion across 220 SCN schedules at 600 neurons")
    plt.close(fig)


if __name__ == "__main__":
    main()
