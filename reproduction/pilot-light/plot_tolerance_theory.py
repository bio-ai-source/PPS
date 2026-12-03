"""Supplementary figures for the resolution condition (Note 5) and the pivot-calibrated sets (Note 11).

    python pilot-light/plot_tolerance_theory.py

Reads pilot-light/results/resolution-condition.csv, pivot-tolerance.csv and plr-tolerance.csv and
writes pilot-light/figures/supp-resolution-condition.pdf and supp-pivot-tolerance.pdf (with PNGs).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figstyle as fs  # noqa: E402
from tolerance_theory_summary import ACQ, load, per_design  # noqa: E402

OUT = HERE / "figures"


def label(ax, letter, title=""):
    ax.text(-0.15, 1.04, letter, transform=ax.transAxes, fontsize=fs.LABEL_SIZE, fontweight="bold")
    if title:
        ax.text(0.0, 1.04, title, transform=ax.transAxes, fontsize=fs.TITLE_SIZE)


def resolution_figure(res):
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_WIDTH, 0.42 * fs.FULL_WIDTH))
    ax = axes[0]
    res = res.drop_duplicates(["acquisition", "origin", "n", "middle_frame", "data", "tolerance"])
    groups = ((res.delta_deg == 0, fs.SLATE, "s", "Equal ($\\delta=0^\\circ$)"),
              (res.middle_frame == 31, fs.VERMILLION, "^", "Shifted ($\\delta=25^\\circ$)"),
              (res.delta_deg >= 89.9, fs.BLUE, "o", "Quarter turns ($\\delta=90^\\circ$)"),
              ((res.delta_deg > 0) & (res.delta_deg < 89.9) & (res.middle_frame != 31), fs.GREEN, "D",
               "Other planned visits"))
    for sel, colour, marker, name in groups:
        x = res[sel]
        ax.scatter(100 * x.condition_met, 100 * x.kept_excl_both, s=7, marker=marker, facecolor="none",
                   edgecolor=colour, linewidth=0.6, label=name, alpha=0.85)
    ax.plot([0, 100], [0, 100], color=fs.MUTED, linestyle=":", linewidth=0.8)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("Replays meeting $w_2+(U-L)/2<\\delta$ (%)")
    ax.set_ylabel("Reference kept, both rivals excluded (%)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    label(ax, "a", "Necessary resolution condition")

    ax = axes[1]
    x = np.arange(len(ACQ))
    for design, colour, marker, name, delta in (("shifted", fs.VERMILLION, "^", "Shifted, 2 h 35 min", 25),
                                                ("quarter-early", fs.BLUE, "o", "Quarter turn, 1.5 h", 90),
                                                ("quarter-late", fs.SKY, "s", "Quarter turn, 4.5 h", 90)):
        s = res[(res.design == design) & (res.n == 50) & (res.origin == 6) & (res.data == "observed")
                & (res.tolerance == "none")].set_index("acquisition").reindex(list(ACQ))
        offset = {"shifted": -0.18, "quarter-early": 0.0, "quarter-late": 0.18}[design]
        ax.scatter(x + offset, s.median_sampling_w2_deg, s=12, marker=marker, facecolor="none", edgecolor=colour,
                   linewidth=0.8, label=name)
    ax.axhline(25, color=fs.VERMILLION, linestyle="--", linewidth=0.8, label="$\\delta=25^\\circ$ (shifted)")
    ax.axhline(90, color=fs.BLUE, linestyle="--", linewidth=0.8, label="$\\delta=90^\\circ$ (quarter turns)")
    ax.set_xticks(x, ACQ, rotation=0)
    ax.set_ylim(0, 95)
    ax.set_xlabel("Acquisition")
    ax.set_ylabel("Median middle-visit Wald half-width (°)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.66), frameon=False, handletextpad=0.4, borderaxespad=0.2,
              ncol=2, columnspacing=1.0)
    label(ax, "b", "Middle-visit width vs. alias shift")
    fig.tight_layout(w_pad=2.0)
    return fig


def pivot_figure(both):
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_WIDTH, 0.42 * fs.FULL_WIDTH))
    declared = both[both.tolerance != "none"]
    styles = (("PLR", fs.VERMILLION, "^", "Profile likelihood, resampled at $\\widehat v$"),
              ("pivot-sum", fs.BLUE, "o", "Pivot-calibrated $S_\\eta$"),
              ("Wald", fs.SLATE, "s", "Bonferroni Wald arcs"))
    ax = axes[0]
    for method, colour, marker, name in styles:
        m = declared[declared.method == method]
        ax.scatter(m.population_margin_deg, 100 * m.kept, s=7, marker=marker, facecolor="none", edgecolor=colour,
                   linewidth=0.6, label=name, alpha=0.85)
    ax.axhline(95, color=fs.MUTED, linestyle=":", linewidth=0.8)
    ax.axvline(0, color=fs.MUTED, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Population margin $\\eta-m_D(v_{\\mathrm{ref}})$ (°)")
    ax.set_ylabel("Reference retained (%)")
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    label(ax, "a", "Retention vs. population tolerance margin")

    ax = axes[1]
    designs = per_design(declared[(declared.tolerance == "historical") & (declared.n == 50) & (declared.origin == 6)])
    order = (("quarter-early", "Quarter\n1.5 h"), ("quarter-late", "Quarter\n4.5 h"),
             ("dense-pilot plan", "Dense-pilot\nplan"), ("history plan", "History\nplan"),
             ("history plan, tolerance-aware", "History plan,\ntolerance-aware"))
    width = 0.26
    short = {"PLR": "Profile likelihood", "pivot-sum": "Pivot-calibrated $S_\\eta$", "Wald": "Wald arcs"}
    for j, (method, colour, _, name) in enumerate(styles):
        med = [100 * designs[(designs.design == d) & (designs.method == method)].kept_excl_both.median()
               for d, _ in order]
        ax.bar(np.arange(len(order)) + (j - 1) * width, med, width=width * 0.92, color=colour, alpha=0.85,
               label=short[method])
    ax.set_xticks(np.arange(len(order)), [o[1] for o in order])
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Median reference kept, both rivals excluded (%)")
    ax.legend(loc="upper center", ncol=3, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.0)
    label(ax, "b", "Dual-rival exclusion at $n = 50$")
    fig.tight_layout(w_pad=2.0)
    return fig


def main():
    fs.apply()
    res, _, both = load()
    OUT.mkdir(exist_ok=True)
    for name, fig in (("supp-resolution-condition", resolution_figure(res)), ("supp-pivot-tolerance", pivot_figure(both))):
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)
        print(f"wrote {(OUT / name).relative_to(PAPER)}.pdf")


if __name__ == "__main__":
    main()
