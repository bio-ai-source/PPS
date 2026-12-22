"""Fig. 4: choosing visit times (and cells) for the question at hand.

Reads the confirmatory benchmark tables of design-benchmark/results (draws on which no
rule was examined) and writes fig4-design.pdf plus fig4-source-data.csv.

    python figures-main/plot_fig4_design.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

RES = PAPER / "design-benchmark" / "results"
DAMPINGS = (0.35, 0.9, 1.6)
ROWS = [  # (label, rule name in the tables): matched four-visit designs
    ("Equal spacing, 4 visits", "Equal visits"),
    ("Unweighted window, reflected optimum", "Classical mirror"),
    ("Unweighted window, short gap first", "Classical window"),
    ("Geometric sampling (astronomy)", "Saunders geometric"),
    ("PowerCHORD (chronobiology)", "PowerCHORD"),
    ("Robust PPS-risk (MSE)", "Robust PPS-risk (MSE, ZZ)"),
    ("PPS-risk + allocation (large errors)", "PPS-risk (LE) + allocation"),
]
# Matched-objective paired comparisons (each PPS criterion evaluated on its target loss)
MATCHED_COLS = [
    ("Robust PPS\n(MSE)", "Robust PPS-risk (MSE, ZZ)", "mse_difference", "mse_difference_mcse", "MSE"),
    ("PPS + alloc.\n(large errors)", "PPS-risk (LE) + allocation", "large_error_difference", "large_error_mcse", "large errors"),
]
BASELINES = [
    ("Equal, 4 visits", "Equal visits"),
    ("Window, reflected", "Classical mirror"),
    ("Window, short gap first", "Classical window"),
    ("Geometric", "Saunders geometric"),
    ("PowerCHORD", "PowerCHORD"),
]
CMAP = LinearSegmentedColormap.from_list("worse", ["#FAFBFD", "#FDE8D8", "#F1B086", "#D15329"])


def fmt_le(p):
    v = 100 * p
    if v == 0:
        return "0.00"
    if v < 10:
        return f"{v:.2f}"
    return f"{v:.1f}"


def fmt_mse(m):
    if m >= 10:
        return f"{m:.1f}"
    if m >= 1:
        return f"{m:.2f}"
    return f"{m:.3f}" if m >= 0.01 else f"{m:.1e}"


def panel_scorecard(ax, perf, rows_out):
    n = 1600
    sub = perf[perf.cells_per_visit == n]
    values = np.zeros((len(ROWS), 6))
    for i, (_, rule) in enumerate(ROWS):
        for j, d in enumerate(DAMPINGS):
            r = sub[(sub.rule == rule) & np.isclose(sub.damping, d)].iloc[0]
            values[i, j] = r.large_error_rate
            values[i, 3 + j] = r.mse
            rows_out.append(dict(panel="a", rule=rule, damping=d, cells_per_visit=n,
                                 large_error_rate=r.large_error_rate, mse=r.mse,
                                 schedule=r.schedule, counts=r.counts))
    shade = np.zeros_like(values)
    for j in range(6):
        col = values[:, j] + (5e-4 if j < 3 else 0)
        shade[:, j] = np.log10(col / col.min())
    shade = np.clip(shade / 2.0, 0, 1)
    ax.imshow(shade, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    # Crisp cell borders
    for x in np.arange(-0.5, 6.5, 1):
        ax.axvline(x, color="white", lw=0.8)
    for y in np.arange(-0.5, len(ROWS) + 0.5, 1):
        ax.axhline(y, color="white", lw=0.8)
    ax.axvline(2.5, color="white", lw=3.2)
    for y in (0.5, 4.5):
        ax.axhline(y, color="white", lw=2.8)
    for i in range(len(ROWS)):
        for j in range(6):
            text = fmt_le(values[i, j]) if j < 3 else fmt_mse(values[i, j])
            best = np.isclose(values[i, j], values[:, j].min())
            dark = shade[i, j] > 0.72
            ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                    fontweight="bold" if best else "normal",
                    color="white" if dark else (fs.BLUE if best and i >= 5 else fs.INK))
    ax.set_xticks(range(6), ["0.35", "0.90", "1.60"] * 2)
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx >= 5:
            tick.set_fontweight("bold")
            tick.set_color(fs.BLUE)
    ax.tick_params(length=0, pad=3)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(1, -.78, "Large errors (%)", ha="center", va="bottom", fontweight="medium")
    ax.text(4, -.78, "Mean squared error", ha="center", va="bottom", fontweight="medium")
    ax.set_xlabel("True relaxation rate λ (working likelihood at λ = 0.90)")
    ax.xaxis.set_label_position("bottom")
    return CMAP


def panel_record(ax, contrasts, rows_out):
    """Matched-objective wins, ties and losses across the nine budget x relaxation regimes."""
    grid = np.zeros((len(BASELINES), len(MATCHED_COLS)))
    labels = np.empty(grid.shape, dtype=object)
    for i, (_, base) in enumerate(BASELINES):
        for k, (_, rule, diff, se, metric) in enumerate(MATCHED_COLS):
            sub = contrasts[(contrasts.pps_rule == rule) & (contrasts.baseline == base)]
            lo = sub[diff] - 1.96 * sub[se]
            hi = sub[diff] + 1.96 * sub[se]
            wins = int(np.sum(hi < 0))
            losses = int(np.sum(lo > 0))
            ties = len(sub) - wins - losses
            grid[i, k] = (wins - losses) / len(sub)
            labels[i, k] = f"{wins}/{ties}/{losses}"
            rows_out.append(dict(panel="b", pps_rule=rule, baseline=base,
                                 metric=metric, wins=wins, ties=ties,
                                 losses=losses, settings=len(sub)))
    cmap = LinearSegmentedColormap.from_list("record", ["#D15329", "#F7F9FB", "#1565A8"])
    ax.imshow(grid, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for x in np.arange(-0.5, len(MATCHED_COLS) + 0.5, 1):
        ax.axvline(x, color="white", lw=2.0)
    for y in np.arange(-0.5, len(BASELINES) + 0.5, 1):
        ax.axhline(y, color="white", lw=1.2)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=6.7,
                    fontweight="bold" if abs(grid[i, j]) >= 0.5 else "normal",
                    color="white" if abs(grid[i, j]) > .58 else fs.INK)
    ax.set_yticks(range(len(BASELINES)), [b[0] for b in BASELINES])
    ax.set_xticks(range(len(MATCHED_COLS)), [c[0] for c in MATCHED_COLS], fontsize=6.1)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3.5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Matched-objective wins / ties / losses (of 9)")
    return cmap


def panel_rpe1(ax_le, ax_mse, rows_out):
    perf = pd.read_csv(RES / "confirm-config-b-performance.csv")
    rules = [
        ("Equal (3 h)", "Equal visits", fs.SLATE, (0, (4, 2)), "s"),
        ("Shifted (2 h 35 min)", "Shifted (2 h 35 min)", fs.VERMILLION, "-", "D"),
        ("Geometric (40 min)", "Saunders geometric", fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "^"),
        ("PPS (45 min)", "PPS-risk (LE)", fs.BLUE, "-", "o"),
    ]
    fs.style_grid(ax_le, axis="y")
    fs.style_grid(ax_mse, axis="y")
    for label, rule, color, ls, marker in rules:
        sub = perf[perf.rule == rule].sort_values("cells_per_visit")
        x = sub.cells_per_visit.to_numpy()
        ax_le.plot(x, 100 * sub.large_error_rate, ls=ls, color=color, marker=marker, ms=4.2,
                   mec="white", mew=0.45, lw=1.35, label=label, zorder=3)
        ax_mse.plot(x, sub.mse_deg2_h2, ls=ls, color=color, marker=marker, ms=4.2,
                    mec="white", mew=0.45, lw=1.35, zorder=3)
        for _, r in sub.iterrows():
            rows_out.append(dict(panel="c,d,e", rule=rule, cells_per_visit=int(r.cells_per_visit),
                                 middle_time_h=r.middle_time_h, large_error_rate=r.large_error_rate,
                                 mse_deg2_h2=r.mse_deg2_h2))
    floor = pd.read_csv(RES / "config-b-lower-bound-floor.csv")
    ax_mse.fill_between(floor.cells_per_visit, 1e-3, floor.floor_mse_deg2_h2, color=fs.WASH, zorder=1, lw=0)
    ax_mse.plot(floor.cells_per_visit, floor.floor_mse_deg2_h2, color=fs.MUTED, lw=.85, ls=(0, (2, 1.5)), zorder=2)
    ax_mse.text(58, floor.floor_mse_deg2_h2.iloc[1] * .52, "Ziv–Zakai floor", ha="center", va="top",
                color=fs.MUTED, fontsize=6.2, fontweight="medium")
    for _, r in floor.iterrows():
        rows_out.append(dict(panel="e (bound)", cells_per_visit=int(r.cells_per_visit),
                             ziv_zakai_floor_mse_deg2_h2=r.floor_mse_deg2_h2))
    ax_le.set_ylabel("Rate errors ≥ 30°/h (%)")
    ax_mse.set_ylabel("MSE ((°/h)²)")
    ax_mse.set_yscale("log")
    ax_mse.set_ylim(.08, 3e4)
    ax_mse.set_yticks([1e-1, 1, 1e1, 1e2, 1e3, 1e4])
    for ax in (ax_le, ax_mse):
        ax.set_xticks([25, 50, 100])
        ax.set_xlim(20, 105)
        ax.set_xlabel("Cells per visit")
    ax_le.set_ylim(-3, 73)
    ax_le.set_yticks([0, 20, 40, 60])


def colourbar(fig, cmap, left, top, width, ticks, ticklabels, label):
    cax = fs.place(fig, left, top, width, 2.0)
    bar = fig.colorbar(ScalarMappable(Normalize(0 if ticks[0] == 0 else -1, 1), cmap), cax=cax,
                       orientation="horizontal", ticks=ticks)
    bar.ax.set_xticklabels(ticklabels, fontsize=6.4)
    bar.ax.tick_params(length=1.8, pad=1.5)
    bar.outline.set_linewidth(.45)
    bar.ax.set_title(label, loc="left", pad=2.5, fontsize=6.5)
    return bar


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 128 * fs.MM))
    rows_out = []
    perf = pd.read_csv(RES / "confirm-performance.csv")
    contrasts = pd.read_csv(RES / "confirm-paired-contrasts.csv")
    a = fs.place(fig, 54, 15, 52, 46)
    b = fs.place(fig, 136, 19, 38, 37)
    c1 = fs.place(fig, 14, 92, 46, 26)
    c2 = fs.place(fig, 77, 92, 44, 26)
    c3 = fs.place(fig, 137, 92, 41, 26)

    cmap_a = panel_scorecard(a, perf, rows_out)
    cmap_b = panel_record(b, contrasts, rows_out)
    colourbar(fig, cmap_a, 54, 73, 32, [0, .5, 1], ["1×", "10×", "≥100×"], "Ratio to column minimum")
    colourbar(fig, cmap_b, 138, 70, 32, [-1, 0, 1], ["−9", "0", "+9"], "PPS wins minus losses")
    panel_rpe1(c2, c3, rows_out)

    schedules = [
        ("Equal", 3.0, fs.SLATE, "s"),
        ("Shifted", 31 / 12, fs.VERMILLION, "D"),
        ("Geometric", 40 / 60, fs.GREEN, "^"),
        ("PPS", 45 / 60, fs.BLUE, "o"),
    ]
    c1.axvspan(0, 1, color=fs.WASH, zorder=0)
    c1.axvline(1, color=fs.BLUE, lw=0.6, ls=(0, (2, 1.5)), alpha=0.55, zorder=1)
    for y, (name, middle, color, marker) in enumerate(schedules[::-1]):
        c1.plot([0, 6], [y, y], color=fs.FAINT, lw=4.5, solid_capstyle="round", zorder=1)
        c1.plot([0, middle, 6], [y] * 3, ls="none", marker=marker, color=color, ms=4.8,
                mec="white", mew=.5, zorder=3)
        c1.text(-.25, y, name, ha="right", va="center",
                fontweight="bold" if name == "PPS" else "normal",
                color=fs.BLUE if name == "PPS" else fs.INK)
    c1.text(.5, 3.55, "Unambiguous\n(<1 h)", ha="center", va="bottom", color=fs.BLUE,
            fontsize=6.1, fontweight="medium", linespacing=1.0)
    c1.set_xlim(-.1, 6.15)
    c1.set_ylim(-.6, 4.7)
    c1.set_yticks([])
    c1.spines["left"].set_visible(False)
    c1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    c1.set_xlabel("Visit time (h after window start)")

    fs.panel(a, "a", "Four-visit designs, 6,400 cells total", dx=-148, dy=20)
    fs.panel(b, "b", "PPS vs. 4-visit baselines", dx=-76, dy=33)
    fs.panel(c1, "c", "RPE1-calibrated three-visit schedules", dx=-36)
    fs.panel(c2, "d", "Large errors", dx=-28)
    fs.panel(c3, "e", "Mean squared error", dx=-30)
    fs.save(fig, HERE / "fig4-design.pdf", "Choosing visit times and cells")
    keys = list(dict.fromkeys(k for r in rows_out for k in r))
    with (HERE / "fig4-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
