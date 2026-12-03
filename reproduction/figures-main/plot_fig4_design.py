"""Fig. 4: choosing visit times (and cells) for the question at hand.

Reads the confirmatory benchmark tables of design-benchmark-v2/results (draws on which no
rule was examined) and writes fig4-design.pdf/.png plus fig4-source-data.csv.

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
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

RES = PAPER / "design-benchmark-v2" / "results"
DAMPINGS = (0.35, 0.9, 1.6)
ROWS = [  # (label, rule name in the tables)
    ("Equal spacing, 4 visits", "Equal visits"),
    ("Equal spacing, 6 visits (same cells)", "Equal-6"),
    ("Unweighted window, reflected optimum", "Classical mirror"),
    ("Unweighted window, short gap first", "Classical window"),
    ("Geometric sampling (astronomy)", "Saunders geometric"),
    ("PowerCHORD (chronobiology)", "PowerCHORD"),
    ("Targeted PPS (max–min)", "PPS"),
    ("PPS-risk, robust to relaxation rate", "Robust PPS-risk (MSE, ZZ)"),
    ("PPS-risk + cell allocation (MSE)", "PPS-risk (MSE, ZZ) + allocation"),
    ("PPS-risk + cell allocation (large errors)", "PPS-risk (LE) + allocation"),
]
PPS_RULES = [("Robust", "Robust PPS-risk (MSE, ZZ)"),
             ("+ allocation\n(MSE)", "PPS-risk (MSE, ZZ) + allocation"),
             ("+ allocation\n(large errors)", "PPS-risk (LE) + allocation")]
BASELINES = [("Equal, 4 visits", "Equal visits"), ("Equal, 6 visits", "Equal-6"),
             ("Window, reflected", "Classical mirror"), ("Window, short gap first", "Classical window"),
             ("Geometric", "Saunders geometric"), ("PowerCHORD", "PowerCHORD")]
CMAP = LinearSegmentedColormap.from_list("worse", ["#ffffff", "#fbe3cf", "#f2b27e", "#d55e00"])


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
    shade = np.clip(shade / 2.0, 0, 1)            # 100-fold worse than the best saturates
    ax.imshow(shade, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(len(ROWS)):
        for j in range(6):
            text = fmt_le(values[i, j]) if j < 3 else fmt_mse(values[i, j])
            best = np.isclose(values[i, j], values[:, j].min())
            ax.text(j, i, text, ha="center", va="center", fontsize=fs.SMALL_SIZE - .3,
                    fontweight="bold" if best else "normal", color=fs.INK)
    ax.set_xticks(range(6), ["0.35", "0.9", "1.6"] * 2)
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.axvline(2.5, color="white", lw=3)
    for y in (1.5, 5.5):
        ax.axhline(y, color="white", lw=2.5)
    ax.text(1, -.75, "Large errors (%)", ha="center", va="bottom", fontsize=fs.SMALL_SIZE + .2)
    ax.text(4, -.75, "Mean squared error", ha="center", va="bottom", fontsize=fs.SMALL_SIZE + .2)
    ax.set_xlabel("True relaxation rate (all rules planned at 0.9)")
    ax.xaxis.set_label_position("bottom")


def panel_record(ax, contrasts, rows_out):
    """Wins, ties and losses of each PPS rule against each baseline over the nine settings."""
    grid = np.zeros((len(BASELINES), 2 * len(PPS_RULES)))
    labels = np.empty(grid.shape, dtype=object)
    for i, (_, base) in enumerate(BASELINES):
        for k, (_, rule) in enumerate(PPS_RULES):
            sub = contrasts[(contrasts.pps_rule == rule) & (contrasts.baseline == base)]
            for m, (diff, se) in enumerate((("large_error_difference", "large_error_mcse"),
                                            ("mse_difference", "mse_difference_mcse"))):
                lo = sub[diff] - 1.96 * sub[se]
                hi = sub[diff] + 1.96 * sub[se]
                wins = int(np.sum(hi < 0))
                losses = int(np.sum(lo > 0))
                ties = len(sub) - wins - losses
                grid[i, 2 * k + m] = (wins - losses) / len(sub)
                labels[i, 2 * k + m] = f"{wins}/{ties}/{losses}"
                rows_out.append(dict(panel="b", pps_rule=rule, baseline=base,
                                     metric=("large errors", "MSE")[m], wins=wins, ties=ties,
                                     losses=losses, settings=len(sub)))
    cmap = LinearSegmentedColormap.from_list("record", ["#d55e00", "#ffffff", "#0072b2"])
    ax.imshow(grid, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=fs.SMALL_SIZE - .9,
                    color="white" if abs(grid[i, j]) > .7 else fs.INK)
    ax.set_yticks(range(len(BASELINES)), [b[0] for b in BASELINES], fontsize=fs.SMALL_SIZE)
    ax.set_xticks(range(grid.shape[1]), ["LE", "MSE"] * len(PPS_RULES), fontsize=fs.SMALL_SIZE - .4)
    for k, (label, _) in enumerate(PPS_RULES):
        ax.text(2 * k + .5, -.62, label, ha="center", va="bottom", fontsize=fs.SMALL_SIZE - .6,
                linespacing=1.0)
    for x in (1.5, 3.5):
        ax.axvline(x, color="white", lw=3)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Settings won/tied/lost (of 9)", fontsize=fs.SMALL_SIZE)


def panel_rpe1(ax_profile, ax_le, ax_mse, rows_out):
    perf = pd.read_csv(RES / "confirm-config-b-performance.csv")
    meta = json.loads((RES / "config-b-meta.json").read_text())
    profile = None
    for key in ("anisotropy_profile", "r_over_a_profile", "profile"):
        if key in meta:
            profile = np.asarray(meta[key], float)
    rules = [("Equal visits (3 h)", "Equal visits", fs.SLATE, (0, (4, 2)), "s"),
             ("Shifted, 2 h 35 min (= unweighted window)", "Shifted (paper)", fs.PURPLE, "-", "D"),
             ("Geometric (40 min)", "Saunders geometric", fs.SKY, (0, (5, 1.5, 1.2, 1.5)), "^"),
             ("PPS (45–50 min)", "PPS-risk (LE)", fs.BLUE, "-", "o")]
    for label, rule, color, ls, marker in rules:
        sub = perf[perf.rule == rule].sort_values("cells_per_visit")
        x = sub.cells_per_visit.to_numpy()
        ax_le.plot(x, 100 * sub.large_error_rate, ls=ls, color=color, marker=marker, ms=3.4, lw=1.1,
                   label=label)
        ax_mse.plot(x, sub.mse_deg2_h2, ls=ls, color=color, marker=marker, ms=3.4, lw=1.1)
        for _, r in sub.iterrows():
            rows_out.append(dict(panel="c", rule=rule, cells_per_visit=int(r.cells_per_visit),
                                 middle_time_h=r.middle_time_h, large_error_rate=r.large_error_rate,
                                 mse_deg2_h2=r.mse_deg2_h2))
    floor = pd.read_csv(RES / "config-b-lower-bound-floor.csv")
    ax_mse.fill_between(floor.cells_per_visit, 1e-2, floor.floor_mse_deg2_h2, color=fs.WASH, zorder=0)
    ax_le.set_ylabel("Rate errors ≥ 30°/h (%)")
    ax_mse.set_ylabel("Mean squared error ((°/h)²)")
    ax_mse.set_yscale("log")
    ax_mse.set_ylim(.3, 2e4)
    for ax in (ax_le, ax_mse):
        ax.set_xticks([25, 50, 100])
        ax.set_xlabel("Cells per visit")
    ax_le.set_ylim(-2, 72)
    ax_le.legend(loc="center right", bbox_to_anchor=(1.0, .55), fontsize=fs.SMALL_SIZE - .5,
                 handlelength=2.6)
    if profile is not None and ax_profile is not None:
        hours = np.arange(len(profile)) / 12
        ax_profile.plot(hours, profile, color=fs.INK, lw=1.0)
        ax_profile.set_ylabel("Elongation r/a")
        ax_profile.set_xlabel("Hours after window start")


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 118 * fs.MM))
    rows_out = []
    perf = pd.read_csv(RES / "confirm-performance.csv")
    contrasts = pd.read_csv(RES / "confirm-paired-contrasts.csv")
    a = fs.place(fig, 54, 14, 50, 54)
    b = fs.place(fig, 134, 20, 44, 36)
    c1 = fs.place(fig, 14, 80, 46, 30)
    c2 = fs.place(fig, 78, 80, 44, 30)
    c3 = fs.place(fig, 137, 80, 41, 30)
    panel_scorecard(a, perf, rows_out)
    panel_record(b, contrasts, rows_out)
    panel_rpe1(None, c2, c3, rows_out)
    # c1: what the RPE1-calibrated design looks like (schematic of the three schedules)
    schedules = [("Equal", 3.0, fs.SLATE), ("Shifted", 31 / 12, fs.PURPLE), ("Geometric", 40 / 60, fs.SKY),
                 ("PPS", 47.5 / 60, fs.BLUE)]
    for y, (name, middle, color) in enumerate(schedules[::-1]):
        c1.plot([0, 6], [y, y], color=fs.FAINT, lw=4, solid_capstyle="butt", zorder=0)
        c1.plot([0, middle, 6], [y] * 3, ls="none", marker="o", color=color, ms=4.2)
        c1.text(-.25, y, name, ha="right", va="center", fontsize=fs.SMALL_SIZE)
    c1.axvspan(0, 1, color=fs.WASH, zorder=-1)
    c1.text(.5, 3.75, "first gap\nunambiguous", ha="center", va="bottom", fontsize=fs.SMALL_SIZE - .6,
            color=fs.MUTED, linespacing=1.0)
    c1.set_xlim(-.1, 6.1)
    c1.set_ylim(-.6, 4.4)
    c1.set_yticks([])
    c1.spines["left"].set_visible(False)
    c1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    c1.set_xlabel("Visit time (h after window start)")
    fs.panel(a, "a", "Four-visit benchmark, 1,600 cells per visit", dx=-148, dy=20)
    fs.panel(b, "b", "PPS rules against each alternative", dx=-80, dy=36)
    fs.panel(c1, "c", "Three visits calibrated to RPE1 anisotropy", dx=-36)
    fs.panel(c2, "d", "Large errors", dx=-28)
    fs.panel(c3, "e", "Mean squared error", dx=-30)
    fs.save(fig, HERE / "fig4-design.pdf", "Choosing visit times and cells")
    fig.savefig(HERE / "fig4-design.png", dpi=220)
    keys = sorted({k for r in rows_out for k in r})
    with (HERE / "fig4-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
