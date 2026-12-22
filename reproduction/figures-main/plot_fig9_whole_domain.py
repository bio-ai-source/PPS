"""Fig. 9: excluding named rivals versus localizing the rate (mouse SCN) and transfer across held-out
mice (mouse liver), drawn in the shared figure style.

Reads extended-analyses/scn (acceptance_curves.csv, whole_domain.csv) and extended-analyses/liver
(liver-summary.csv, liver-schedules.csv.gz); writes fig9-whole-domain.pdf
and fig9-source-data.csv in this folder.

    python figures-main/plot_fig9_whole_domain.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

SCN = PAPER / "extended-analyses" / "scn"
LIVER = PAPER / "extended-analyses" / "liver"
V0 = 15.1
RIVALS = (0.0, 12.0, 20.0, 30.0)
SOURCE = []
RULES = [
    ("PPS", "Four rivals: PPS (CT14, 18, 54)", fs.BLUE, "-", "o"),
    ("normalized", "Four rivals: normalized window (CT14, 22, 54)", fs.ORANGE, "-", "D"),
    ("regular", "Four rivals: best equispaced (CT14, 34, 54)", fs.SLATE, (0, (4, 2)), "s"),
    ("band", "Band-targeted PPS (all rates ≥ 2°/h away; CT14, 42, 54)", fs.GREEN, "-", "^"),
]


def record(panel, **values):
    SOURCE.append(dict(panel=panel, **values))


def panel_acceptance(ax):
    fs.style_grid(ax, axis="y")
    curves = pd.read_csv(SCN / "acceptance_curves.csv")
    ax.axvspan(V0 - 2, V0 + 2, color=fs.WASH, lw=0, zorder=0)
    for key, _, colour, ls, _ in RULES:
        d = curves[curves.rule == key].sort_values("rate")
        ax.plot(d.rate, 100 * d.acceptance, color=colour, ls=ls,
                lw=1.45 if key in ("PPS", "band") else 1.1,
                zorder=4 if key == "band" else (3 if key == "PPS" else 2))
        for rate, value in zip(d.rate[::4], d.acceptance[::4]):
            record("a", rule=key, rate_deg_h=float(rate), percent_replays_accepting=round(100 * float(value), 2))
    ax.plot(RIVALS, [-3.5] * len(RIVALS), ls="none", marker="^", ms=4.5, color=fs.VERMILLION,
            clip_on=False, zorder=5)
    ax.annotate("Unguarded 15-h\nperiod (24°/h)", xy=(24, 98), xytext=(28.5, 108),
                ha="center", va="bottom", fontsize=6.0, fontweight="medium", color=fs.BLUE,
                arrowprops=dict(arrowstyle="-|>", color=fs.BLUE, lw=0.75, mutation_scale=5.5))
    ax.set_xlim(-7.5, 37.5)
    ax.set_ylim(-6, 124)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks([-5, 0, 5, 10, 15, 20, 25, 30, 35])
    ax.set_xlabel("Candidate rate (°/h)")
    ax.set_ylabel("Replays accepting rate (%)")


def panel_endpoints(ax):
    """Crisp grouped horizontal bars comparing named-rival exclusion vs ±4°/h whole-set localization,
    annotated with median compatible width and branch count."""
    fs.style_grid(ax, axis="x")
    table = pd.read_csv(SCN / "whole_domain.csv")
    table = table[(table.n_each == 200) & (table.regime == "common_pps")].set_index("rule")
    groups = [("named_n", "Four rivals\nexcluded"), ("localized_4_n", "Whole set\nwithin ±4°/h")]
    offsets = np.linspace(-0.30, 0.30, len(RULES))
    bar_h = 0.165
    for g_idx, (col, label) in enumerate(groups):
        for (key, _, colour, _, _), dy in zip(RULES, offsets):
            r = table.loc[key]
            val = 100 * r[col] / r.replays
            y = g_idx + dy
            ax.barh(y, val, height=bar_h, color=colour, alpha=0.88, edgecolor="none", zorder=3)
            txt = f"{val:.1f}%"
            if g_idx == 1 and key == "band":
                txt = f"{val:.1f}% (4.3°/h, 1 branch)"
            elif g_idx == 0 and key == "PPS":
                txt = f"{val:.1f}% (13.3°/h, 5)"
            ax.text(val + 2.0, y, txt, va="center", ha="left", fontsize=5.7,
                    fontweight="bold" if (g_idx == 1 and key == "band") or (g_idx == 0 and key == "PPS") else "normal",
                    color=colour if key in ("PPS", "band") else fs.SLATE)
            record("b", rule=key, schedule=r.schedule, endpoint=label.replace("\n", " "),
                   percent_replays=round(float(val), 2), median_total_width_deg_h=round(float(r.median_total_width), 2),
                   median_branches=int(r.median_branches), tolerance_deg=round(float(r.eta_deg), 3))
    ax.axhline(0.5, color=fs.FAINT, lw=0.7)
    ax.set_yticks([0, 1], [g[1] for g in groups])
    ax.set_ylim(1.55, -0.55)
    ax.set_xlim(0, 152)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Replays meeting endpoint (%)")


def panel_liver(ax):
    fs.style_grid(ax, axis="y")
    table = pd.read_csv(LIVER / "liver-summary.csv").query("tolerance == 'pilot_four_time'")
    budgets = (50, 100, 200)
    x = np.arange(len(budgets), dtype=float)
    w = 0.24
    series = [
        ("PPS", -w - 0.02, fs.BLUE, 0.90, "PPS (ZT0, 12, 18)"),
        ("Normalized window", 0.0, fs.ORANGE, 0.84, "Normalized window"),
        ("Equal spacing", w + 0.02, fs.SLATE, 0.72, "Equal spacing"),
    ]
    for rule, dx, colour, alpha, label in series:
        values = [100 * table.loc[(table.rule == rule) & (table.n_cells == n), "joint_exclude_distant"].item()
                  for n in budgets]
        ax.bar(x + dx, values, width=w, color=colour, alpha=alpha, edgecolor="none", label=label, zorder=3)
        for xi, n, v in zip(x + dx, budgets, values):
            ax.text(xi, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6,
                    fontweight="bold" if rule == "PPS" else "normal",
                    color=colour if rule == "PPS" else fs.SLATE)
            record("c", rule=rule, cells_per_visit=n, endpoint="joint_exclude_distant", percent=round(v, 3))
    ax.set_xticks(x, [str(n) for n in budgets])
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Distant-rival success (%)")
    ax.set_xlabel("Cells per visit (held-out mice)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.02), handlelength=1.0, borderaxespad=0.15,
              labelspacing=0.22, fontsize=5.8)


def panel_residuals(ax):
    fs.style_grid(ax, axis="y")
    sched = pd.read_csv(LIVER / "liver-schedules.csv.gz")
    tols = sched[sched.schedule == "0-12-18"].sort_values("fold")["pilot_tolerance_deg"].to_numpy()
    assert len(tols) == 36
    tmin, tmed, tmax = float(tols.min()), float(np.median(tols)), float(tols.max())

    # Empirical inter-animal tolerance band across all 36 training splits
    ax.axhspan(tmin, tmax, color=fs.WASH, lw=0, zorder=0)
    ax.axhline(tmed, color=fs.SLATE, lw=0.9, ls=(0, (3, 1.8)), zorder=1)
    ax.text(-0.46, tmed + 1.2, f"Median split tol. ({tmed:.1f}°)", ha="left", va="bottom",
            fontsize=5.6, color=fs.SLATE, fontweight="medium")

    # Theoretical family-overlap thresholds eta* = Lambda(h)/4 on (ZT0, 12, 18)
    thresholds = [
        ("12°/h\n(Δ=3)", 12, 13.5, fs.VERMILLION),
        ("20°/h\n(Δ=5)", 20, 22.5, fs.VERMILLION),
        ("0, 30°/h\n(Δ=15)", 30, 45.0, fs.BLUE),
    ]
    for i, (label, rate, eta_star, colour) in enumerate(thresholds):
        ax.bar(i, eta_star, width=0.46, color=colour, alpha=0.84, edgecolor="none", zorder=3)
        ax.text(i, eta_star + 1.4, f"{eta_star:.1f}°", ha="center", va="bottom", fontsize=5.8,
                fontweight="bold", color=colour)
        record("d", kind="overlap_threshold", candidate_deg_h=rate, label=label.replace("\n", " "),
               eta_star_deg=eta_star, median_training_tolerance_deg=round(tmed, 4),
               splits_below_threshold=int((tols < eta_star).sum()))

    # Show all 36 individual training-split tolerances in a fourth column
    rng = np.random.default_rng(91218)
    dx = rng.uniform(-0.16, 0.16, len(tols))
    ax.scatter(3.0 + dx, tols, s=9.0, facecolor="white", edgecolor=fs.SLATE, lw=0.75, zorder=4)
    ax.plot([2.78, 3.22], [tmed, tmed], color=fs.INK, lw=1.4, zorder=5)
    for fold_idx, tol in enumerate(tols, start=1):
        record("d", kind="training_split_tolerance", fold=fold_idx, training_tolerance_deg=round(float(tol), 4))

    ax.set_xticks([0, 1, 2, 3], [t[0] for t in thresholds] + ["36 splits\n(emp. η)"])
    ax.set_xlim(-0.52, 3.52)
    ax.set_ylim(0, 56)
    ax.set_yticks([0, 15, 30, 45])
    ax.set_ylabel("Overlap limit η* or η (°)")
    ax.set_xlabel("Rival rate or empirical tolerance")
    ax.tick_params(axis="x", labelsize=5.9, pad=2.5)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 118 * fs.MM))
    a = fs.place(fig, 14, 9.5, 84, 39)
    b = fs.place(fig, 122, 9.5, 55, 39)
    c = fs.place(fig, 14, 80, 74, 28)
    d = fs.place(fig, 112, 80, 65, 28)
    panel_acceptance(a)
    panel_endpoints(b)
    panel_liver(c)
    panel_residuals(d)

    handles = [Line2D([], [], color=colour, ls=ls, marker=marker, ms=4.0, lw=1.3, mec="white", mew=.45,
                      label=label) for _, label, colour, ls, marker in RULES]
    handles += [Line2D([], [], ls="none", marker="^", ms=4.2, color=fs.VERMILLION, label="Named rival"),
                Patch(facecolor=fs.WASH, edgecolor="none", label="±2°/h around 15.1°/h")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(12 / 180, 1 - 57 / 118), ncols=2,
               handlelength=2.1, columnspacing=1.5, labelspacing=.28, fontsize=6.2)

    fs.panel(a, "a", "SCN compatible rate distributions (200 neurons/visit)", dx=-25)
    fs.panel(b, "b", "Named rivals vs. localization", dx=-52)
    fs.panel(c, "c", "Held-out mouse liver validation", dx=-25, dy=8)
    fs.panel(d, "d", "Overlap limits vs. inter-mouse tolerance", dx=-32, dy=8)
    fs.save(fig, HERE / "fig9-whole-domain.pdf", "Named-rival exclusion and whole-domain localization")
    with (HERE / "fig9-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(k for row in SOURCE for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(SOURCE)


if __name__ == "__main__":
    main()
