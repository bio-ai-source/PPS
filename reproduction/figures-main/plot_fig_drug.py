"""Fig. 7: information-aware timing for palbociclib-treated RPE1 cells, with within-visit bootstrap calibration.

Reads rpe1-biology/results/information-profiles.csv and drug-robustness/results (power-curves.csv,
window-twins.csv, cohort-bootstrap-valid.csv, arc-validity.csv); writes fig7-drug-design.pdf/.png and
fig7-source-data.csv in this folder.

    python figures-main/plot_fig_drug.py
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

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

ROB = PAPER / "drug-robustness" / "results"
BIO = PAPER / "rpe1-biology" / "results"
BOOT = "angle (studentized bootstrap)"
DELTA = "angle (delta method)"
SOURCE = []
DESIGNS = [  # (name in results, label, colour, marker, source table)
    ("Equal", "Equal spacing", fs.SLATE, "s", "pc"),
    ("Shifted", "Shifted (untreated plan)", fs.VERMILLION, "v", "pc"),
    ("Quarter turn, early", "Quarter turn", fs.ORANGE, "D", "pc"),
    ("Unweighted window, mirrored", "Unweighted window, mirrored twin", fs.PURPLE, "<", "tw"),
    ("Unweighted window", "Unweighted window", fs.PURPLE, ">", "tw"),
    ("PPS, untreated weights", "PPS, untreated weights", fs.SKY, "^", "pc"),
    ("PPS, treated weights", "PPS, treated weights", fs.BLUE, "o", "pc"),
]


def record(panel, **values):
    SOURCE.append(dict(panel=panel, **values))


def tables():
    pc = pd.read_csv(ROB / "power-curves.csv")
    tw = pd.read_csv(ROB / "window-twins.csv")
    plr = pd.read_csv(ROB / "plr-bootstrap.csv")
    return {"pc": pc, "tw": tw, "plr": plr}


def panel_designs(ax_info, ax_time, ax_out, t):
    info = pd.read_csv(BIO / "information-profiles.csv")
    for group, colour, label in (("0303 control", fs.MUTED, "untreated"), ("drug", fs.VERMILLION, "palbociclib")):
        s = info[info.group == group]
        ax_info.plot(s.window_time_h, s.per_cell_information, color=colour, lw=1.0, label=label)
        for x, y in zip(s.window_time_h[::3], s.per_cell_information[::3]):
            record("a", group=label, hours_after_window_start=round(float(x), 3), information_per_cell=float(y))
    ax_info.set_yscale("log")
    ax_info.set_ylim(5e-3, 100)
    ax_info.set_yticks([1e-2, 1, 100])
    ax_info.set_xlim(-0.15, 6.15)
    ax_info.set_xticks([0, 2, 4, 6], [])
    ax_info.set_ylabel("Information\nper cell")
    ax_info.legend(loc="lower left", fontsize=fs.SMALL_SIZE - .6, handlelength=1.2, ncols=2, columnspacing=.8)
    for i, (name, label, colour, marker, src) in enumerate(DESIGNS):
        tab = t[src]
        row = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == BOOT)].iloc[0]
        frames = [int(f) for f in row.frames.split()]
        times = [f / 12 for f in frames]
        ax_time.plot([0, 6], [i, i], color=fs.WASH, lw=4.0, solid_capstyle="butt", zorder=1)
        ax_time.plot(times, [i] * 3, ls="none", marker=marker, ms=3.4, color=colour, mec="white", mew=.3, zorder=3)
        plr = t["plr"]
        p = plr[(plr.design == name) & (plr.n == 24)].iloc[0]
        r = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == BOOT)].iloc[0]
        ax_out.plot(100 * p.both_excluded, i, marker=marker, ls="none", ms=3.4, color=colour, mec=colour, mew=.8, zorder=4)
        ax_out.plot(100 * r.both_excluded, i, marker=marker, ls="none", ms=3.4, color=colour, mfc="white", mec=colour,
                    mew=.8, zorder=4)
        ax_out.plot(100 * p.kept, i + .34, marker="|", ls="none", ms=4.2, color=colour, mew=1.1, zorder=4)
        for method, row in (("profile likelihood, bootstrap-calibrated", p), (BOOT, r)):
            record("b", design=label, visit_hours_after_window_start=" ".join(f"{v:.2f}" for v in times),
                   inference=method, percent_truth_kept=round(100 * row.kept, 2),
                   percent_both_aliases_excluded=round(100 * row.both_excluded, 2), psi60_per_cell=r.psi60_per_cell)
    for a in (ax_time, ax_out):
        a.set_ylim(len(DESIGNS) - .4, -.6)
    ax_time.set_xlim(-0.15, 6.15)
    ax_time.set_xticks([0, 2, 4, 6])
    ax_time.set_xlabel("Visit time after window start (h)")
    ax_time.set_yticks(range(len(DESIGNS)), [d[1] for d in DESIGNS])
    ax_time.tick_params(axis="y", length=0, labelsize=fs.SMALL_SIZE - .3)
    ax_time.spines["left"].set_visible(False)
    ax_out.set_yticks([])
    ax_out.spines["left"].set_visible(False)
    ax_out.set_xlim(-4, 104)
    ax_out.set_xticks([0, 50, 100])
    ax_out.set_xlabel("Replays (%)")


def panel_power(ax, t):
    plr = t["plr"]
    for name, label, colour, marker, _ in DESIGNS:
        s = plr[plr.design == name].sort_values("n")
        ax.plot(s.n, 100 * s.both_excluded, color=colour, marker=marker, ms=2.6, lw=.9,
                ls=(0, (1.5, 1.2)) if name.endswith("mirrored") else "-")
        for n, v, k in zip(s.n, s.both_excluded, s.kept):
            record("c", design=label, cells_per_visit=int(n), percent_both_aliases_excluded=round(100 * v, 2),
                   percent_truth_kept=round(100 * k, 2))
    ax.axhline(80, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    ax.set_xticks([6, 8, 12, 16, 20, 24])
    ax.set_xlim(5, 25)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Treated cells per visit")
    ax.set_ylabel("Reference kept, both aliases\nexcluded (%)")


def panel_bootstrap(ax):
    path = ROB / "cohort-bootstrap-plr.csv"
    b = pd.read_csv(path if path.exists() else ROB / "cohort-bootstrap-valid.csv")
    budgets = tuple(sorted(b.n.unique()))
    pairs = [("unweighted_window", "Unweighted window", fs.PURPLE),
             ("pps_untreated_weights", "PPS, untreated weights", fs.SKY),
             ("quarter_turn_early", "Quarter turn", fs.ORANGE)]
    for j, n in enumerate(budgets):
        x = b[b.n == n]
        for i, (key, label, colour) in enumerate(pairs):
            d = 100 * (x.pps_treated_weights_both - x[f"{key}_both"]).to_numpy()
            y = i + (j - .5) * .32
            lo, q1, med, q3, hi = np.percentile(d, [2.5, 25, 50, 75, 97.5])
            ax.plot([lo, hi], [y, y], color=colour, lw=.8)
            ax.plot([q1, q3], [y, y], color=colour, lw=3.0, solid_capstyle="butt", alpha=.75)
            ax.plot(med, y, marker="o" if n == budgets[-1] else "s", ms=3.0, color="white", mec=colour, mew=.9)
            record("d", comparison=f"PPS, treated weights minus {label}", cells_per_visit=n,
                   median_difference_points=round(float(med), 2), p2_5=round(float(lo), 2), p97_5=round(float(hi), 2),
                   share_cohorts_positive=round(float(np.mean(d > 0)), 3))
    ax.axvline(0, color=fs.MUTED, lw=.5)
    ax.set_yticks(range(len(pairs)), [f"vs {p[1]}" for p in pairs])
    ax.tick_params(axis="y", length=0, labelsize=fs.SMALL_SIZE - .3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(pairs) - .4, -.6)
    ax.set_xlabel("Treated-weight PPS minus alternative\n(percentage points, 200 resampled cohorts)")
    ax.legend(handles=[Line2D([], [], color=fs.INK, marker="s", mfc="white", ls="none", ms=3, label=f"{budgets[0]} cells"),
                       Line2D([], [], color=fs.INK, marker="o", mfc="white", ls="none", ms=3, label=f"{budgets[-1]} cells")],
              loc="lower right", fontsize=fs.SMALL_SIZE - .6, handlelength=.8, borderaxespad=.1)


def panel_validity(ax):
    a = pd.read_csv(ROB / "arc-validity.csv")
    a = a[(a.cohort.str.startswith("treated")) & (a.design == "PPS, treated weights")]
    styles = {DELTA: ("delta-method angle", fs.BLUE, "o", "-"),
              BOOT: ("studentized bootstrap", fs.GREEN, "^", "-"),
              "direction only (spatial sign)": ("spatial sign", fs.ORANGE, "D", (0, (3, 1.5))),
              "moment ellipse (Wald)": ("moment ellipse", fs.SLATE, "s", (0, (1.2, 1.2)))}
    for method, (label, colour, marker, ls) in styles.items():
        s = a[a.arc_method == method].sort_values("n")
        ax.plot(s.n, 100 * s.kept, color=colour, marker=marker, ms=2.6, lw=.9, ls=ls, label=label)
        for n, k, v in zip(s.n, s.kept, s.both_excluded):
            record("e", arc_method=label, cells_per_visit=int(n), percent_truth_kept=round(100 * k, 2),
                   percent_both_aliases_excluded=round(100 * v, 2))
    plr = pd.read_csv(ROB / "plr-bootstrap.csv")
    s = plr[plr.design == "PPS, treated weights"].sort_values("n")
    ax.plot(s.n, 100 * s.kept, color=fs.PURPLE, marker="o", ms=2.6, lw=1.1, label="profile likelihood (bootstrap)")
    for n, k, v in zip(s.n, s.kept, s.both_excluded):
        record("e", arc_method="profile likelihood, bootstrap-calibrated", cells_per_visit=int(n),
               percent_truth_kept=round(100 * k, 2), percent_both_aliases_excluded=round(100 * v, 2))
    ax.axhline(95, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    ax.set_xticks([6, 8, 12, 16, 24])
    ax.set_ylim(70, 101)
    ax.set_xlabel("Treated cells per visit")
    ax.set_ylabel("Reference kept (% of replays)")
    ax.legend(loc="lower right", fontsize=fs.SMALL_SIZE - .7, handlelength=1.6, borderaxespad=.1)


def main():
    fs.apply()
    t = tables()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 118 * fs.MM))
    info = fs.place(fig, 50, 8, 44, 12)
    times = fs.place(fig, 50, 22, 44, 38)
    out = fs.place(fig, 98, 22, 24, 38)
    power = fs.place(fig, 140, 8, 38, 52)
    boot = fs.place(fig, 34, 80, 56, 26)
    valid = fs.place(fig, 120, 76, 58, 30)
    panel_designs(info, times, out, t)
    panel_power(power, t)
    panel_bootstrap(boot)
    panel_validity(valid)
    fs.panel(info, "a", "Snapshot designs for palbociclib-treated cells", dx=-118)
    fs.panel(out, "b", "24 cells", dx=-8)
    fs.panel(power, "c", "Design-specific reference", dx=-32)
    fs.panel(boot, "d", "Resampling the 73 treated tracks", dx=-80)
    fs.panel(valid, "e", "Reference retention", dx=-30)
    fs.save(fig, HERE / "fig7-drug-design.pdf", "Planning snapshots of palbociclib-treated cells")
    fig.savefig(HERE / "fig7-drug-design.png", dpi=220)
    with (HERE / "fig7-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(k for row in SOURCE for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(SOURCE)


if __name__ == "__main__":
    main()
