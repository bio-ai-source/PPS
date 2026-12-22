"""Fig. 7: information-aware timing for palbociclib-treated RPE1 cells, with within-visit bootstrap calibration.

Reads rpe1-biology/results/information-profiles.csv and drug-robustness/results (power-curves.csv,
window-twins.csv, cohort-bootstrap-plr.csv, arc-validity.csv); writes fig7-drug-design.pdf and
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
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

ROB = PAPER / "drug-robustness" / "results"
BIO = PAPER / "rpe1-biology" / "results"
BOOT = "angle (studentized bootstrap)"
DELTA = "angle (delta method)"
SOURCE = []
DESIGNS = [
    ("Equal", "Equal spacing", fs.SLATE, "s", "pc"),
    ("Shifted", "Shifted (2 h 35 min)", fs.VERMILLION, "v", "pc"),
    ("Quarter turn, early", "Quarter turn (early)", fs.ORANGE, "D", "pc"),
    ("Unweighted window, mirrored", "Unweighted, mirrored twin", fs.PURPLE, "<", "tw"),
    ("Unweighted window", "Unweighted window", fs.PURPLE, ">", "tw"),
    ("PPS, untreated weights", "PPS, untreated weights", fs.SKY, "^", "pc"),
    ("PPS, treated weights", "PPS, treated weights", fs.BLUE, "o", "pc"),
]


def record(panel, **values):
    SOURCE.append(dict(panel=panel, **values))


def tables():
    return {
        "pc": pd.read_csv(ROB / "power-curves.csv"),
        "tw": pd.read_csv(ROB / "window-twins.csv"),
        "plr": pd.read_csv(ROB / "plr-bootstrap.csv"),
    }


def panel_designs(ax_info, ax_time, ax_out, t):
    fs.style_grid(ax_info, axis="y")
    info = pd.read_csv(BIO / "information-profiles.csv")
    for group, colour, label in (("0303 control", fs.MUTED, "Untreated"), ("drug", fs.VERMILLION, "Palbociclib")):
        s = info[info.group == group]
        ax_info.plot(s.window_time_h, s.per_cell_information, color=colour, lw=1.25, label=label, zorder=3)
        if group == "drug":
            ax_info.fill_between(s.window_time_h, 4e-4, s.per_cell_information, color=colour, alpha=0.08, lw=0, zorder=1)
        for x, y in zip(s.window_time_h[::3], s.per_cell_information[::3]):
            record("a", group=label, hours_after_window_start=round(float(x), 3), information_per_cell=float(y))
    ax_info.set_yscale("log")
    ax_info.set_ylim(4e-4, 3e3)
    ax_info.set_yticks([1e-3, 1, 1e3])
    ax_info.set_xlim(-0.2, 6.2)
    ax_info.set_xticks([0, 2, 4, 6], [])
    ax_info.set_ylabel("Info/cell")
    ax_info.legend(loc="upper right", fontsize=6.0, handlelength=1.1, borderaxespad=.1, labelspacing=.18)

    fs.style_grid(ax_out, axis="x")
    for i, (name, label, colour, marker, src) in enumerate(DESIGNS):
        tab = t[src]
        row = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == BOOT)].iloc[0]
        frames = [int(f) for f in row.frames.split()]
        times = [f / 12 for f in frames]
        ax_time.plot([0, 6], [i, i], color=fs.WASH, lw=5.0, solid_capstyle="round", zorder=1)
        ax_time.plot(times, [i] * 3, ls="none", marker=marker, ms=4.2, color=colour, mec="white", mew=.45, zorder=3)

        plr = t["plr"]
        p = plr[(plr.design == name) & (plr.n == 24)].iloc[0]
        r = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == BOOT)].iloc[0]
        p_val = 100 * p.both_excluded
        r_val = 100 * r.both_excluded
        ax_out.barh(i, p_val, height=0.52, color=colour, alpha=0.28 if name != "PPS, treated weights" else 0.85,
                    edgecolor=colour, lw=0.65, zorder=2)
        ax_out.plot(r_val, i, marker=marker, ls="none", ms=3.8, mfc="white", mec=colour, mew=.95, zorder=4, clip_on=False)
        ax_out.text(max(p_val, r_val) + 6.5, i, f"{np.floor(p_val * 10 + 0.500001) / 10:.1f}%", va="center", ha="left", fontsize=6.0,
                    fontweight="bold" if name == "PPS, treated weights" else "normal",
                    color=fs.BLUE if name == "PPS, treated weights" else fs.INK)
        for method, row_m in (("profile likelihood, bootstrap-calibrated", p), (BOOT, r)):
            record("b", design=label, visit_hours_after_window_start=" ".join(f"{v:.2f}" for v in times),
                   inference=method, percent_truth_kept=round(100 * row_m.kept, 2),
                   percent_both_aliases_excluded=round(100 * row_m.both_excluded, 2), psi60_per_cell=r.psi60_per_cell)

    for a in (ax_time, ax_out):
        a.set_ylim(len(DESIGNS) - .4, -.6)
    ax_time.set_xlim(-0.2, 6.2)
    ax_time.set_xticks([0, 2, 4, 6])
    ax_time.set_xlabel("Visit time after window start (h)")
    ax_time.set_yticks(range(len(DESIGNS)), [d[1] for d in DESIGNS])
    for idx, tick in enumerate(ax_time.get_yticklabels()):
        if idx == len(DESIGNS) - 1:
            tick.set_fontweight("bold")
            tick.set_color(fs.BLUE)
    ax_time.tick_params(axis="y", length=0, pad=3)
    ax_time.spines["left"].set_visible(False)

    ax_out.set_yticks([])
    ax_out.spines["left"].set_visible(False)
    ax_out.set_xlim(0, 126)
    ax_out.set_xticks([0, 50, 100])
    ax_out.set_xlabel("Joint success, n = 24 (%)")
    ax_out.legend(handles=[
        Patch(facecolor=fs.BLUE, alpha=0.75, edgecolor=fs.BLUE, lw=0.6, label="Profile set"),
        Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec=fs.INK, mew=.9, label="Bootstrap arcs"),
    ], loc="lower left", bbox_to_anchor=(-0.06, 1.03), handlelength=1.0, handletextpad=.35,
       borderaxespad=0, labelspacing=.22, fontsize=6.1)


def panel_power(ax, t):
    fs.style_grid(ax, axis="y")
    ax.axhspan(80, 104, color=fs.WASH, lw=0, zorder=0)
    plr = t["plr"]
    for name, label, colour, marker, _ in DESIGNS:
        s = plr[plr.design == name].sort_values("n")
        ax.plot(s.n, 100 * s.both_excluded, color=colour, marker=marker, ms=3.8, mec="white", mew=.45,
                lw=1.45 if name == "PPS, treated weights" else 1.1,
                ls=(0, (1.6, 1.3)) if name.endswith("mirrored") else "-", zorder=4 if name == "PPS, treated weights" else 3)
        for n, v, k in zip(s.n, s.both_excluded, s.kept):
            record("c", design=label, cells_per_visit=int(n), percent_both_aliases_excluded=round(100 * v, 2),
                   percent_truth_kept=round(100 * k, 2))
    ax.axhline(80, color=fs.MUTED, lw=.65, ls=(0, (2, 1.5)), zorder=1)
    ax.text(5.4, 81.8, "80%", fontsize=6.1, color=fs.MUTED, va="bottom")
    ax.set_xticks([6, 8, 12, 16, 20, 24])
    ax.set_xlim(5, 25)
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Treated cells per visit")
    ax.set_ylabel("Reference kept, both rivals\nexcluded (%)")


def panel_bootstrap(ax):
    fs.style_grid(ax, axis="x")
    ax.axvspan(0, 78, color=fs.WASH, alpha=0.55, lw=0, zorder=0)
    path = ROB / "cohort-bootstrap-plr.csv"
    b = pd.read_csv(path if path.exists() else ROB / "cohort-bootstrap-valid.csv")
    budgets = tuple(sorted(b.n.unique()))
    pairs = [
        ("unweighted_window", "Unweighted window", fs.PURPLE),
        ("pps_untreated_weights", "PPS, untreated weights", fs.SKY),
        ("quarter_turn_early", "Quarter turn", fs.ORANGE),
    ]
    for j, n in enumerate(budgets):
        x = b[b.n == n]
        for i, (key, label, colour) in enumerate(pairs):
            d = 100 * (x.pps_treated_weights_both - x[f"{key}_both"]).to_numpy()
            y = i + (j - .5) * .32
            lo, q1, med, q3, hi = np.percentile(d, [2.5, 25, 50, 75, 97.5])
            ax.plot([lo, hi], [y, y], color=colour, lw=1.0, zorder=2)
            ax.plot([q1, q3], [y, y], color=colour, lw=4.0, solid_capstyle="round", alpha=.78, zorder=3)
            ax.plot(med, y, marker="o" if n == budgets[-1] else "s", ms=3.6, color="white", mec=colour,
                    mew=1.0, zorder=4)
            if n == budgets[-1]:
                pct_pos = 100 * float(np.mean(d > 0))
                ax.text(hi + 2.0, y, f"+{med:.1f} pp ({pct_pos:.1f}%>0)", va="center", ha="left",
                        fontsize=5.8, color=fs.SLATE)
            record("d", comparison=f"PPS, treated weights minus {label}", cells_per_visit=n,
                   median_difference_points=round(float(med), 2), p2_5=round(float(lo), 2), p97_5=round(float(hi), 2),
                   share_cohorts_positive=round(float(np.mean(d > 0)), 3))
    ax.axvline(0, color=fs.INK, lw=.75, ls=(0, (2, 1.5)), zorder=1)
    ax.set_yticks(range(len(pairs)), [f"vs. {p[1]}" for p in pairs])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-8, 102)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_ylim(len(pairs) - .35, -1.1)
    ax.set_xlabel("Treated-weight PPS minus alternative (pp, 200 cohorts)")
    ax.legend(handles=[
        Line2D([], [], color=fs.INK, marker="s", mfc="white", ls="none", ms=3.4, mew=.9, label=f"{budgets[0]} cells"),
        Line2D([], [], color=fs.INK, marker="o", mfc="white", ls="none", ms=3.4, mew=.9, label=f"{budgets[-1]} cells"),
    ], loc="upper right", fontsize=6.1, handlelength=.8, borderaxespad=.15, ncols=2, columnspacing=.8)


def panel_validity(ax):
    fs.style_grid(ax, axis="y")
    ax.axhspan(95, 102, color=fs.WASH, lw=0, zorder=0)
    a = pd.read_csv(ROB / "arc-validity.csv")
    a = a[(a.cohort.str.startswith("treated")) & (a.design == "PPS, treated weights")]
    styles = {
        DELTA: ("Delta-method angle", fs.VERMILLION, "o", "-"),
        BOOT: ("Studentized bootstrap", fs.GREEN, "^", "-"),
        "direction only (spatial sign)": ("Spatial sign", fs.ORANGE, "D", (0, (3, 1.5))),
        "moment ellipse (Wald)": ("Moment ellipse", fs.SLATE, "s", (0, (1.4, 1.2))),
    }
    for method, (label, colour, marker, ls) in styles.items():
        s = a[a.arc_method == method].sort_values("n")
        ax.plot(s.n, 100 * s.kept, color=colour, marker=marker, ms=3.6, mec="white", mew=.4,
                lw=1.15, ls=ls, label=label, zorder=3)
        for n, k, v in zip(s.n, s.kept, s.both_excluded):
            record("e", arc_method=label, cells_per_visit=int(n), percent_truth_kept=round(100 * k, 2),
                   percent_both_aliases_excluded=round(100 * v, 2))
    plr = pd.read_csv(ROB / "plr-bootstrap.csv")
    s = plr[plr.design == "PPS, treated weights"].sort_values("n")
    ax.plot(s.n, 100 * s.kept, color=fs.BLUE, marker="o", ms=4.0, mec="white", mew=.45,
            lw=1.45, label="Profile likelihood (bootstrap)", zorder=4)
    for n, k, v in zip(s.n, s.kept, s.both_excluded):
        record("e", arc_method="profile likelihood, bootstrap-calibrated", cells_per_visit=int(n),
               percent_truth_kept=round(100 * k, 2), percent_both_aliases_excluded=round(100 * v, 2))
    ax.axhline(95, color=fs.MUTED, lw=.65, ls=(0, (2, 1.5)), zorder=1)
    ax.set_xticks([6, 8, 12, 16, 24])
    ax.set_xlim(5.2, 24.8)
    ax.set_ylim(72, 101.8)
    ax.set_xlabel("Treated cells per visit")
    ax.set_ylabel("Reference retained (%)")
    ax.legend(loc="lower right", fontsize=6.1, handlelength=1.5, borderaxespad=.15, labelspacing=.22)


def main():
    fs.apply()
    t = tables()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 126 * fs.MM))
    info = fs.place(fig, 44, 9, 43, 16)
    times = fs.place(fig, 44, 27.5, 43, 38)
    out = fs.place(fig, 95, 27.5, 30, 38)
    power = fs.place(fig, 139, 9, 39, 56.5)
    boot = fs.place(fig, 34, 84, 64, 29)
    valid = fs.place(fig, 118, 84, 60, 29)

    panel_designs(info, times, out, t)
    panel_power(power, t)
    panel_bootstrap(boot)
    panel_validity(valid)

    fs.panel(info, "a", "Palbociclib information & schedules", dx=-108)
    fs.panel(out, "b", "Outcome (n = 24)", dx=-12, dy=52.5)
    fs.panel(power, "c", "Joint success by cell budget", dx=-32)
    fs.panel(boot, "d", "Cohort-bootstrap paired gains (73 tracks)", dx=-80)
    fs.panel(valid, "e", "Reference retention by inference method", dx=-30)
    fs.save(fig, HERE / "fig7-drug-design.pdf", "Planning snapshots of palbociclib-treated cells")
    with (HERE / "fig7-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(k for row in SOURCE for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(SOURCE)


if __name__ == "__main__":
    main()
