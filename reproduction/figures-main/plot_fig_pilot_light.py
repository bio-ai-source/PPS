"""Fig. 6: planning inputs without a dense pilot, calibrated predictions and when weighting matters.

Reads pilot-light/results (ladder-rules.csv, conformal-intervals.csv, rule-comparison.csv) and
seq-circadian/results (planning-mean-information.csv, design-replays.csv.gz); writes fig6-pilot-light.pdf/.png
and fig6-source-data.csv in this folder.

    python figures-main/plot_fig_pilot_light.py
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

LIGHT = PAPER / "pilot-light" / "results"
CIRC = PAPER / "seq-circadian" / "results"
SOURCE = []


def record(panel, **values):
    SOURCE.append(dict(panel=panel, **values))


def panel_ladder(ax):
    lad = pd.read_csv(LIGHT / "ladder-rules.csv", dtype={"acquisition": str})
    lad = lad[(lad.origin == 6) & (lad.n == 50) & (lad.tolerance == "historical")]
    ta = pd.read_csv(LIGHT / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    ta = ta[(ta.origin == 6) & (ta.n == 50) & (ta.rule == "history, tolerance-aware")]
    rules = [("equal", "Equal\n(0, 3, 6 h)", fs.SLATE, "s"),
             ("shifted", "Shifted\n(2 h 35 min)", fs.VERMILLION, "v"),
             ("prior only", "Rate range\nonly", fs.PURPLE, "D"),
             ("historical", "History\nonly", fs.GREEN, "^"),
             ("history tolerance-aware", "History,\ntol.-aware", fs.GREEN, "v"),
             ("snapshot pilot", "60 fixed\npilot cells", fs.ORANGE, "P"),
             ("dense pilot", "Dense 20%\npilot", fs.BLUE, "o")]
    rng = np.random.default_rng(3)
    for i, (rule, label, colour, marker) in enumerate(rules):
        src = ta if rule == "history tolerance-aware" else lad[lad.rule == rule]
        v = 100 * src.sort_values("acquisition").kept_excl_both.to_numpy()
        x = i + rng.uniform(-.18, .18, len(v))
        ax.plot(x, v, ls="none", marker=marker, ms=2.6, color=colour, alpha=.75, mec="none")
        ax.plot([i - .3, i + .3], [np.median(v)] * 2, color=fs.INK, lw=1.1)
        for a, value in zip(sorted(lad.acquisition.unique()), v):
            record("a", rule=rule, acquisition=a, percent_kept_both_excluded=round(value, 2))
    ax.set_xticks(range(len(rules)), [r[1] for r in rules], fontsize=fs.SMALL_SIZE - .8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Reference kept, both rivals\nexcluded (% of replays)")
    ax.text(3.0, 6, "no target pilot", ha="center", fontsize=fs.SMALL_SIZE - .6, color=fs.MUTED)
    ax.annotate("", xy=(1.6, 2.5), xytext=(4.4, 2.5),
                arrowprops=dict(arrowstyle="-", color=fs.FAINT, lw=.6))


def panel_tolerance(ax):
    lad = pd.read_csv(LIGHT / "ladder-rules.csv", dtype={"acquisition": str})
    lad = lad[(lad.n == 50) & (lad.rule == "historical")]
    sources = [("none", "none"), ("generic 10 deg", "generic\n10°"), ("historical", "other\nexperiments"),
               ("dense pilot", "dense\npilot")]
    for j, (origin, colour, label) in enumerate(((6, fs.BLUE, "window from 30 min"), (0, fs.VERMILLION, "window from mitosis"))):
        for i, (tol, _) in enumerate(sources):
            v = 100 * lad[(lad.origin == origin) & (lad.tolerance == tol)].kept.to_numpy()
            x = i + (j - .5) * .28
            ax.plot([x, x], [v.min(), v.max()], color=colour, lw=.8, alpha=.6)
            ax.plot(x, np.median(v), marker="o" if j == 0 else "s", ms=3.2, color=colour, mec="white", mew=.3,
                    label=label if i == 0 else None)
            record("b", origin_min=origin * 5, tolerance=tol, median_percent_truth_kept=round(float(np.median(v)), 2),
                   min_percent=round(float(v.min()), 2), max_percent=round(float(v.max()), 2))
    ax.axhline(95, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    ax.set_xticks(range(len(sources)), [s[1] for s in sources], fontsize=fs.SMALL_SIZE - .5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Reference kept (% of replays)")
    ax.set_xlabel("Declared angular tolerance", labelpad=1.5)
    ax.legend(loc="lower right", fontsize=fs.SMALL_SIZE - .6, handlelength=1.0)


def panel_conformal(ax):
    c = pd.read_csv(LIGHT / "conformal-intervals.csv")
    c = c[c.predictor == "pilot-bootstrap mean"]
    events = [("kept", "ref.\nkept"), ("kept_excl_up", "+60\nexcl."), ("kept_excl_lo", "−60\nexcl."),
              ("kept_excl_both", "both\nexcl.")]
    for j, (subset, marker, label) in enumerate((("n=50, schedules other than equal", "o", "50 cells"),
                                                 ("n=100, all schedules", "s", "100 cells"))):
        for i, (event, _) in enumerate(events):
            r = c[(c.subset == subset) & (c.event == event)].iloc[0]
            x = i + (j - .5) * .3
            ax.plot([x, x], [100 * r.bootstrap_interval_coverage, 100 * r.conformal_normalized_coverage],
                    color=fs.FAINT, lw=.8, zorder=1)
            ax.plot(x, 100 * r.bootstrap_interval_coverage, marker=marker, ms=3.2, color=fs.SLATE, mfc="white",
                    mew=.8, zorder=2)
            ax.plot(x, 100 * r.conformal_normalized_coverage, marker=marker, ms=3.2, color=fs.BLUE, zorder=3)
            record("c", budget=label, event=event, bootstrap_interval_coverage=round(100 * r.bootstrap_interval_coverage, 1),
                   conformal_coverage=round(100 * r.conformal_normalized_coverage, 1),
                   conformal_mean_width=round(100 * r.conformal_normalized_mean_width, 1))
    ax.axhline(90, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    ax.set_xticks(range(len(events)), [e[1] for e in events], fontsize=fs.SMALL_SIZE - .5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(30, 122)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_ylabel("Empirical interval coverage\n(% of experiments)")
    ax.legend(handles=[Line2D([], [], color=fs.SLATE, marker="o", mfc="white", ls="none", ms=3.2, label="pilot bootstrap"),
                       Line2D([], [], color=fs.BLUE, marker="o", ls="none", ms=3.2, label="calibrated")],
              loc="upper left", fontsize=fs.SMALL_SIZE - .8, handlelength=.8, ncols=2, columnspacing=.6,
              borderaxespad=.1)


def panel_scn_information(ax):
    c = pd.read_csv(CIRC / "planning-mean-information.csv")
    t = c.time.to_numpy()
    p = c.p_cell.to_numpy()
    pps = {14, 18, 54}
    blind = {14, 22, 58}
    for ti, pi in zip(t, p):
        colour = fs.BLUE if ti in pps else (fs.VERMILLION if ti in blind - pps else fs.FAINT)
        ax.bar(ti, pi, width=2.6, color=colour, edgecolor="none")
        record("d", circadian_time=int(ti), information_per_cell=round(float(pi), 5))
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 30)
    ax.set_xticks(t, [f"{v}" for v in t], fontsize=fs.SMALL_SIZE - .7)
    ax.set_xlabel("Collection (circadian time, h)")
    ax.set_ylabel("Pilot mean-direction\ninformation per cell")
    ax.legend(handles=[Line2D([], [], color=fs.BLUE, lw=4, label="in the PPS schedule (CT14, 18, 54)"),
                       Line2D([], [], color=fs.VERMILLION, lw=4, label="only in the weight-blind optimum")],
              loc="upper left", fontsize=fs.SMALL_SIZE - .8, handlelength=1.0, borderaxespad=.1)


def panel_scn_budget(ax):
    d = pd.read_csv(CIRC / "design-replays.csv.gz")
    d = d[(d.signal == "mean") & (d.tolerance == "declared") & (d.K == 3)]
    lines = [("14-18-54", "PPS, information-weighted", fs.BLUE, "o", "-"),
             ("14-34-54", "best equispaced (every 20 h)", fs.SLATE, "s", (0, (4, 2))),
             ("14-22-58", "weight-blind optimum", fs.VERMILLION, "v", "-"),
             ("14-50-58", "its mirrored twin", fs.VERMILLION, "^", (0, (1.2, 1.4)))]
    for sched, label, colour, marker, ls in lines:
        s = d[d.schedule == sched].sort_values("n")
        ax.plot(s.n, 100 * s["observed excl all"], color=colour, marker=marker, ms=2.8, lw=1.0, ls=ls,
                label=f"CT{sched.replace('-', ', ')}: {label}")
        for n, v in zip(s.n, s["observed excl all"]):
            record("e", schedule="CT" + sched, rule=label, neurons_per_collection=int(n),
                   percent_all_rivals_excluded=round(100 * v, 2))
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_ylim(-4, 150)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Neurons per collection")
    ax.set_ylabel("Reference kept, four rivals\nexcluded (% of replays)")
    ax.legend(loc="upper left", fontsize=fs.SMALL_SIZE - .9, handlelength=1.8, borderaxespad=.1)


def panel_comparison(ax):
    r = pd.read_csv(LIGHT / "rule-comparison.csv")
    settings = list(dict.fromkeys(r.setting))
    short = {settings[0]: "RPE1 live imaging,\n9 acquisitions", settings[1]: "RPE1 + palbociclib\n(73 tracks)",
             settings[2]: "Mouse SCN\nDrop-seq", settings[3]: "RPE1 scEU-seq\nemulation",
             settings[4]: "RPE1-calibrated\nrate range", settings[5]: "Four-visit benchmark,\nfast relaxation"}
    for i, s in enumerate(settings):
        g = r[r.setting == s]
        twins = g[g.family == "weight-blind twin"].success_percent
        eq = g[g.family == "equal"].success_percent.iloc[0]
        pps = g[g.family == "PPS"].success_percent.max()
        ax.plot([twins.min(), twins.max()], [i, i], color=fs.VERMILLION, lw=2.2, alpha=.35, solid_capstyle="butt")
        ax.plot(twins, [i] * len(twins), ls="none", marker="|", ms=6, mew=1.1, color=fs.VERMILLION)
        ax.plot(eq, i, ls="none", marker="s", ms=3.4, color=fs.SLATE)
        ax.plot(pps, i, ls="none", marker="o", ms=4.0, color=fs.BLUE, mec="white", mew=.3)
        record("f", setting=s, equal_spacing=eq, weight_blind_twins=";".join(f"{v:.2f}" for v in twins),
               pps_information_weighted=pps)
    ax.set_yticks(range(len(settings)), [short[s] for s in settings], fontsize=fs.SMALL_SIZE - .6)
    ax.set_ylim(len(settings) - .4, -.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Successful experiments (%)")
    ax.legend(handles=[Line2D([], [], color=fs.SLATE, marker="s", ls="none", ms=3.4, label="equal spacing"),
                       Line2D([], [], color=fs.VERMILLION, marker="|", ls="-", lw=2.2, alpha=.6, ms=6, mew=1.1,
                              label="weight-blind optimum and its tied twins"),
                       Line2D([], [], color=fs.BLUE, marker="o", ls="none", ms=4, label="PPS, information-weighted")],
              loc="lower left", bbox_to_anchor=(-0.62, 1.01), fontsize=fs.SMALL_SIZE - .7, handlelength=1.4, ncols=1,
              borderaxespad=.1)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 128 * fs.MM))
    a = fs.place(fig, 16, 9, 66, 38)
    b = fs.place(fig, 98, 9, 36, 38)
    c = fs.place(fig, 150, 9, 28, 38)
    d = fs.place(fig, 16, 72, 40, 40)
    e = fs.place(fig, 74, 72, 40, 40)
    f = fs.place(fig, 149, 84, 29, 28)
    panel_ladder(a)
    panel_tolerance(b)
    panel_conformal(c)
    panel_scn_information(d)
    panel_scn_budget(e)
    panel_comparison(f)
    fs.panel(a, "a", "RPE1: planning inputs and destructive success (n = 50)", dx=-30)
    fs.panel(b, "b", "Coverage under curvature", dx=-26)
    fs.panel(c, "c", "Empirical calibration", dx=-30)
    fs.panel(d, "d", "SCN pilot information", dx=-30)
    fs.panel(e, "e", "SCN: three-collection designs", dx=-30)
    fs.panel(f, "f", "Six settings", dx=-62, dy=46)
    fs.save(fig, HERE / "fig6-pilot-light.pdf", "Planning destructive snapshots with little or no pilot data")
    fig.savefig(HERE / "fig6-pilot-light.png", dpi=220)
    with (HERE / "fig6-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(k for row in SOURCE for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(SOURCE)


if __name__ == "__main__":
    main()
