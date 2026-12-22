"""Fig. 6: planning inputs without a dense pilot and when information weighting matters.

Reads pilot-light/results (ladder-rules.csv, ladder-tolerance-aware.csv, rule-comparison.csv) and
seq-circadian/results (planning-mean-information.csv, design-replays.csv.gz); writes fig6-pilot-light.pdf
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
    fs.style_grid(ax, axis="y")
    lad = pd.read_csv(LIGHT / "ladder-rules.csv", dtype={"acquisition": str})
    lad = lad[(lad.origin == 6) & (lad.n == 50) & (lad.tolerance == "historical")]
    ta = pd.read_csv(LIGHT / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    ta = ta[(ta.origin == 6) & (ta.n == 50) & (ta.rule == "history, tolerance-aware")]
    rules = [
        ("equal", "Equal", fs.SLATE, "s"),
        ("shifted", "Shifted", fs.VERMILLION, "v"),
        ("prior only", "Analytic\nPPS", fs.BLUE, "D"),
        ("history tolerance-aware", "History,\ntol.-aware", fs.GREEN, "v"),
        ("snapshot pilot", "Snapshot\npilot", fs.ORANGE, "P"),
    ]
    ax.axvspan(1.55, 3.45, color=fs.WASH, lw=0, zorder=0)
    rng = np.random.default_rng(3)
    for i, (rule, label, colour, marker) in enumerate(rules):
        src = ta if rule == "history tolerance-aware" else lad[lad.rule == rule]
        v = 100 * src.sort_values("acquisition").kept_excl_both.to_numpy()
        x = i + rng.uniform(-.17, .17, len(v))
        ax.plot(x, v, ls="none", marker=marker, ms=3.3, color=colour, alpha=.84, mec="white", mew=0.35, zorder=3)
        med = float(np.median(v))
        ax.plot([i - .30, i + .30], [med] * 2, color=fs.INK, lw=1.45, zorder=4)
        if i >= 2:
            ax.text(i, 48, f"{np.floor(med * 10 + 0.500001) / 10:.1f}%", ha="center", va="center", fontsize=6.0,
                    fontweight="bold", color=colour)
        for a, value in zip(sorted(lad.acquisition.unique()), v):
            record("a", rule=rule, acquisition=a, percent_kept_both_excluded=round(value, 2))
    ax.set_xticks(range(len(rules)), [r[1] for r in rules])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, len(rules) - 0.45)
    ax.set_ylim(-5, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Reference kept, both rivals\nexcluded (% of replays)")
    ax.text(2.5, 12, "No target pilot", ha="center", va="center", fontsize=6.3,
            fontweight="bold", color=fs.BLUE)


def panel_tolerance(ax):
    fs.style_grid(ax, axis="y")
    ax.axhspan(95, 106, color=fs.WASH, lw=0, zorder=0)
    lad = pd.read_csv(LIGHT / "ladder-rules.csv", dtype={"acquisition": str})
    lad = lad[(lad.n == 50) & (lad.rule == "historical")]
    sources = [("none", "None"), ("generic 10 deg", "10°"), ("historical", "Hist."),
               ("dense pilot", "Pilot")]
    for j, (origin, colour, label) in enumerate(((6, fs.BLUE, "From 30 min"), (0, fs.VERMILLION, "From mitosis"))):
        for i, (tol, _) in enumerate(sources):
            v = 100 * lad[(lad.origin == origin) & (lad.tolerance == tol)].kept.to_numpy()
            x = i + (j - .5) * .28
            ax.plot([x, x], [v.min(), v.max()], color=colour, lw=1.0, alpha=.75, zorder=2)
            ax.plot(x, np.median(v), marker="o" if j == 0 else "s", ms=3.8, color=colour, mec="white", mew=.45,
                    label=label if i == 0 else None, zorder=3)
            record("b", origin_min=origin * 5, tolerance=tol, median_percent_truth_kept=round(float(np.median(v)), 2),
                   min_percent=round(float(v.min()), 2), max_percent=round(float(v.max()), 2))
    ax.axhline(95, color=fs.MUTED, lw=.65, ls=(0, (2, 1.5)), zorder=1)
    ax.set_xticks(range(len(sources)), [s[1] for s in sources])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-5, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Reference kept (%)")
    ax.set_xlabel("Angular tolerance", labelpad=2.5)
    ax.legend(loc="lower right", fontsize=6.1, handlelength=.9, borderaxespad=.15, labelspacing=.2)


def panel_scn_information(ax):
    fs.style_grid(ax, axis="y")
    c = pd.read_csv(CIRC / "planning-mean-information.csv")
    t = c.time.to_numpy()
    p = c.p_cell.to_numpy()
    pps = {14, 18, 54}
    blind = {14, 22, 58}
    ax.fill_between(t, 5e-4, p, color=fs.WASH, lw=0, zorder=0)
    ax.plot(t, p, color=fs.MUTED, lw=.9, zorder=2)
    for ti, pi in zip(t, p):
        if ti in pps:
            style = dict(marker="o", color=fs.BLUE, ms=4.8)
        elif ti in blind:
            style = dict(marker="v", color=fs.VERMILLION, ms=5.0)
        else:
            style = dict(marker="o", color=fs.SLATE, ms=3.2, alpha=0.65)
        ax.plot(ti, pi, ls="none", mec="white", mew=.45, zorder=3, **style)
        record("c", circadian_time=int(ti), information_per_cell=round(float(pi), 5))
    ax.annotate("746×\nrange", xy=(58, 0.002), xytext=(45, 0.004), fontsize=6.1, fontweight="bold",
                color=fs.VERMILLION, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=fs.VERMILLION, lw=.7, mutation_scale=5))
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 40)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xlim(11, 61)
    ax.set_xticks(t[::2], [f"{v}" for v in t[::2]])
    ax.set_xlabel("Collection (circadian time, h)")
    ax.set_ylabel("Pilot mean-direction\ninformation per cell")
    ax.legend(handles=[
        Line2D([], [], color=fs.BLUE, marker="o", ls="none", ms=4.4, label="PPS (CT14, 18, 54)"),
        Line2D([], [], color=fs.VERMILLION, marker="v", ls="none", ms=4.6, label="Unweighted only (CT22, 58)"),
    ], loc="upper left", fontsize=6.1, handlelength=.9, borderaxespad=.12)


def panel_scn_budget(ax):
    fs.style_grid(ax, axis="y")
    d = pd.read_csv(CIRC / "design-replays.csv.gz")
    d = d[(d.signal == "mean") & (d.tolerance == "declared") & (d.K == 3)]
    lines = [
        ("14-18-54", "PPS", fs.BLUE, "o", "-"),
        ("14-34-54", "20-h (CT14 start)", fs.SLATE, "s", (0, (4, 2))),
        ("14-22-58", "Unweighted", fs.VERMILLION, "v", "-"),
        ("14-50-58", "Mirror", fs.VERMILLION, "^", (0, (1.4, 1.4))),
    ]
    for sched, label, colour, marker, ls in lines:
        s = d[d.schedule == sched].sort_values("n")
        ax.plot(s.n, 100 * s["observed excl all"], color=colour, marker=marker, ms=3.8, mec="white",
                mew=0.45, lw=1.3, ls=ls, label=label, zorder=3)
        for n, v in zip(s.n, s["observed excl all"]):
            record("d", schedule="CT" + sched, rule=label, neurons_per_collection=int(n),
                   percent_all_rivals_excluded=round(100 * v, 2))
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_ylim(-5, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Neurons per collection")
    ax.set_ylabel("Reference kept, four rivals\nexcluded (%)")
    ax.legend(loc="upper left", fontsize=6.1, handlelength=1.5, borderaxespad=.12, handletextpad=.35,
              labelspacing=.22)


def panel_comparison(ax):
    fs.style_grid(ax, axis="x")
    r = pd.read_csv(LIGHT / "rule-comparison.csv")
    raw_settings = list(dict.fromkeys(r.setting))
    order_idx = [5, 4, 0, 1, 2, 3]
    settings = [raw_settings[idx] for idx in order_idx]
    short = {
        raw_settings[5]: "4-visit sim. (λ=1.6)",
        raw_settings[4]: "RPE1-cal. sim.",
        raw_settings[0]: "RPE1 imaging",
        raw_settings[1]: "RPE1 + palbo.",
        raw_settings[2]: "Mouse SCN",
        raw_settings[3]: "RPE1 scEU-seq",
    }
    for i, s in enumerate(settings):
        g = r[(r.setting == s) & (r.plotted_in_6e == 1)]
        methods = g[g.family.isin(["PPS", "Forecast"])]
        ties = g[g.family == "weight-blind twin"]
        eq = g.loc[g.family == "equal", "success_percent"].item()
        # Overlay only values from the same setting and the same tie criterion.
        groups = list(ties.groupby("tie_group", sort=False))
        for j, (criterion, part) in enumerate(groups):
            y = i + .18 + (j - (len(groups)-1)/2)*.245
            vals = part.success_percent
            ax.plot([vals.min(),vals.max()], [y,y], color=fs.VERMILLION, lw=2.15,
                    alpha=.32, solid_capstyle="round", zorder=1)
            ax.plot(vals, [y]*len(vals), ls="none", marker="|", ms=3.25, mew=1,
                    color=fs.VERMILLION, zorder=2)
        ax.plot(eq, i-.18, ls="none", marker="s", ms=3.3, color=fs.SLATE, mec="white", mew=.35, zorder=3)
        # Keep every method. The horizontal coordinate is the observed percentage.
        values = methods.success_percent.to_numpy()
        ax.plot([values.min(), values.max()], [i-.18]*2, color=fs.BLUE, lw=1.2, alpha=.55, zorder=3)
        ax.plot(values, np.full(len(values), i-.18), ls="none", marker="o", ms=3.4,
                color=fs.BLUE, mec="white", mew=.35, zorder=4)
        for row in g.itertuples():
            record("e", setting=s, family=row.family, rule=row.rule, schedule=row.schedule,
                   tie_group="" if pd.isna(row.tie_group) else row.tie_group, success_percent=row.success_percent)
    ax.set_yticks(range(len(settings)), [short[s] for s in settings])
    ax.set_ylim(len(settings) - .4, -.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-4, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Success (%)")
    ax.legend(handles=[
        Line2D([], [], color=fs.SLATE, marker="s", ls="none", ms=3.6, label="Equal"),
        Line2D([], [], color=fs.VERMILLION, marker="|", ls="-", lw=3.0, alpha=.55, ms=5.5, mew=1.1,
               label="Tied designs"),
        Line2D([], [], color=fs.BLUE, marker="o", ls="none", ms=4.2, label="PPS or forecast"),
    ], loc="lower left", bbox_to_anchor=(-0.62, 1.02), fontsize=6.0, handlelength=1.1, ncols=3,
       columnspacing=.75, handletextpad=.25, borderaxespad=.1)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 118 * fs.MM))
    a = fs.place(fig, 15, 9, 92, 39)
    b = fs.place(fig, 124, 9, 53, 39)
    c = fs.place(fig, 15, 68, 37, 38)
    d = fs.place(fig, 67, 68, 38, 38)
    e = fs.place(fig, 141, 75, 36, 31)

    panel_ladder(a)
    panel_tolerance(b)
    panel_scn_information(c)
    panel_scn_budget(d)
    panel_comparison(e)

    fs.panel(a, "a", "RPE1 planning inputs (n = 50 per visit)", dx=-28)
    fs.panel(b, "b", "Retention under curvature", dx=-28)
    fs.panel(c, "c", "SCN pilot information", dx=-28)
    fs.panel(d, "d", "SCN: three-collection designs", dx=-28)
    fs.panel(e, "e", "", dx=-78, dy=26.5)
    e.annotate("Schedule choice across six settings", xy=(0, 1), xycoords="axes fraction", xytext=(-66, 26.5),
               textcoords="offset points", ha="left", va="baseline", fontsize=fs.TITLE_SIZE,
               fontweight="medium", color=fs.INK, annotation_clip=False)

    fs.save(fig, HERE / "fig6-pilot-light.pdf", "Planning destructive snapshots with little or no pilot data")
    with (HERE / "fig6-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(k for row in SOURCE for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(SOURCE)


if __name__ == "__main__":
    main()
