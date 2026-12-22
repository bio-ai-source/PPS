"""Cross-platform external single-nucleus and whole-cell liver validation (Main Fig. 10).

Panels:
  a, b  Frozen GSE145197 clock-plane projections of the six harvest centroids in
        GSE288579 (10x single-nucleus multiome) and GSE292219 (Parse whole-cell scRNA-seq),
        revealing the cross-modality baseline shift in single nuclei versus whole cells.
  c, d  Distant-rival exclusion at 300 and 600 cells/nuclei under frozen-origin versus
        offset-profiled Wald inference.
  e, f  Out-of-sample prediction error (log2 24-h / best-rival MSE) at all six wholly
        unobserved harvests in each external cohort.

Writes cross-study.pdf and fig10-clock-centroids.csv.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from transfer import CALENDARS, HERE, PAPER, project_external

sys.path.insert(0, str(PAPER))
import figstyle as fs


def compute_centroids():
    model = json.loads((HERE / "source-model.json").read_text(encoding="utf-8"))
    weights = pd.read_csv(HERE / "source-weights.csv")
    origin = complex(model["centre_real"], model["centre_imag"])
    out_rows = []
    centroids = {}
    for study, times in CALENDARS.items():
        table = pd.read_csv(HERE / f"{study}-panel.csv.gz")
        z = project_external(table, weights, origin)
        mask = table.hepatocyte.to_numpy(bool) & (~table.panel_capped.to_numpy(bool))
        t = table.zt.to_numpy()
        means = np.array([z[mask & (t == time)].mean() for time in times])
        counts = np.array([int((mask & (t == time)).sum()) for time in times])
        c = means.mean()
        radius = float(np.mean(np.abs(means - c)))
        centroids[study] = dict(times=times, means=means, counts=counts, centroid=c, radius=radius)
        for ti, m, n in zip(times, means, counts):
            out_rows.append(dict(
                study=study, zt=int(ti), n_cells=int(n),
                pc1_frozen=round(float(m.real), 6), pc2_frozen=round(float(m.imag), 6),
                study_offset_pc1=round(float(c.real), 6), study_offset_pc2=round(float(c.imag), 6),
                offset_norm=round(float(abs(c)), 6), mean_loop_radius=round(radius, 6),
            ))
    pd.DataFrame(out_rows).to_csv(HERE / "fig10-clock-centroids.csv", index=False)
    return centroids


def panel_clock_plane(ax, info, study, letter, title, label_offsets, lims):
    fs.style_grid(ax, axis="both")
    means = info["means"]
    times = info["times"]
    c = info["centroid"]
    radius = info["radius"]
    offset_norm = abs(c)

    # Closed circadian trajectory loop
    loop = np.append(means, means[0])
    ax.plot(loop.real, loop.imag, color=fs.BLUE, lw=1.25, alpha=0.72, zorder=2)
    # Subtle directional arrow between harvest 1 -> 2 and 4 -> 5
    for idx in (0, 3):
        p0, p1 = means[idx], means[(idx + 1) % len(means)]
        mid = 0.45 * p0 + 0.55 * p1
        nxt = 0.40 * p0 + 0.60 * p1
        ax.annotate("", xy=(nxt.real, nxt.imag), xytext=(mid.real, mid.imag),
                    arrowprops=dict(arrowstyle="-|>", color=fs.BLUE, lw=1.0, mutation_scale=6.5), zorder=3)

    # Harvest points & ZT labels
    ax.scatter(means.real, means.imag, s=26, color=fs.BLUE, edgecolor="white", lw=0.6, zorder=4)
    for ti, m in zip(times, means):
        dx, dy = label_offsets[int(ti)]
        ax.annotate(f"ZT{int(ti)}", (m.real, m.imag), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.1, fontweight="medium", color=fs.INK, ha="center", va="center", zorder=5)

    # Frozen source origin (0, 0) vs study centroid
    ax.plot(0, 0, marker="+", ms=7.0, mew=1.4, color=fs.INK, zorder=5)
    ax.plot(c.real, c.imag, marker="x", ms=5.8, mew=1.35, color=fs.VERMILLION, zorder=5)

    # Platform translation vector
    if offset_norm > 0.5:
        ax.annotate("", xy=(c.real, c.imag), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=fs.VERMILLION, lw=1.2, ls=(0, (3, 1.5)),
                                    mutation_scale=7.5, shrinkA=3, shrinkB=3), zorder=4)
        ax.text(0.04, 0.05, f"|offset| = {offset_norm:.2f} > r = {radius:.2f}\n(loop shifted off frozen origin)",
                transform=ax.transAxes, fontsize=5.9, fontweight="medium", color=fs.VERMILLION,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.VERMILLION, lw=0.5, alpha=0.92))
    else:
        ax.text(0.04, 0.05, f"|offset| = {offset_norm:.2f} < r = {radius:.2f}\n(frozen origin inside loop)",
                transform=ax.transAxes, fontsize=5.9, fontweight="medium", color=fs.GREEN,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.GREEN, lw=0.5, alpha=0.92))

    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_xlabel("Frozen clock PC 1")
    ax.set_ylabel("Frozen clock PC 2")
    fs.panel(ax, letter, title, dx=-26)


def panel_transfer_bars(ax, table, study, letter, title):
    fs.style_grid(ax, axis="y")
    d = table[(table.study == study) & (table.population == "Hepatocyte-enriched")].set_index(
        ["analysis", "budget", "rule"])
    groups = [
        ("Frozen origin", 300, "Frozen origin\n(300 total)"),
        ("Profiled origin, Wald", 300, "Offset-profiled\n(300 total)"),
    ]
    rules = [
        ("Forecast", "Source forecast", fs.BLUE, 0.92),
        ("Best regular", "Best regular", fs.SLATE, 0.72),
        ("Fixed eight-hour average", "Fixed 8-h", fs.VERMILLION, 0.78),
    ]
    x = np.arange(len(groups))
    w = 0.22
    for j, (rule, label, colour, alpha) in enumerate(rules):
        vals = [100 * float(d.loc[(mode, bud, rule), "joint_distant"]) for mode, bud, _ in groups]
        pos = x + (j - 1) * (w + 0.025)
        ax.bar(pos, vals, width=w, color=colour, alpha=alpha, edgecolor="none",
               label=label, zorder=3)
        for xi, v in zip(pos, vals):
            if v == 0:
                ax.text(xi, 3.0, "0", ha="center", va="bottom", fontsize=5.8, color=fs.MUTED)
            elif v < 99.9:
                ax.text(xi, v + 2.2, f"{np.floor(v + 0.500001):.0f}", ha="center", va="bottom", fontsize=5.8, color=colour,
                        fontweight="bold" if j == 0 else "normal")
            else:
                ax.text(xi, 102.0, "100", ha="center", va="bottom", fontsize=5.7, color=colour,
                        fontweight="bold" if j == 0 else "normal")
    ax.axvline(0.5, color=fs.FAINT, lw=0.8, ls=(0, (3, 2)))
    ax.set_xticks(x, [g[2] for g in groups])
    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Distant-rival success (%)")
    fs.panel(ax, letter, title, dx=-26)


def panel_withheld(ax, forecast, summary, study, letter, title, ylims):
    fs.style_grid(ax, axis="y")
    ax.axhspan(ylims[0], 0, color=fs.WASH, alpha=0.75, lw=0, zorder=0)
    ax.axhline(0, color=fs.INK, lw=0.8, ls=(0, (3, 1.8)), zorder=1)
    local = forecast[forecast.study == study].sort_values("withheld_zt")
    for parity, colour, marker, label in (
        ("Eight-hour early", fs.BLUE, "o", "Trained on early 8-h grid"),
        ("Eight-hour late", fs.VERMILLION, "s", "Trained on late 8-h grid"),
    ):
        sub = local[local.rule == parity]
        for zt, val in zip(sub.withheld_zt, sub.ratio):
            ax.plot([zt, zt], [0, val], color=colour, lw=2.2, alpha=0.55, solid_capstyle="butt", zorder=2)
        ax.scatter(sub.withheld_zt, sub.ratio, marker=marker, s=26, color=colour,
                   edgecolor="white", lw=0.55, label=label, zorder=4)
    srow = summary[(summary.study == study) & (summary.population == "Hepatocyte-enriched") & (summary.budget == 300)].iloc[0]
    badge = (f"{int(srow.smaller_error_at_24h)}/6 harvests won\n"
             f"MSE: {srow.ratio_24h_to_constant:.2f}× const., {srow.ratio_24h_to_12h:.2f}× 12-h")
    ax.text(0.04, 0.06, badge, transform=ax.transAxes, fontsize=5.9, fontweight="medium", color=fs.BLUE,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.FAINT, lw=0.5, alpha=0.92))
    ax.text(0.97, 0.94, "↓ Favours 24-h", transform=ax.transAxes, fontsize=5.7, color=fs.MUTED,
            va="top", ha="right")
    ax.set_xticks(local.withheld_zt.tolist(), [f"ZT{int(z)}" for z in local.withheld_zt])
    ax.set_xlim(local.withheld_zt.min() - 1.8, local.withheld_zt.max() + 1.8)
    ax.set_ylim(ylims)
    ax.set_yticks([-4, -3, -2, -1, 0, 1])
    ax.set_xlabel("Wholly withheld harvest")
    ax.set_ylabel(r"$\log_2$(24-h / rival MSE)")
    fs.panel(ax, letter, title, dx=-26)


def main():
    fs.apply()
    centroids = compute_centroids()
    study = pd.read_csv(HERE / "study-results.csv")
    forecast = pd.read_csv(HERE / "library-predictions.csv")
    forecast = forecast[(forecast.population == "Hepatocyte-enriched") & (forecast.budget == 300)
                        & forecast.rule.str.startswith("Eight-hour")].copy()
    forecast["ratio"] = np.log2(forecast.mse_24h / forecast[["mse_constant", "mse_12h"]].min(axis=1))
    summary = pd.read_csv(HERE / "library-prediction-summary.csv")

    fig = plt.figure(figsize=(fs.FULL_WIDTH, 162 * fs.MM))
    W, H1, H2, H3 = 73.0, 39.0, 33.5, 34.0
    a = fs.place(fig, 15.0, 10.0, W, H1)
    b = fs.place(fig, 104.0, 10.0, W, H1)
    c = fs.place(fig, 15.0, 67.5, W, H2)
    d = fs.place(fig, 104.0, 67.5, W, H2)
    e = fs.place(fig, 15.0, 119.5, W, H3)
    f = fs.place(fig, 104.0, 119.5, W, H3)

    panel_clock_plane(
        a, centroids["GSE288579"], "GSE288579", "a",
        "Single-nucleus liver (GSE288579) in frozen plane",
        {2: (-14, -6), 6: (11, -3), 10: (13, 3), 14: (1, 9), 18: (-13, 6), 22: (-14, 2)},
        ((-5.2, 3.4), (-1.4, 4.4)),
    )
    panel_clock_plane(
        b, centroids["GSE292219"], "GSE292219", "b",
        "Whole-cell liver (GSE292219) in frozen plane",
        {3: (11, -5), 7: (11, 2), 11: (12, 4), 15: (-2, 9), 19: (-13, 3), 23: (-13, -5)},
        ((-1.6, 1.5), (-1.25, 0.85)),
    )
    b.legend(handles=[
        Line2D([], [], marker="+", ms=6.2, mew=1.3, color=fs.INK, ls="none", label="Frozen origin"),
        Line2D([], [], marker="x", ms=5.2, mew=1.25, color=fs.VERMILLION, ls="none", label="Study centroid"),
    ], loc="upper right", fontsize=5.9, handlelength=0.8, borderaxespad=0.15, labelspacing=0.2)

    panel_transfer_bars(c, study, "GSE288579", "c", "Single-nucleus transfer (GSE288579)")
    panel_transfer_bars(d, study, "GSE292219", "d", "Whole-cell transfer (GSE292219)")
    handles_cd, labels_cd = c.get_legend_handles_labels()
    fig.legend(handles_cd, labels_cd, loc="upper center", bbox_to_anchor=(0.54, 1 - 56.8 / 162),
               ncols=3, fontsize=6.3, handlelength=1.2, columnspacing=1.5)

    ylims = (-4.2, 1.4)
    panel_withheld(e, forecast, summary, "GSE288579", "e", "Withheld-harvest prediction (GSE288579)", ylims)
    panel_withheld(f, forecast, summary, "GSE292219", "f", "Withheld-harvest prediction (GSE292219)", ylims)
    handles_ef, labels_ef = e.get_legend_handles_labels()
    fig.legend(handles_ef, labels_ef, loc="upper center", bbox_to_anchor=(0.54, 1 - 109.2 / 162),
               ncols=2, fontsize=6.3, handlelength=1.0, columnspacing=1.8)

    fs.save(fig, HERE / "cross-study.pdf", "Cross-platform single-nucleus and whole-cell external liver validation")
    plt.close(fig)


if __name__ == "__main__":
    main()
