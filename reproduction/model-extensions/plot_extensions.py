"""Draw fig-rotating-mean and fig-highdim from the result tables (Matplotlib only, no LaTeX)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402

RES = HERE / "results"


def rows(name):
    with (RES / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def save(fig, stem, title):
    fs.save(fig, RES.parent / f"{stem}.pdf", title)
    fig.savefig(RES.parent / f"{stem}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


EST_STYLE = {"covariance only": (fs.BLUE, "o", "-"),
             "mean, given centre": (fs.VERMILLION, "s", (0, (4, 1.5))),
             "mean, centre estimated": (fs.ORANGE, "D", (0, (1.2, 1.4))),
             "joint, given centre": (fs.GREEN, "^", "-"),
             "joint, centre estimated": (fs.PURPLE, "v", (0, (5, 1.5, 1.2, 1.5)))}
SCEN = ("clean", "offsets 0.25", "offsets 0.5", "offsets 1", "centre misspecified")
SCEN_LABEL = ("clean", "offset\n0.25$\\mu_0$", "offset\n0.5$\\mu_0$", "offset\n$\\mu_0$", "centre\nwrong by $\\mu_0$")


def fig_rotating_mean():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 112 * fs.MM))
    ax_a = fs.place(fig, 14, 8, 48, 36)
    ax_b = fs.place(fig, 75, 8, 46, 36)
    ax_c = fs.place(fig, 132, 8, 46, 36)
    ax_d = fs.place(fig, 14, 66, 48, 34)
    ax_e = fs.place(fig, 75, 66, 46, 34)
    ax_f = fs.place(fig, 132, 66, 46, 34)

    # a: alias curves for equal spacing
    curves = [r for r in rows("alias-curves.csv") if r["design"] == "Equal" and r["mean_level"] == "matched"]
    h = np.array([fnum(r["gap"]) for r in curves]) / np.pi
    floor = 1e-3
    for key, color, ls, label in (("kl_covariance", fs.BLUE, "-", "covariance axis"),
                                  ("kl_mean_isotropic", fs.VERMILLION, (0, (4, 1.5)), "mean direction"),
                                  ("kl_independent_lower", fs.GREEN, "-", "both (lower bound)")):
        y = np.maximum(np.array([fnum(r[key]) for r in curves]), floor)
        ax_a.plot(h, y, color=color, ls=ls, lw=1.1 if key != "kl_independent_lower" else .9, label=label)
    ax_a.set_yscale("log")
    ax_a.set_ylim(floor, 3e3)
    ax_a.set_xlim(0, 4)
    ax_a.axvline(3, color=fs.MUTED, lw=.6, ls=(0, (1, 1.5)))
    ax_a.text(3.08, 2.5e-3, "half-turn\nalias of\nthe axis", fontsize=fs.SMALL_SIZE - .4, color=fs.MUTED, ha="left",
              va="bottom")
    ax_a.set_xlabel("Rate difference ($\\pi$ per unit time)")
    ax_a.set_ylabel("Closest-law KL (nats)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(.2, .12), fontsize=fs.SMALL_SIZE, handlelength=1.8)
    fs.panel(ax_a, "a", "Equal spacing, 1,600 cells per visit", dx=-30)

    # b, c: Gaussian benchmark under batch effects (targeted PPS schedule, 1,600 cells, matched level)
    perf = [r for r in rows("mean-simulation-performance.csv")
            if r["design"] == "Targeted PPS" and r["cells_per_visit"] == "1600" and r["mean_level"] == "matched"]
    x = np.arange(len(SCEN))
    for k, (est, (color, marker, ls)) in enumerate(EST_STYLE.items()):
        sel = {r["scenario"]: r for r in perf if r["estimator"] == est}
        y = np.array([fnum(sel[s]["large_error_rate"]) * 100 for s in SCEN])
        lo = np.array([fnum(sel[s]["wilson_low"]) * 100 for s in SCEN])
        hi = np.array([fnum(sel[s]["wilson_high"]) * 100 for s in SCEN])
        m = np.array([fnum(sel[s]["mse"]) for s in SCEN])
        se = np.array([fnum(sel[s]["mse_mcse"]) for s in SCEN])
        off = (k - 2) * .1
        ax_b.errorbar(x + off, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], fmt=marker, color=color,
                      ms=3.2, lw=.7, capsize=1.2,
                      mfc=color, mec="white", mew=.4, label=est)
        ax_c.errorbar(x + off, m, yerr=1.96 * se, fmt=marker, color=color, ms=3.2, lw=.7, capsize=1.2,
                      mfc=color, mec="white", mew=.4)
    eq = [r for r in rows("mean-simulation-performance.csv") if r["design"] == "Equal" and r["cells_per_visit"] == "1600"
          and r["mean_level"] == "matched" and r["estimator"] == "covariance only" and r["scenario"] == "clean"][0]
    ax_b.axhline(fnum(eq["large_error_rate"]) * 100, color=fs.SLATE, lw=.6, ls=(0, (4, 2)))
    ax_b.text(4.45, fnum(eq["large_error_rate"]) * 100 + 2, "axis only,\nequal spacing", fontsize=fs.SMALL_SIZE - .4,
              color=fs.SLATE, ha="right", va="bottom")
    for ax in (ax_b, ax_c):
        ax.set_xticks(x, SCEN_LABEL, fontsize=fs.SMALL_SIZE - .3)
        ax.set_xlim(-.5, len(SCEN) - .5)
    ax_b.set_ylabel("Rate errors $\\geq\\pi/2$ (%)")
    ax_b.set_ylim(-2, 75)
    ax_c.set_yscale("log")
    ax_c.set_ylabel("Mean squared error")
    fs.panel(ax_b, "b", "Targeted PPS schedule: large errors", dx=-27)
    fs.panel(ax_c, "c", "Mean squared error", dx=-27)
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.62, 1 - 51 * fs.MM / (112 * fs.MM)),
               ncols=5, fontsize=fs.SMALL_SIZE, handletextpad=.3, columnspacing=1.0)

    # d: RPE1 dense axis and mean-angle trajectories
    dense = np.load(RES / "rpe1-mean-dense.npz")
    t = np.arange(73) / 12
    axis = dense["axis_deg"] - dense["axis_deg"][0]
    mang = dense["mean_angle_deg"] - dense["mean_angle_deg"][0]
    for y, color, ls, label in ((axis, fs.BLUE, "-", "covariance axis"), (mang, fs.VERMILLION, (0, (4, 1.5)), "mean direction")):
        slope, icpt = np.polyfit(t, y, 1)
        ax_d.plot(t, y, color=color, ls=ls, lw=1.1, label=f"{label} ({slope:.1f}°/h)")
        ax_d.plot(t, slope * t + icpt, color=color, lw=.5, alpha=.6)
    ax_d.set_xlabel("Hours from window start (0.5 h after mitosis)")
    ax_d.set_ylabel("Angle change (°)")
    ax_d.set_xlim(0, 6)
    ax_d.legend(loc="lower left", fontsize=fs.SMALL_SIZE, handlelength=1.8)
    fs.panel(ax_d, "d", "RPE1 control cohort, dense", dx=-30)

    # e: RPE1 rate errors under per-visit offsets
    batch = rows("rpe1-mean-batch.csv")
    sens = rows("rpe1-mean-centre-sensitivity.csv")
    spread = np.ptp([fnum(r["dense_mean_angle_slope_deg_h"]) for r in sens])
    for sched, ls in (("shifted", "-"), ("equal", (0, (4, 1.5)))):
        sel = [r for r in batch if r["schedule"] == sched]
        s = np.array([fnum(r["offset_sd"]) for r in sel])
        ax_e.plot(s, [fnum(r["mean_rate_median_abs_error"]) for r in sel], color=fs.VERMILLION, ls=ls, marker="s",
                  ms=3, label=f"mean direction, {sched}")
        if sched == "shifted":
            ax_e.plot(s, [fnum(r["axis_rate_median_abs_error"]) for r in sel], color=fs.BLUE, ls=ls, marker="o",
                      ms=3, label="covariance axis, shifted")
    ax_e.axhspan(0, spread, color=fs.WASH, lw=0)
    ax_e.text(.205, spread * .5, "spread of the dense\nmean-direction rate\nacross centre choices", fontsize=fs.SMALL_SIZE - .5,
              color=fs.MUTED, ha="right", va="center")
    ax_e.set_xlabel("Per-visit offset SD (label units)")
    ax_e.set_ylabel("Median |rate error| (°/h)")
    ax_e.set_xlim(-.005, .21)
    ax_e.set_ylim(0, None)
    ax_e.legend(loc="upper left", fontsize=fs.SMALL_SIZE - .2, handlelength=1.8)
    fs.panel(ax_e, "e", "Destructive replays, 100 cells per visit", dx=-27)

    # f: channel-specific gains
    gain = rows("channel-gain-axis-error.csv")
    for ra, color, ls in (("0.18", fs.SLATE, (0, (4, 1.5))), ("0.3", fs.GREEN, (0, (1.2, 1.4))),
                          ("0.5", fs.BLUE, "-"), ("0.7", fs.PURPLE, (0, (5, 1.5, 1.2, 1.5)))):
        sel = [r for r in gain if r["r_over_a"] == ra]
        ax_f.plot([100 * (fnum(r["gain_ratio"]) - 1) for r in sel], [fnum(r["worst_axis_error_deg"]) for r in sel],
                  color=color, ls=ls, marker="o", ms=2.4, label=f"$r/a$ = {ra}", clip_on=True)
    ax_f.set_ylim(0, 30)
    ax_f.set_xlim(0, 23)
    ax_f.text(22.6, 23.0, "$r/a$ = 0.18 reaches\n90° at 22%", fontsize=fs.SMALL_SIZE - .5, color=fs.SLATE, ha="right",
              va="top", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax_f.set_xlabel("Channel gain mismatch at one visit (%)")
    ax_f.set_ylabel("Worst axis error (°)")
    ax_f.legend(loc="upper left", fontsize=fs.SMALL_SIZE, handlelength=1.8)
    fs.panel(ax_f, "f", "Axis is not invariant to unequal gains", dx=-27)
    save(fig, "fig-rotating-mean", "Rotating mean, batch offsets and channel gains")


HD_STYLE = {"oracle plane": (fs.SLATE, "o", "-"), "PCA plane": (fs.BLUE, "s", (0, (4, 1.5))),
            "dynamic plane": (fs.VERMILLION, "^", (0, (1.2, 1.4))),
            "cross-fitted dynamic plane": (fs.ORANGE, "v", (0, (5, 1.5, 1.2, 1.5))),
            "split-sample dynamic plane": (fs.GREEN, "D", "-"),
            "oracle plane, half the cells": (fs.MUTED, "o", (0, (2, 1.5)))}
HD_SHORT = {"oracle plane": "oracle plane", "PCA plane": "PCA", "dynamic plane": "dynamic, all cells",
            "cross-fitted dynamic plane": "cross-fitted dynamic, all cells",
            "split-sample dynamic plane": "split sample (plane: half; rate: other half)",
            "oracle plane, half the cells": "oracle plane, half the cells"}


def fig_highdim():
    fs.apply()
    data = rows("highdim-performance.csv")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 108 * fs.MM))
    ax_a = fs.place(fig, 14, 8, 46, 32)
    ax_b = fs.place(fig, 74, 8, 46, 32)
    ax_c = fs.place(fig, 133, 8, 45, 32)
    ax_d = fs.place(fig, 14, 60, 46, 32)
    ax_e = fs.place(fig, 74, 60, 46, 32)
    ax_f = fs.place(fig, 133, 60, 45, 32)
    dims = (20, 50, 200)

    def pick(**kw):
        sel = [r for r in data if all(r[k] == str(v) for k, v in kw.items())]
        if len(sel) != 1:
            raise KeyError(f"{kw}: {len(sel)} rows")
        return sel[0]

    def line(ax, m, y, xs=dims, **kw):
        color, marker, ls = HD_STYLE[m]
        ax.plot(xs, y, color=color, ls=ls, marker=marker, ms=3, lw=1.0, **kw)

    def logx(ax):
        ax.set_xscale("log")
        ax.set_xticks(dims, [str(p) for p in dims])
        ax.minorticks_off()
        ax.set_xlabel("Ambient dimension $p$")

    # a: design ranking preserved on the PCA plane (Config A, 1,600 cells, no nuisance)
    designs = ("Equal", "Targeted PPS", "Classical earlier")
    x = np.arange(len(designs))
    for k, m in enumerate(("oracle plane", "PCA plane")):
        for j, (p, off) in enumerate(((20, -.12), (200, .12))):
            y = [100 * fnum(pick(config="A", dimension=p, cells_per_visit=1600, nuisance="False", design=d, method=m)
                            ["large_error_rate"]) for d in designs]
            color, marker, _ = HD_STYLE[m]
            ax_a.plot(x + off + (k - .5) * .07, y, ls="none", marker=marker, color=color, ms=3.4,
                      mfc=color if p == 200 else "white", mec=color, mew=.7,
                      label=f"{HD_SHORT[m]}, $p$ = {p}")
    ax_a.axhline(25, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)))
    ax_a.set_xticks(x, ["equal", "targeted\nPPS", "unweighted\nwindow"])
    ax_a.set_ylabel("Rate errors $\\geq\\pi/2$ (%)")
    ax_a.set_ylim(-2, 40)
    ax_a.legend(loc="center right", bbox_to_anchor=(1.02, .36), fontsize=fs.SMALL_SIZE - .7, handlelength=1,
                handletextpad=.3, labelspacing=.25)
    fs.panel(ax_a, "a", "4-visit benchmark, 1,600 cells", dx=-30)

    # b: MSE relative to the oracle plane on the PCA plane
    for cfg, n, fill, lab in (("A", 400, False, "4-visit, 400"), ("A", 1600, True, "4-visit, 1,600"),
                              ("R", 50, False, "RPE1-like, 50"), ("R", 200, True, "RPE1-like, 200")):
        y = [fnum(pick(config=cfg, dimension=p, cells_per_visit=n, nuisance="False", design="Targeted PPS",
                       method="PCA plane")["mse"]) /
             fnum(pick(config=cfg, dimension=p, cells_per_visit=n, nuisance="False", design="Targeted PPS",
                       method="oracle plane")["mse"]) for p in dims]
        color = fs.BLUE if cfg == "A" else fs.GREEN
        ax_b.plot(dims, y, color=color, ls="-" if fill else (0, (3, 1.5)), marker="s", ms=3,
                  mfc=color if fill else "white", label=f"{lab} cells")
    ax_b.axhline(1, color=fs.MUTED, lw=.6)
    logx(ax_b)
    ax_b.set_ylabel("PCA-plane MSE / oracle MSE")
    ax_b.legend(loc="upper left", fontsize=fs.SMALL_SIZE - .7, handlelength=1.8)
    fs.panel(ax_b, "b", "Cost of learning the plane", dx=-27)

    # c: plane recovery with static nuisance (RPE1-like, 200 cells)
    for m in ("PCA plane", "dynamic plane", "cross-fitted dynamic plane", "split-sample dynamic plane"):
        line(ax_c, m, [fnum(pick(config="R", dimension=p, cells_per_visit=200, nuisance="True", design="Targeted PPS",
                                 method=m)["median_principal_angle_deg"]) for p in dims], label=HD_SHORT[m])
    logx(ax_c)
    ax_c.set_ylabel("Median largest principal angle (°)")
    ax_c.set_ylim(0, 95)
    fs.panel(ax_c, "c", "Static nuisance: plane recovery", dx=-27)

    # d: coverage with all cells vs split samples (RPE1-like, 200 cells, nuisance)
    for m in ("oracle plane", "PCA plane", "dynamic plane", "cross-fitted dynamic plane", "split-sample dynamic plane",
              "oracle plane, half the cells"):
        line(ax_d, m, [100 * fnum(pick(config="R", dimension=p, cells_per_visit=200, nuisance="True", design="Targeted PPS",
                                       method=m)["coverage"]) for p in dims])
    ax_d.axhline(95, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)))
    logx(ax_d)
    ax_d.set_ylabel("Coverage of nominal 95% set (%)")
    ax_d.set_ylim(0, 103)
    fs.panel(ax_d, "d", "Static nuisance: coverage", dx=-30)

    # e: large errors with static nuisance (RPE1-like, 200 cells)
    for m in ("oracle plane", "PCA plane", "dynamic plane", "cross-fitted dynamic plane", "split-sample dynamic plane",
              "oracle plane, half the cells"):
        line(ax_e, m, [100 * fnum(pick(config="R", dimension=p, cells_per_visit=200, nuisance="True", design="Targeted PPS",
                                       method=m)["large_error_rate"]) for p in dims])
    logx(ax_e)
    ax_e.set_ylabel("Rate errors $\\geq\\pi/2$ (%)")
    ax_e.set_ylim(-3, 85)
    fs.panel(ax_e, "e", "Static nuisance: large errors", dx=-27)

    # f: few cells relative to p without nuisance (RPE1-like, 50 cells)
    for m in ("oracle plane", "PCA plane", "dynamic plane", "split-sample dynamic plane", "oracle plane, half the cells"):
        line(ax_f, m, [100 * fnum(pick(config="R", dimension=p, cells_per_visit=50, nuisance="False", design="Targeted PPS",
                                       method=m)["large_error_rate"]) for p in dims])
    logx(ax_f)
    ax_f.set_ylabel("Rate errors $\\geq\\pi/2$ (%)")
    fs.panel(ax_f, "f", "50 cells per visit, no nuisance", dx=-27)

    handles = [Line2D([], [], color=HD_STYLE[m][0], marker=HD_STYLE[m][1], ls=HD_STYLE[m][2], ms=3,
                      label=HD_SHORT[m]) for m in HD_STYLE]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .0), ncols=3, fontsize=fs.SMALL_SIZE,
               columnspacing=1.2, handlelength=2.2)
    save(fig, "fig-highdim", "Rotation-rate inference on learned planes")


if __name__ == "__main__":
    which = sys.argv[1:] or ["mean", "highdim"]
    if "mean" in which:
        fig_rotating_mean()
    if "highdim" in which:
        fig_highdim()
