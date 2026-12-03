"""Draw the final figures of the fair design benchmark from results/*.csv.

fig-benchmark-v2      main-figure candidate, from the confirmatory draws (confirm-performance.csv),
                      in which every displayed rule was selected without access to those draws
fig-config-b          RPE1-calibrated three-visit benchmark (confirmatory draws)
fig-allocation        cell allocation chosen by PPS-risk and its effect (confirmatory draws)
fig-proxy-calibration planning predictions against simulated outcomes (primary draws)

    python design-benchmark-v2/plot_figures.py
"""
import csv
import json
import os
import sys
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(HERE))
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.lines import Line2D     # noqa: E402
from matplotlib.patches import Patch    # noqa: E402
import figstyle as fs                   # noqa: E402
import criteria as cr                   # noqa: E402

RESULTS = HERE / "results"
DAMPINGS = (0.35, 0.9, 1.6)
BUDGETS = (400, 1600, 6400)
WIDTH, REMOTE, EPS = 4 * np.pi, np.pi / 2, .18

MAIN = ("Equal visits", "Equal-6", "Classical window", "Classical mirror", "PowerCHORD",
        "Robust PPS-risk (MSE, ZZ)", "PPS-risk (MSE, ZZ) + allocation", "PPS-risk (LE) + allocation")
LABELS = {
    "Equal visits": "Equal spacing, 4 visits",
    "Equal-6": "Equal spacing, 6 visits (same total cells)",
    "Classical window": "Unweighted window, earlier optimum (short gap first)",
    "Classical mirror": "Unweighted window, reflected optimum",
    "PowerCHORD": "PowerCHORD criterion",
    "Saunders geometric": "Geometric sampling (Saunders)",
    "PPS-risk (LE)": "PPS-risk, large-error target",
    "PPS-risk (MSE, ZZ)": "PPS-risk, MSE target",
    "Robust PPS-risk (MSE, ZZ)": "PPS-risk, MSE target, robust to relaxation 0.35–1.6",
    "PPS-risk (MSE, ZZ) + allocation": "PPS-risk, MSE target + PPS cell allocation",
    "PPS-risk (LE) + allocation": "PPS-risk, large-error target + PPS cell allocation",
}
STYLES = {   # colour, line pattern, marker, filled
    "Equal visits": (fs.SLATE, (0, (4, 2)), "s", True),
    "Equal-6": (fs.SLATE, (0, (1, 1.3)), "s", False),
    "Classical window": (fs.PURPLE, "-", "D", True),
    "Classical mirror": (fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "D", False),
    "PowerCHORD": (fs.ORANGE, (0, (3, 1.4)), "^", True),
    "Saunders geometric": (fs.SKY, (0, (5, 1.5)), "<", True),
    "PPS-risk (LE)": (fs.BLUE, "-", "o", True),
    "PPS-risk (MSE, ZZ)": (fs.BLUE, (0, (6, 1.5, 1, 1.5)), "h", False),
    "Robust PPS-risk (MSE, ZZ)": (fs.BLUE, "-", "o", True),
    "PPS-risk (MSE, ZZ) + allocation": (fs.BLUE, (0, (6, 1.5, 1, 1.5)), "h", False),
    "PPS-risk (LE) + allocation": (fs.INK, "-", "*", True),
}


def rows(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def marker_kw(style, small=3.2):
    color, pattern, marker, filled = style
    return dict(ls=pattern, marker=marker, color=color, ms=4.6 if marker == "*" else small,
                mfc=color if filled else "white", mec=color if not filled else "white",
                mew=.75 if not filled else .4)


def draw_main():
    perf = rows("confirm-performance.csv")
    floor = rows("lower-bound-floor.csv")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 112 * fs.MM))
    x = np.arange(len(BUDGETS))
    offsets = np.linspace(-.27, .27, len(MAIN))
    axes = [[fs.place(fig, 15 + 56 * c, 7 + 42 * r, 47, 31) for c in range(3)] for r in range(2)]
    for c, damping in enumerate(DAMPINGS):
        for r, metric in enumerate(("large_error_rate", "mse")):
            ax = axes[r][c]
            if metric == "large_error_rate":
                ax.axhline(25, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=1)
            fl = sorted((f for f in floor if float(f["damping"]) == damping), key=lambda f: int(f["cells_per_visit"]))
            key = "floor_large_error" if metric == "large_error_rate" else "floor_mse"
            yf = np.array([float(f[key]) for f in fl]) * (100 if metric == "large_error_rate" else 1)
            ax.fill_between(x, -10 if metric == "large_error_rate" else 1e-9, yf, color=fs.WASH, lw=0, zorder=0)
            ax.plot(x, yf, color=fs.FAINT, lw=.8, zorder=1)
            for j, rule in enumerate(MAIN):
                sel = sorted((a for a in perf if float(a["damping"]) == damping and a["rule"] == rule),
                             key=lambda a: int(a["cells_per_visit"]))
                y = np.array([float(a[metric]) for a in sel])
                color = STYLES[rule][0]
                pos = x + offsets[j]
                if metric == "large_error_rate":
                    y = y * 100
                    lo = np.array([float(a["wilson_low"]) for a in sel]) * 100
                    hi = np.array([float(a["wilson_high"]) for a in sel]) * 100
                    err = [np.maximum(0, y - lo), np.maximum(0, hi - y)]
                else:
                    se = np.array([float(a["mse_mcse"]) for a in sel])
                    err = [np.minimum(1.96 * se, y * .95), 1.96 * se]
                ax.errorbar(pos, y, yerr=err, ls="none", color=color, elinewidth=.6, capsize=1.1, capthick=.6, zorder=3)
                ax.plot(pos, y, lw=.9, zorder=4, clip_on=False, **marker_kw(STYLES[rule]))
            ax.set_xticks(x, [f"{n:,}" for n in BUDGETS])
            ax.set_xlim(-.42, len(BUDGETS) - .58)
            if metric == "large_error_rate":
                ax.set_ylim(-1.5, 55)
                ax.set_yticks([0, 10, 25, 40, 55])
                ax.set_title(f"True relaxation {damping:g}" + (" (= planning value)" if damping == .9 else
                                                                " (planned at 0.9)"),
                             loc="left", fontsize=fs.TITLE_SIZE, pad=3)
            else:
                ax.set_yscale("log")
                ax.set_ylim(3e-3, 60)
                ax.set_xlabel("Cells per visit n (total budget 4n)")
            if c == 0:
                ax.set_ylabel("Rate errors ≥ π/2 (%)" if metric == "large_error_rate"
                              else "Mean squared rate error")
            else:
                ax.set_yticklabels([])
    fs.panel(axes[0][0], "a", "", dx=-30, dy=14)
    fs.panel(axes[1][0], "b", "", dx=-30, dy=6)
    handles = [Line2D([], [], lw=.9, label=LABELS[rule], **marker_kw(STYLES[rule])) for rule in MAIN]
    handles.append(Line2D([], [], color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), label="25% floor of 4 equally spaced visits"))
    handles.append(Patch(facecolor=fs.WASH, edgecolor=fs.FAINT, lw=.6,
                         label="Unreachable: below the Bayes bound of every 4-visit lattice schedule"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(13 / 180, .006), ncols=2,
               columnspacing=1.6, handlelength=2.6, fontsize=fs.SMALL_SIZE)
    fs.save(fig, RESULTS / "fig-benchmark-v2.pdf", "Comprehensive comparison of schedule-design rules")
    fig.savefig(RESULTS / "fig-benchmark-v2.png", dpi=200)
    plt.close(fig)


# PowerCHORD is omitted: with three visits and both end visits fixed, its criterion is zero for every
# middle visit (the end visits coincide in phase at each integer frequency of the band), so it cannot choose.
B_RULES = ("Equal visits", "Shifted (paper)", "Unweighted window mirror", "Saunders geometric",
           "Targeted PPS", "PPS-risk (LE)", "PPS-risk (MSE, ZZ)")
B_LABELS = {"Equal visits": "Equal spacing (3 h)", "Shifted (paper)": "Shifted, 2 h 35 min (= unweighted window)",
            "Unweighted window mirror": "Unweighted window, reflected (3 h 25 min)",
            "PowerCHORD": "PowerCHORD (5 min)", "Saunders geometric": "Geometric (Saunders)",
            "Targeted PPS": "Targeted PPS", "PPS-risk (LE)": "PPS-risk, large-error target",
            "PPS-risk (MSE, ZZ)": "PPS-risk, MSE target"}
B_STYLES = {"Equal visits": (fs.SLATE, (0, (4, 2)), "s", True),
            "Shifted (paper)": (fs.PURPLE, "-", "D", True),
            "Unweighted window mirror": (fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "D", False),
            "PowerCHORD": (fs.ORANGE, (0, (3, 1.4)), "^", True),
            "Saunders geometric": (fs.SKY, (0, (5, 1.5)), "<", True),
            "Targeted PPS": (fs.BLUE, (0, (2.2, 1.2)), "o", False),
            "PPS-risk (LE)": (fs.BLUE, "-", "o", True),
            "PPS-risk (MSE, ZZ)": (fs.BLUE, (0, (6, 1.5, 1, 1.5)), "h", False)}


def draw_config_b():
    perf = rows("confirm-config-b-performance.csv")
    meta = json.loads((RESULTS / "config-b-meta.json").read_text())
    floor = rows("config-b-lower-bound-floor.csv")
    gap = np.array(meta["gap_profile"])
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 58 * fs.MM))
    a0 = fs.place(fig, 12, 7, 44, 30)
    a1 = fs.place(fig, 72, 7, 44, 30)
    a2 = fs.place(fig, 132, 7, 44, 30)
    hours = np.arange(len(gap)) * 5 / 60
    a0.plot(hours, gap, color=fs.INK, lw=1)
    a0.axvspan(0, 1, color=fs.WASH, lw=0, zorder=0)
    a0.text(1.08, .1, "shaded: middle visits whose first gap\nis unambiguous on ±90°/h (< 1 h)", ha="left",
            va="bottom", fontsize=fs.SMALL_SIZE - .5, color=fs.MUTED)
    seen = {}
    for rule in B_RULES:
        j = next(int(a["middle_frame"]) for a in perf if a["rule"] == rule and int(a["cells_per_visit"]) == 50)
        seen.setdefault(j, rule)
    for k, (j, rule) in enumerate(sorted(seen.items())):
        kw = marker_kw(B_STYLES[rule], 3.6)
        kw.pop("ls")
        a0.plot(j * 5 / 60, gap[j], ls="none", zorder=4 + k, **kw)
    a0.set_xlabel("Hours after window start (visits at 0 and 6 h)")
    a0.set_ylabel("Covariance anisotropy r/a")
    a0.set_ylim(0, 1)
    a0.set_xlim(0, 6)
    a0.set_xticks([0, 1, 2, 3, 4, 5, 6])
    fs.panel(a0, "a", "RPE1 anisotropy and middle visits (n = 50)", dx=-24, dy=6)
    x = np.arange(3)
    offsets = np.linspace(-.27, .27, len(B_RULES))
    budgets = (25, 50, 100)
    for ax, metric in ((a1, "large_error_rate"), (a2, "mse_deg2_h2")):
        key = "floor_large_error" if metric == "large_error_rate" else "floor_mse_deg2_h2"
        yf = np.array([float(f[key]) for f in sorted(floor, key=lambda f: int(f["cells_per_visit"]))])
        yf = yf * (100 if metric == "large_error_rate" else 1)
        ax.fill_between(x, -10 if metric == "large_error_rate" else 1e-9, yf, color=fs.WASH, lw=0, zorder=0)
        ax.plot(x, yf, color=fs.FAINT, lw=.8, zorder=1)
        for j, rule in enumerate(B_RULES):
            sel = sorted((a for a in perf if a["rule"] == rule), key=lambda a: int(a["cells_per_visit"]))
            y = np.array([float(a[metric]) for a in sel])
            if metric == "large_error_rate":
                y = y * 100
                lo = np.array([float(a["wilson_low"]) for a in sel]) * 100
                hi = np.array([float(a["wilson_high"]) for a in sel]) * 100
                ax.errorbar(x + offsets[j], y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], ls="none",
                            color=B_STYLES[rule][0], elinewidth=.6, capsize=1.1, capthick=.6)
            ax.plot(x + offsets[j], y, lw=.9, clip_on=False, zorder=4, **marker_kw(B_STYLES[rule]))
        ax.set_xticks(x, [str(n) for n in budgets])
        ax.set_xlim(-.42, 2.42)
        ax.set_xlabel("Cells per visit (3 visits)")
    a1.set_ylabel("Rate errors ≥ 30°/h (%)")
    a1.set_ylim(-1.5, 70)
    a2.set_yscale("log")
    a2.set_ylim(.1, 2e4)
    a2.set_ylabel("MSE ((°/h)²)")
    fs.panel(a1, "b", "Large errors", dx=-26, dy=6)
    fs.panel(a2, "c", "Mean squared error", dx=-26, dy=6)
    handles = [Line2D([], [], lw=.9, label=B_LABELS[r], **marker_kw(B_STYLES[r])) for r in B_RULES]
    handles.append(Patch(facecolor=fs.WASH, edgecolor=fs.FAINT, lw=.6, label="Below every schedule's Bayes bound"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.06, .0), ncols=3, columnspacing=1.4,
               fontsize=fs.SMALL_SIZE)
    fs.save(fig, RESULTS / "fig-config-b.pdf", "RPE1-calibrated design benchmark")
    fig.savefig(RESULTS / "fig-config-b.png", dpi=200)
    plt.close(fig)


def draw_allocation():
    perf = rows("confirm-performance.csv")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 66 * fs.MM))
    ax1 = fs.place(fig, 14, 7, 64, 36)
    ax2 = fs.place(fig, 104, 7, 70, 36)
    colours = (fs.BLUE, fs.SKY, fs.ORANGE, fs.VERMILLION)
    rules = (("PPS-risk (LE) + allocation", ""), ("PPS-risk (MSE, ZZ) + allocation", "////"))
    width = .34
    for j, (rule, hatch) in enumerate(rules):
        for i, n in enumerate(BUDGETS):
            row = next(a for a in perf if a["rule"] == rule and int(a["cells_per_visit"]) == n and float(a["damping"]) == .9)
            counts = np.array(json.loads(row["counts"]))
            bottom = 0
            for k, s in enumerate(counts / counts.sum()):
                ax1.bar(i + (j - .5) * width * 1.08, s, width, bottom=bottom, color=colours[k], edgecolor="white",
                        lw=.3, hatch=hatch)
                bottom += s
            ax1.text(i + (j - .5) * width * 1.08, 1.02, row["schedule"].strip("()"), ha="center", va="bottom",
                     fontsize=fs.SMALL_SIZE - .6, color=fs.MUTED)
    ax1.set_xticks(range(3), [f"{n:,}" for n in BUDGETS])
    ax1.set_ylim(0, 1.12)
    ax1.set_yticks([0, .25, .5, .75, 1])
    ax1.set_ylabel("Share of the 4n cells")
    ax1.set_xlabel("Cells per visit n")
    fs.panel(ax1, "a", "Allocation chosen by PPS-risk (ticks above bars)", dx=-28, dy=8)
    leg = [Patch(color=c, label=f"Visit {k + 1}") for k, c in enumerate(colours)]
    leg += [Patch(facecolor="white", edgecolor=fs.INK, hatch=h, lw=.4, label=lab)
            for h, lab in (("", "Large-error target"), ("////", "MSE target"))]
    ax1.legend(handles=leg, ncols=3, loc="upper left", bbox_to_anchor=(-.04, -.3), fontsize=fs.SMALL_SIZE - .3,
               columnspacing=.9, handlelength=1.4)
    pairs = (("PPS-risk (LE)", "PPS-risk (LE) + allocation", "-", "o"),
             ("PPS-risk (MSE, ZZ)", "PPS-risk (MSE, ZZ) + allocation", (0, (6, 1.5, 1, 1.5)), "h"))
    damp_colour = {0.35: fs.GREEN, 0.9: fs.BLUE, 1.6: fs.VERMILLION}
    for k, (base, alloc, ls, marker) in enumerate(pairs):
        for d in DAMPINGS:
            ratio = []
            for n in BUDGETS:
                a = next(r for r in perf if r["rule"] == alloc and int(r["cells_per_visit"]) == n and float(r["damping"]) == d)
                b = next(r for r in perf if r["rule"] == base and int(r["cells_per_visit"]) == n and float(r["damping"]) == d)
                ratio.append(float(a["mse"]) / float(b["mse"]))
            ax2.plot(np.arange(3) + (k - .5) * .12, ratio, marker=marker, color=damp_colour[d], ls=ls, lw=.85, ms=3.2,
                     mfc="white" if k else damp_colour[d], mec=damp_colour[d])
    ax2.axhline(1, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)))
    ax2.set_yscale("log")
    ax2.set_yticks([.3, .5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    ax2.minorticks_off()
    ax2.set_ylim(.25, 3.5)
    ax2.set_xticks(range(3), [f"{n:,}" for n in BUDGETS])
    ax2.set_xlabel("Cells per visit n")
    ax2.set_ylabel("MSE with / without allocation")
    handles = [Line2D([], [], color=fs.INK, ls="-", marker="o", ms=3.2, lw=.85, label="Large-error target"),
               Line2D([], [], color=fs.INK, ls=(0, (6, 1.5, 1, 1.5)), marker="h", mfc="white", ms=3.2, lw=.85,
                      label="MSE target")]
    handles += [Line2D([], [], color=c, lw=1.6, label=f"True relaxation {d:g}") for d, c in damp_colour.items()]
    ax2.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.08, -.3), ncols=3, fontsize=fs.SMALL_SIZE - .3,
               columnspacing=.8, handlelength=2.0)
    fs.panel(ax2, "b", "Effect of allocation (same visit-time rule)", dx=-28, dy=8)
    fs.save(fig, RESULTS / "fig-allocation.pdf", "Cell allocation chosen by PPS-risk")
    fig.savefig(RESULTS / "fig-allocation.png", dpi=200)
    plt.close(fig)


def draw_proxy():
    proxy = rows("proxy-vs-simulated.csv")
    sel = rows("selected-schedules.csv")
    pairs, seen = [], set()
    for r in proxy:
        s = next(x for x in sel if x["rule"] == r["rule"] and x["cells_per_visit"] == r["cells_per_visit"])
        key = (r["damping"], r["cells_per_visit"], r["schedule"], s["counts"])
        if key not in seen:
            seen.add(key)
            times = np.array(json.loads(s["times"]))
            counts = np.array(json.loads(s["counts"]))
            rr = cr.ou_radii(times, EPS, float(r["damping"]))
            q = counts * 4 * rr**2 / (1 - rr**2)
            pairs.append(dict(r, zz_mse=cr.zz_mse_scales(times, q, WIDTH, (1.0,))[0]))
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    axes = [fs.place(fig, 14 + 60 * k, 7, 44, 38) for k in range(3)]
    marks = {"0.35": ("o", fs.GREEN), "0.9": ("s", fs.BLUE), "1.6": ("^", fs.VERMILLION)}
    spec = (("oracle_P_LE", "simulated_large_error_rate", 1e-4, 1, "Large-error rate", "Ziv–Zakai prediction"),
            ("oracle_MSE", "simulated_mse", 1e-3, 60, "MSE", "Interval-error prediction"),
            ("zz_mse", "simulated_mse", 1e-3, 60, "MSE", "Ziv–Zakai prediction"))
    for ax, (pred, sim, lo, hi, what, how) in zip(axes, spec):
        for d, (marker, color) in marks.items():
            sub = [p for p in pairs if p["damping"] == d]
            ax.scatter(np.maximum([float(p[pred]) for p in sub], lo), np.maximum([float(p[sim]) for p in sub], lo),
                       s=8, marker=marker, facecolor="white", edgecolor=color, lw=.7, label=f"True relaxation {d}", zorder=3)
        ax.plot((lo, hi), (lo, hi), color=fs.MUTED, lw=.6, ls=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{how}")
        ax.set_ylabel(f"Simulated {what if what == 'MSE' else what.lower()}")
    axes[0].legend(loc="upper left", fontsize=fs.SMALL_SIZE - .3)
    fs.panel(axes[0], "a", r"Large errors (floored at $10^{-4}$)", dx=-26, dy=6)
    fs.panel(axes[1], "b", "MSE, interval errors", dx=-26, dy=6)
    fs.panel(axes[2], "c", "MSE, Ziv–Zakai", dx=-26, dy=6)
    fs.save(fig, RESULTS / "fig-proxy-calibration.pdf", "Calibration of the PPS-risk predictions")
    fig.savefig(RESULTS / "fig-proxy-calibration.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    draw_main()
    draw_config_b()
    draw_allocation()
    draw_proxy()
    print("Figures written to results/.")
