"""Figures for the destructive RPE1 analyses (Matplotlib only, shared figstyle).

    python make_figures.py      # writes figures/*.pdf
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import common as cm  # noqa: E402
import figstyle as fs  # noqa: E402

SCHEDULE_STYLE = {
    "equal": (fs.SLATE, "s", "Equal (0, 3, 6 h)"),
    "shifted": (fs.VERMILLION, "v", "Shifted (0, 2 h 35 min, 6 h)"),
    "window-early": (fs.PURPLE, "D", "Quarter turn, early (0, 1.5, 6 h)"),
    "window-late": (fs.ORANGE, "D", "Quarter turn, late (0, 4.5, 6 h)"),
    "planned": (fs.BLUE, "o", "Pilot forecast"),
}
ORDER = ("equal", "shifted", "window-early", "window-late", "planned")


def f(row, key):
    return float(row[key])


def save(fig, name, title):
    cm.FIGURES.mkdir(parents=True, exist_ok=True)
    fs.save(fig, cm.FIGURES / f"{name}.pdf", title)
    plt.close(fig)


def panel_reuse(ax, summary):
    """Destructive against with-replacement success on identical populations."""
    fs.style_grid(ax, axis="both")
    pairs = {}
    for r in summary:
        if r["population"].startswith("0303-A/B") or r["schedule"] != "shifted":
            continue
        key = (r["population"], r["origin"], r["n"])
        pairs.setdefault(key, {})[r["protocol"]] = r
    styles = {"kept": (fs.SLATE, "o", "Reference kept"), "kept_excl_up": (fs.BLUE, "^", "Kept, +60°/h excl."),
              "kept_excl_both": (fs.VERMILLION, "s", "Kept, both excl.")}
    diffs = []
    for event, (colour, marker, label) in styles.items():
        x = np.array([100 * f(p["replacement"], f"{event}_rate") for p in pairs.values()])
        y = np.array([100 * f(p["destructive"], f"{event}_rate") for p in pairs.values()])
        diffs.append(y - x)
        ax.plot(x, y, ls="none", marker=marker, ms=3.5, mfc=colour, mec="white", mew=.45, color=colour,
                label=label, zorder=3)
    ax.plot([0, 100], [0, 100], color=fs.MUTED, lw=.75, ls=(0, (3, 2)), zorder=1)
    diffs = np.concatenate(diffs)
    ax.text(.04, .95, f"Median |Δ| = {np.median(np.abs(diffs)):.2f} pp", transform=ax.transAxes,
            va="top", ha="left", fontsize=6.2, color=fs.SLATE,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.FAINT, lw=0.45, alpha=0.9))
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("With replacement (%)")
    ax.set_ylabel("Destructive, no reuse (%)")
    ax.legend(loc="lower right", handlelength=1.0, fontsize=6.2, borderaxespad=.15, labelspacing=.25)


def panel_schedules(ax, rows, origin=6, event="kept_excl_both"):
    fs.style_grid(ax, axis="y")
    sel = [r for r in rows if int(r["n"]) == 50 and int(r["origin"]) == origin]
    x = np.arange(len(ORDER))
    by_acq = {}
    for r in sel:
        by_acq.setdefault(r["acquisition"], {})[r["schedule"]] = 100 * f(r, f"obs_{event}_rate")
    for acq, values in by_acq.items():
        ax.plot(x, [values[s] for s in ORDER], color=fs.FAINT, lw=.6, alpha=.85, zorder=1)
    for i, s in enumerate(ORDER):
        colour, marker, _ = SCHEDULE_STYLE[s]
        y = np.array([by_acq[a][s] for a in by_acq])
        jitter = np.linspace(-.12, .12, len(y))
        ax.plot(i + jitter, y, ls="none", marker=marker, ms=3.5, mfc=colour, mec="white", mew=.45, zorder=3)
        med = float(np.median(y))
        ax.plot([i - .24, i + .24], [med] * 2, color=colour, lw=1.8, zorder=4)
        dy = 6 if med < 85 else -8
        va = "bottom" if med < 85 else "top"
        ax.annotate(f"{med:.1f}%", (i, med), xytext=(0, dy), textcoords="offset points",
                    ha="center", va=va, fontsize=5.8, fontweight="bold", color=colour,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.78))
    ax.set_xticks(x, ["3 h", "2 h\n35 min", "1.5 h", "4.5 h", "Pilot"])
    ax.set_xlabel("Middle visit")
    ax.set_xlim(-0.48, 4.48)
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Reference kept, both rivals\nexcluded (%)", labelpad=1.5)


def panel_sync(ax, sync, origin=6):
    fs.style_grid(ax, axis="y")
    sel = [r for r in sync if int(r["origin"]) == origin]
    for schedule in ("shifted", "planned"):
        rows = sorted((r for r in sel if r["schedule"] == schedule), key=lambda r: int(r["jitter_min"]))
        colour, marker, _ = SCHEDULE_STYLE[schedule]
        w = np.array([int(r["jitter_min"]) for r in rows])
        obs = np.array([100 * f(r, "obs_kept_excl_up_rate") for r in rows])
        lo = np.array([100 * f(r, "obs_kept_excl_up_low") for r in rows])
        hi = np.array([100 * f(r, "obs_kept_excl_up_high") for r in rows])
        gauss = np.array([100 * f(r, "pred_kept_excl_up") for r in rows])
        replay = np.array([100 * f(r, "pred_kept_excl_up_empirical") for r in rows])
        ax.errorbar(w, obs, yerr=[obs - lo, hi - obs], color=colour, ls="-", lw=1.35, marker=marker, ms=3.8,
                    mfc=colour, mec="white", mew=.45, capsize=1.6, elinewidth=.7, zorder=4)
        ax.plot(w, gauss, color=colour, ls=(0, (1.4, 1.4)), lw=.9, marker=marker, ms=3.0, mfc="white", mec=colour,
                mew=.65, alpha=.85, zorder=2)
        ax.plot(w, replay, color=colour, ls=(0, (4, 1.6)), lw=1.05, zorder=3)
    ax.text(118, 84.5, "Forecast", color=fs.BLUE, fontsize=6.3, fontweight="bold", ha="right", va="top")
    ax.text(118, 66.5, "Shifted", color=fs.VERMILLION, fontsize=6.3, fontweight="bold", ha="right", va="bottom")
    ax.set_xticks([0, 30, 60, 120])
    ax.set_xlim(-6, 126)
    ax.set_xlabel("Release jitter window (min)")
    ax.set_ylabel("Reference kept, +60°/h\nexcluded (%)", labelpad=1.5)
    ax.set_ylim(-4, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    handles = [
        Line2D([], [], color=fs.INK, lw=1.35, marker="o", ms=3.4, mfc=fs.INK, mec="white", label="Observed"),
        Line2D([], [], color=fs.INK, lw=1.05, ls=(0, (4, 1.6)), label="Pilot bootstrap"),
        Line2D([], [], color=fs.INK, lw=.9, ls=(0, (1.4, 1.4)), marker="o", ms=2.8, mfc="white",
               label="Gaussian plug-in"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=5.9, handlelength=1.5, borderaxespad=.12,
              ncols=1, labelspacing=.22)


def panel_prediction(ax, rows, event="kept_excl_both", calib=None):
    fs.style_grid(ax, axis="both")
    for origin, fill in ((6, True), (0, False)):
        for s in ORDER[1:]:
            colour, marker, _ = SCHEDULE_STYLE[s]
            sel = [r for r in rows if int(r["n"]) == 50 and int(r["origin"]) == origin and r["schedule"] == s]
            x = np.array([100 * f(r, f"pred_{event}") for r in sel])
            y = np.array([100 * f(r, f"obs_{event}_rate") for r in sel])
            ax.plot(x, y, ls="none", marker=marker, ms=3.4, mfc=colour if fill else "white",
                    mec=colour if not fill else "white", mew=.75 if not fill else .45, zorder=3)
    ax.plot([0, 100], [0, 100], color=fs.MUTED, lw=.75, ls=(0, (3, 2)), zorder=1)
    if calib:
        ax.text(.04, .95, calib, transform=ax.transAxes, va="top", fontsize=6.1, color=fs.SLATE,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.FAINT, lw=0.45, alpha=0.9))
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Predicted from pilot (%)")
    ax.set_ylabel("Observed in replays (%)")
    handles = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc=fs.INK, mec="white", label="Origin 30 min"),
               Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=fs.INK, mew=.8, label="Origin 0 min")]
    ax.legend(handles=handles, loc="lower right", fontsize=6.2, handlelength=.8, borderaxespad=.15)


VARIANTS = [("wald", "none", "Wald"), ("wald", "declared", "Wald\n+ tol."),
            ("bootstrap", "none", "Boot."), ("bootstrap", "declared", "Boot.\n+ tol.")]


def panel_calibration(ax_kept, ax_joint, calibrated, origin=6, n=50):
    fs.style_grid(ax_kept, axis="y")
    fs.style_grid(ax_joint, axis="y")
    ax_kept.axhspan(95, 105, color=fs.WASH, lw=0, zorder=0)
    sel = [r for r in calibrated if r["population"] in cm.ACQUISITIONS and int(r["origin"]) == origin
           and int(r["n"]) == n]
    offsets = {("shifted", "observed"): -.26, ("shifted", "aligned"): -.09,
               ("planned", "observed"): .09, ("planned", "aligned"): .26}
    for ax, key in ((ax_kept, "kept_rate"), (ax_joint, "kept_excl_both_rate")):
        for i, (arcs, tol, _) in enumerate(VARIANTS):
            for (schedule, data), dx in offsets.items():
                colour, marker, _ = SCHEDULE_STYLE[schedule]
                v = 100 * np.array([f(r, key) for r in sel if r["schedule"] == schedule and r["arcs"] == arcs
                                    and r["tolerance"] == tol and r["data"] == data])
                ax.plot([i + dx] * 2, [v.min(), v.max()], color=colour, lw=.85, alpha=0.8, zorder=2)
                filled = data == "observed"
                ax.plot(i + dx, np.median(v), ls="none", marker=marker, ms=3.9, zorder=3,
                        mfc=colour if filled else "white", mec="white" if filled else colour,
                        mew=.45 if filled else .85)
        ax.set_xlim(-.55, len(VARIANTS) - .45)
        ax.set_ylim(-5, 106)
        ax.set_yticks([0, 50, 100])
    ax_kept.axhline(95, color=fs.MUTED, lw=.65, ls=(0, (2.5, 1.5)), zorder=1)
    ax_kept.set_xticks(range(len(VARIANTS)), [])
    ax_joint.set_xticks(range(len(VARIANTS)), [v[2] for v in VARIANTS])
    ax_kept.set_ylabel("Retained (%)")
    ax_joint.set_ylabel("Joint (%)")


def panel_curvature(ax, origin=6):
    fs.style_grid(ax, axis="y")
    ax.axhline(0, color=fs.MUTED, lw=.6, zorder=1)
    plotted = []
    for name in cm.ACQUISITIONS:
        tracks = cm.population(name)
        _, gold_ids, dest_ids = cm.split(sorted(tracks), (0.2, 0.3, 0.5))
        g = cm.dense_line(cm.complex_matrix(tracks, gold_ids, 79), origin)
        d = cm.dense_line(cm.complex_matrix(tracks, dest_ids, 79), origin)
        resid = cm.wrap_axis_deg(d["angle"] - (g["intercept"] + g["slope"] * cm.TIMES))
        resid = resid - (resid.max() + resid.min()) / 2
        ax.plot(cm.TIMES, resid, color=fs.SLATE, lw=.85, alpha=.78, zorder=3)
        plotted.extend(dict(acquisition=name, hours_after_window_start=t, centred_residual_deg=r)
                       for t, r in zip(cm.TIMES, resid))
    cm.write_csv(cm.RESULTS / "fig5f-curvature.csv", plotted)
    handles = []
    for level, colour, alpha, label in ((22.5, fs.BLUE, .08, "Quarter-turn η* (±22.5°)"),
                                        (6.25, fs.VERMILLION, .14, "Shifted η* (±6.25°)")):
        ax.axhspan(-level, level, color=colour, alpha=alpha, lw=0, zorder=0)
        ax.axhline(level, color=colour, lw=.65, ls=(0, (2.5, 1.5)), alpha=.75, zorder=2)
        ax.axhline(-level, color=colour, lw=.65, ls=(0, (2.5, 1.5)), alpha=.75, zorder=2)
        handles.append(Patch(facecolor=colour, alpha=min(0.35, alpha + .15), edgecolor=colour, lw=0.5, label=label))
    ax.legend(handles=handles[::-1], loc="lower left", handlelength=1.2, borderaxespad=.18, fontsize=6.1)
    ax.set_xlim(0, 6)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_ylim(-36, 26)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel("Hours after window start")
    ax.set_ylabel("Axis minus reference line (°)")


def main_figure():
    fs.apply()
    summary = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    sync = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    calibrated = cm.read_csv(cm.RESULTS / "calibrated-summary.csv")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 130 * fs.MM))
    W_top, H = 44.5, 39.0
    lefts_top = (13.0, 73.0, 133.0)
    a, b, c3 = (fs.place(fig, l, 8.5, W_top, H) for l in lefts_top)
    W_bot = 71.0
    d_kept = fs.place(fig, 16.0, 66.5, W_bot, 17.5)
    d_joint = fs.place(fig, 16.0, 88.0, W_bot, 17.5)
    e_ax = fs.place(fig, 105.0, 66.5, W_bot, H)

    panel_reuse(a, summary)
    fs.panel(a, "a", "Destructive vs. with replacement")
    panel_schedules(b, rows)
    fs.panel(b, "b", "Nine acquisitions, n = 50 per visit")
    panel_sync(c3, sync)
    fs.panel(c3, "c", "Release jitter, n = 100")
    panel_calibration(d_kept, d_joint, calibrated)
    fs.panel(d_kept, "d", "Inference with and without tolerance")
    panel_curvature(e_ax)
    fs.panel(e_ax, "e", "Departure from constant rotation")

    handles = [Line2D([], [], ls="none", marker=SCHEDULE_STYLE[s][1], ms=4.0, mfc=SCHEDULE_STYLE[s][0],
                      mec="white", mew=0.45, label=SCHEDULE_STYLE[s][2]) for s in ORDER]
    handles += [Line2D([], [], ls="none", marker="o", ms=3.8, mfc=fs.INK, mec="white", label="Observed clouds (d)"),
                Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec=fs.INK, mew=.85,
                       label="Aligned clouds (d)")]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.50, 0.005), fontsize=6.5,
               handletextpad=.35, columnspacing=1.5, labelspacing=.28)
    save(fig, "fig-rpe1-destructive", "Destructive emulation and curvature-aware calibration in RPE1")


if __name__ == "__main__":
    main_figure()
