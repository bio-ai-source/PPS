"""Figures for the destructive RPE1 analyses (Matplotlib only, shared figstyle).

    python make_figures.py      # writes figures/*.pdf and figures/*.png (200 dpi)
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import common as cm  # noqa: E402
import figstyle as fs  # noqa: E402

SCHEDULE_STYLE = {  # colour, marker, label
    "equal": (fs.SLATE, "s", "Equal (0, 3, 6 h)"),
    "shifted": (fs.VERMILLION, "v", "Shifted (0, 2 h 35 min, 6 h)"),
    "window-early": (fs.PURPLE, "D", "Unweighted window, early (1.5 h)"),
    "window-late": (fs.ORANGE, "D", "Unweighted window, late (4.5 h)"),
    "planned": (fs.BLUE, "o", "Pilot-planned PPS"),
}
ORDER = ("equal", "shifted", "window-early", "window-late", "planned")
ACQ_LABEL = {a: a for a in cm.ACQUISITIONS}
ACQ_LABEL["0303"] = "0303*"


def f(row, key):
    return float(row[key])


def save(fig, name, title):
    cm.FIGURES.mkdir(parents=True, exist_ok=True)
    fs.save(fig, cm.FIGURES / f"{name}.pdf", title)
    fig.savefig(cm.FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def panel_reuse(ax, summary):
    """Destructive against with-replacement success on identical populations."""
    pairs = {}
    for r in summary:
        if r["population"].startswith("0303-A/B") or r["schedule"] != "shifted":
            continue
        key = (r["population"], r["origin"], r["n"])
        pairs.setdefault(key, {})[r["protocol"]] = r
    styles = {"kept": (fs.SLATE, "o", "Reference kept"), "kept_excl_up": (fs.BLUE, "^", "Kept, +60°/h excluded"),
              "kept_excl_both": (fs.VERMILLION, "s", "Kept, both excluded")}
    diffs = []
    for event, (colour, marker, label) in styles.items():
        x = np.array([100 * f(p["replacement"], f"{event}_rate") for p in pairs.values()])
        y = np.array([100 * f(p["destructive"], f"{event}_rate") for p in pairs.values()])
        diffs.append(y - x)
        ax.plot(x, y, ls="none", marker=marker, ms=3.0, mfc=colour, mec="white", mew=.4, color=colour,
                label=label, zorder=3)
    ax.plot([0, 100], [0, 100], color=fs.MUTED, lw=.6, ls=(0, (3, 2)), zorder=1)
    diffs = np.concatenate(diffs)
    ax.text(.04, .96, f"median |difference| {np.median(np.abs(diffs)):.2f} points\n"
                      f"largest {np.max(np.abs(diffs)):.1f} points", transform=ax.transAxes,
            va="top", fontsize=fs.SMALL_SIZE, color=fs.INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("With replacement (%)")
    ax.set_ylabel("Destructive, no reuse (%)")
    ax.legend(loc="lower right", handlelength=1.0, fontsize=fs.SMALL_SIZE)


def panel_schedules(ax, rows, origin=6, event="kept_excl_both"):
    sel = [r for r in rows if int(r["n"]) == 50 and int(r["origin"]) == origin]
    x = np.arange(len(ORDER))
    by_acq = {}
    for r in sel:
        by_acq.setdefault(r["acquisition"], {})[r["schedule"]] = 100 * f(r, f"obs_{event}_rate")
    for acq, values in by_acq.items():
        ax.plot(x, [values[s] for s in ORDER], color=fs.FAINT, lw=.5, zorder=1)
    for i, s in enumerate(ORDER):
        colour, marker, _ = SCHEDULE_STYLE[s]
        y = np.array([by_acq[a][s] for a in by_acq])
        jitter = np.linspace(-.12, .12, len(y))
        ax.plot(i + jitter, y, ls="none", marker=marker, ms=3.0, mfc=colour, mec="white", mew=.4, zorder=3)
        ax.plot([i - .22, i + .22], [np.median(y)] * 2, color=colour, lw=1.4, zorder=4)
    ax.set_xticks(x, ["Equal", "Shifted", "Window\nearly", "Window\nlate", "Pilot\nplanned"])
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Reference kept, both rivals\nexcluded (%)", labelpad=1.5)
    ax.tick_params(axis="x", labelsize=fs.SMALL_SIZE)


def panel_sync(ax, sync, origin=6):
    sel = [r for r in sync if int(r["origin"]) == origin]
    for schedule in ("shifted", "planned"):
        rows = sorted((r for r in sel if r["schedule"] == schedule), key=lambda r: int(r["jitter_min"]))
        colour, marker, label = SCHEDULE_STYLE[schedule]
        w = np.array([int(r["jitter_min"]) for r in rows])
        obs = np.array([100 * f(r, "obs_kept_excl_up_rate") for r in rows])
        lo = np.array([100 * f(r, "obs_kept_excl_up_low") for r in rows])
        hi = np.array([100 * f(r, "obs_kept_excl_up_high") for r in rows])
        gauss = np.array([100 * f(r, "pred_kept_excl_up") for r in rows])
        replay = np.array([100 * f(r, "pred_kept_excl_up_empirical") for r in rows])
        ax.errorbar(w, obs, yerr=[obs - lo, hi - obs], color=colour, ls="-", lw=1.1, marker=marker, ms=3.2,
                    mfc=colour, mec="white", mew=.4, capsize=1.4, elinewidth=.6)
        ax.plot(w, gauss, color=colour, ls=(0, (1.5, 1.5)), lw=.8, marker=marker, ms=2.8, mfc="white", mec=colour,
                mew=.6)
        ax.plot(w, replay, color=colour, ls=(0, (4, 1.5)), lw=.8)
    ax.set_xticks([0, 30, 60, 120])
    ax.set_xlabel("Synchronization window (min)")
    ax.set_ylabel("Reference kept, +60°/h\nexcluded (%)", labelpad=1.5)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    handles = [Line2D([], [], color=fs.INK, lw=1.1, marker="o", ms=3, mfc=fs.INK, label="Observed"),
               Line2D([], [], color=fs.INK, lw=.8, ls=(0, (1.5, 1.5)), marker="o", ms=2.8, mfc="white",
                      label="Gaussian pilot model"),
               Line2D([], [], color=fs.INK, lw=.8, ls=(0, (4, 1.5)), label="Pilot-bootstrap replay")]
    ax.legend(handles=handles, loc="lower right", fontsize=fs.SMALL_SIZE - .3, handlelength=1.8)


def panel_prediction(ax, rows, event="kept_excl_both", calib=None):
    for origin, fill in ((6, True), (0, False)):
        for s in ORDER[1:]:
            colour, marker, _ = SCHEDULE_STYLE[s]
            sel = [r for r in rows if int(r["n"]) == 50 and int(r["origin"]) == origin and r["schedule"] == s]
            x = np.array([100 * f(r, f"pred_{event}") for r in sel])
            y = np.array([100 * f(r, f"obs_{event}_rate") for r in sel])
            ax.plot(x, y, ls="none", marker=marker, ms=3.0, mfc=colour if fill else "white", mec=colour if not fill
                    else "white", mew=.6 if not fill else .4, zorder=3)
    ax.plot([0, 100], [0, 100], color=fs.MUTED, lw=.6, ls=(0, (3, 2)))
    if calib:
        ax.text(.04, .96, calib, transform=ax.transAxes, va="top", fontsize=fs.SMALL_SIZE)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Predicted from pilot, Gaussian model (%)")
    ax.set_ylabel("Observed in destructive replays (%)")
    handles = [Line2D([], [], ls="none", marker="o", ms=3, mfc=fs.INK, mec="white", label="Origin 30 min"),
               Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=fs.INK, label="Origin 0 min")]
    ax.legend(handles=handles, loc="lower right", fontsize=fs.SMALL_SIZE, handlelength=.8)


def panel_calibration(ax, calibrated, origin=6, schedule="shifted"):
    groups = [("Split halves\nn=100, repl.", lambda r: r["setting"] == "split halves" and r["protocol"] == "replacement-n100"),
              ("Pooled\nn=100", lambda r: r["population"] == "pooled"),
              ("9 acquisitions\nn=50 (median)", lambda r: r["population"] in cm.ACQUISITIONS)]
    # Calibration alone (no tolerance) is shown on observed (filled) and aligned (open) clouds;
    # the tolerance variants are shown on observed clouds.
    variants = [("wald", "none", fs.VERMILLION, "v", "Wald arcs", ("observed", "aligned")),
                ("bootstrap", "none", fs.BLUE, "o", "Bootstrap arcs", ("observed", "aligned")),
                ("wald", "declared", fs.GREEN, "s", "Wald + pilot tolerance", ("observed",)),
                ("bootstrap", "declared", fs.PURPLE, "D", "Bootstrap + pilot tolerance", ("observed",))]
    offsets = (-.33, -.22, -.08, .03, .18, .32)
    slot = 0
    for v, (arcs, tol, colour, marker, vlabel, datasets) in enumerate(variants):
        for data in datasets:
            fill = data == "observed"
            for g, (label, test) in enumerate(groups):
                sel = [r for r in calibrated if test(r) and int(r["origin"]) == origin and r["schedule"] == schedule
                       and r["arcs"] == arcs and r["tolerance"] == tol and r["data"] == data]
                values = 100 * np.array([f(r, "kept_rate") for r in sel])
                xpos = g + offsets[slot]
                if len(values) > 1:
                    ax.plot([xpos, xpos], [values.min(), values.max()], color=colour, lw=.6)
                ax.plot(xpos, np.median(values), ls="none", marker=marker, ms=3.2, mfc=colour if fill else "white",
                        mec=colour if not fill else "white", mew=.7 if not fill else .4, zorder=3,
                        label=vlabel if (g == 0 and fill) else None)
            slot += 1
    ax.axhline(95, color=fs.MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.tick_params(axis="x", labelsize=fs.SMALL_SIZE)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 95])
    ax.set_ylabel("Reference slope retained (%)")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=fs.INK, label="Aligned clouds (open)")]
    ax.legend(handles=handles, loc="lower left", fontsize=fs.SMALL_SIZE - .3, handlelength=.8, labelspacing=.25)


def panel_curvature(ax, origin=6):
    """Deviation of the destructive population axis from the reference line across acquisitions."""
    for name in cm.ACQUISITIONS:
        tracks = cm.population(name)
        _, gold_ids, dest_ids = cm.split(sorted(tracks), (0.2, 0.3, 0.5))
        g = cm.dense_line(cm.complex_matrix(tracks, gold_ids, 79), origin)
        d = cm.dense_line(cm.complex_matrix(tracks, dest_ids, 79), origin)
        resid = cm.wrap_axis_deg(d["angle"] - (g["intercept"] + g["slope"] * cm.TIMES))
        resid = resid - (resid.max() + resid.min()) / 2      # best common phase (minimax)
        ax.plot(cm.TIMES, resid, color=fs.SLATE, lw=.7, alpha=.8)
    for level, colour, label in ((6.25, fs.VERMILLION, "±6.25°: shifted schedule"),
                                 (22.5, fs.BLUE, "±22.5°: quarter-turn schedule")):
        ax.axhspan(-level, level, color=colour, alpha=.08, lw=0)
        ax.axhline(level, color=colour, lw=.5, ls=(0, (2, 2)))
        ax.axhline(-level, color=colour, lw=.5, ls=(0, (2, 2)))
    ax.text(.03, .97, "±22.5°: quarter-turn schedule", transform=ax.transAxes, fontsize=fs.SMALL_SIZE - .3,
            color=fs.BLUE, va="top")
    ax.text(.03, .11, "±6.25°: shifted schedule", transform=ax.transAxes,
            fontsize=fs.SMALL_SIZE - .3, color=fs.VERMILLION, va="bottom")
    ax.set_xlim(0, 6)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_ylim(-27, 27)
    ax.set_xlabel("Hours after window start")
    ax.set_ylabel("Axis minus reference line (°)")


def main_figure():
    fs.apply()
    summary = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    sync = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    calibrated = cm.read_csv(cm.RESULTS / "calibrated-summary.csv")
    calib = {(r["subset"], r["event"], r["predictor"]): r for r in cm.read_csv(cm.RESULTS / "prospective-calibration.csv")}
    c = calib["n=50, schedules other than equal", "kept_excl_both", "plug-in"]
    text = (f"MAE {100 * f(c, 'mean_abs_error'):.1f} points\n"
            f"slope {f(c, 'calibration_slope'):.2f} [{f(c, 'slope_low'):.2f}, {f(c, 'slope_high'):.2f}]")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    W, H = 44.0, 38.0
    lefts, tops = (13.0, 73.0, 133.0), (8.0, 70.0)
    axes = [fs.place(fig, l, t, W, H) for t in tops for l in lefts]
    panel_reuse(axes[0], summary)
    fs.panel(axes[0], "a", "Destructive vs. with replacement")
    panel_schedules(axes[1], rows)
    fs.panel(axes[1], "b", "Nine acquisitions, n = 50 per visit")
    panel_sync(axes[2], sync)
    fs.panel(axes[2], "c", "Synchronization error, n = 100")
    panel_prediction(axes[3], rows, calib=text)
    fs.panel(axes[3], "d", "Held-out prediction, both rivals")
    panel_calibration(axes[4], calibrated)
    fs.panel(axes[4], "e", "Retention of nominal 95% sets")
    panel_curvature(axes[5])
    fs.panel(axes[5], "f", "Departure from constant rotation")
    handles = [Line2D([], [], ls="none", marker=SCHEDULE_STYLE[s][1], ms=3.4, mfc=SCHEDULE_STYLE[s][0],
                      mec="white", label=SCHEDULE_STYLE[s][2]) for s in ORDER]
    fig.legend(handles=handles, loc="lower center", ncols=5, bbox_to_anchor=(.5, .0), fontsize=fs.SMALL_SIZE,
               handletextpad=.3, columnspacing=1.2)
    save(fig, "fig-rpe1-destructive", "Destructive emulation, held-out prediction and calibration in RPE1")


def supplementary_planning():
    fs.apply()
    scans = cm.read_csv(cm.RESULTS / "prospective-middle-scan.csv")
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 70 * fs.MM))
    axes = [fs.place(fig, 13 + 58 * i, 8, 48, 44) for i in range(3)]
    for origin, ax in zip((6, 0), axes[:2]):
        for name in cm.ACQUISITIONS:
            sel = sorted((r for r in scans if r["acquisition"] == name and int(r["origin"]) == origin
                          and int(r["n"]) == 50), key=lambda r: int(r["middle"]))
            m = np.array([int(r["middle"]) for r in sel]) / 12
            ax.plot(m, [100 * f(r, "pred_kept_excl_both") for r in sel], color=fs.SLATE, lw=.6, alpha=.8)
            chosen = next(r for r in rows if r["acquisition"] == name and int(r["origin"]) == origin
                          and int(r["n"]) == 50 and r["schedule"] == "planned")
            pick = next(r for r in sel if int(r["middle"]) == int(chosen["middle_frame"]))
            ax.plot(int(chosen["middle_frame"]) / 12, 100 * f(pick, "pred_kept_excl_both"), "o", ms=3,
                    mfc=fs.BLUE, mec="white", mew=.4, zorder=3)
        for frame, colour in ((31, fs.VERMILLION), (36, fs.SLATE), (18, fs.PURPLE), (54, fs.ORANGE)):
            ax.axvline(frame / 12, color=colour, lw=.6, ls=(0, (2, 2)))
        ax.set_xlabel("Middle visit (h from window start)")
        ax.set_ylabel("Predicted kept, both excluded (%)")
        ax.set_ylim(-2, 102)
        fs.panel(ax, "ab"[origin == 0], f"Pilot prediction, origin {'30' if origin == 6 else '0'} min")
    m = np.arange(6, 67)
    ax = axes[2]
    ax.plot(m / 12, [cm.overlap_threshold((0, k, 72)) for k in m], color=fs.BLUE, lw=1.1)
    ax.axhline(6.25, color=fs.VERMILLION, lw=.6, ls=(0, (2, 2)))
    ax.set_xlabel("Middle visit (h from window start)")
    ax.set_ylabel("Overlap threshold Λ/4 (°)")
    fs.panel(ax, "c", "Alias geometry for rivals ±60°/h")
    save(fig, "supp-rpe1-planning", "Pilot planning of the middle visit")


def supplementary_tolerance():
    fs.apply()
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    axes = [fs.place(fig, 13 + 58 * i, 8, 48, 40) for i in range(3)]
    for ax, event, title in zip(axes, ("kept", "kept_excl_up", "kept_excl_both"),
                                ("Reference kept", "Kept, +60°/h excluded", "Kept, both excluded")):
        for s in ("shifted", "planned"):
            colour, marker, _ = SCHEDULE_STYLE[s]
            for origin, fill in ((6, True), (0, False)):
                sel = [r for r in rows if int(r["n"]) == 50 and int(r["origin"]) == origin and r["schedule"] == s]
                x = [f(r, "overlap_threshold_deg") - f(r, "pilot_tolerance_deg") for r in sel]
                y = [100 * f(r, f"obs_{event}_rate") for r in sel]
                ax.plot(x, y, ls="none", marker=marker, ms=3, mfc=colour if fill else "white",
                        mec=colour if not fill else "white", mew=.6)
        ax.axvline(0, color=fs.MUTED, lw=.6, ls=(0, (2, 2)))
        ax.set_xlabel("Threshold minus pilot tolerance (°)")
        ax.set_ylabel("Observed (%)")
        ax.set_ylim(-3, 103)
        fs.panel(ax, "abc"[axes.index(ax)], title)
    save(fig, "supp-rpe1-tolerance", "Pilot tolerance margin against observed outcomes")


def supplementary_sync():
    fs.apply()
    sync = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    axes = [fs.place(fig, 13 + 58 * i, 8, 48, 40) for i in range(3)]
    for origin, fill in ((6, True), (0, False)):
        sel = sorted((r for r in sync if int(r["origin"]) == origin and r["schedule"] == "shifted"),
                     key=lambda r: int(r["jitter_min"]))
        w = [int(r["jitter_min"]) for r in sel]
        for k, colour in zip((1, 2, 3), (fs.SLATE, fs.BLUE, fs.GREEN)):
            axes[0].plot(w, [f(r, f"gold_gap_v{k}") for r in sel], color=colour, marker="o", ms=3,
                         mfc=colour if fill else "white", ls="-" if fill else (0, (2, 2)), lw=.9,
                         label=f"visit {k}" if fill else None)
        for s in ("shifted", "planned"):
            rows = sorted((r for r in sync if int(r["origin"]) == origin and r["schedule"] == s),
                          key=lambda r: int(r["jitter_min"]))
            colour, marker, _ = SCHEDULE_STYLE[s]
            axes[1].plot(w, [f(r, "pilot_psi_min") for r in rows], color=colour, marker=marker, ms=3,
                         mfc=colour if fill else "white", ls="-" if fill else (0, (2, 2)), lw=.9)
            for key, m in (("pred_kept_excl_both", marker), ("pred_kept_excl_both_empirical", "x")):
                axes[2].plot([100 * f(r, key) for r in rows],
                             [100 * f(r, "obs_kept_excl_both_rate") for r in rows], ls="none", marker=m, ms=3,
                             mfc=colour if fill else "white", mec=colour, color=colour)
    axes[2].legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, mfc=fs.INK, mec=fs.INK,
                                   label="Gaussian model"),
                            Line2D([], [], ls="none", marker="x", ms=3, color=fs.INK, label="Pilot replay")],
                   fontsize=fs.SMALL_SIZE, loc="upper left")
    axes[0].set_ylabel("Eigengap / trace at visit")
    axes[0].legend(fontsize=fs.SMALL_SIZE)
    axes[1].set_ylabel("Pilot Ψ at the ±60°/h rivals")
    axes[1].set_yscale("log")
    for ax in axes[:2]:
        ax.set_xticks([0, 30, 60, 120])
        ax.set_xlabel("Synchronization window (min)")
    axes[2].plot([0, 100], [0, 100], color=fs.MUTED, lw=.6, ls=(0, (3, 2)))
    axes[2].set_xlabel("Predicted kept, both excluded (%)")
    axes[2].set_ylabel("Observed (%)")
    for i, (ax, title) in enumerate(zip(axes, ("Anisotropy", "Separation", "Prediction"))):
        fs.panel(ax, "abc"[i], title)
    save(fig, "supp-rpe1-sync", "Synchronization error in destructive replays")


if __name__ == "__main__":
    main_figure()
    supplementary_planning()
    supplementary_tolerance()
    supplementary_sync()
    print("Figures written to", cm.FIGURES)
