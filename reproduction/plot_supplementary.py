"""Draw Supplementary Figs. 1 and 2 from the archived RPE1 tables.

Supplementary Fig. 1 reads source-data/rpe1/one-hour-changes.csv and
source-data/rpe1/dense-reference.csv; Supplementary Fig. 2 reads
rpe1-transfer/results/schedule-transfer.csv. Supplementary Fig. 3 is drawn by
external-check/plot_u2os.py.

Run from the paper directory:  python plot_supplementary.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import figstyle as fs

PAPER = Path(__file__).resolve().parent
SHIFTED_VISIT = 31 / 12          # middle visit of the shifted schedule, hours after the window start


def rows(relative):
    with (PAPER / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(data, field):
    return np.array([float(r[field]) for r in data])


def rpe1_axes(target):
    """One-hour changes of the covariance axis and the dense reference from frame 0."""
    changes = rows("source-data/rpe1/one-hour-changes.csv")
    dense = [r for r in rows("source-data/rpe1/dense-reference.csv") if int(r["start_frame"]) == 0]
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 64 * fs.MM))
    a = fs.place(fig, 14.0, 8.5, 70.0, 40.0)
    b = fs.place(fig, 105.0, 8.5, 72.0, 40.0)

    x = np.arange(len(changes))
    observed = values(changes, "observed_angle_change_degrees")
    lower = values(changes, "paired_track_resampling_lower")
    upper = values(changes, "paired_track_resampling_upper")
    a.errorbar(x, observed, yerr=[observed - lower, upper - observed], ls="none", color=fs.SLATE,
               elinewidth=.8, capsize=2.2, capthick=.8, zorder=2)
    a.plot(x, observed, "o", ms=4.6, color=fs.SLATE, mec="white", mew=.6, zorder=3)
    a.set_xticks(x, [f"{r['start_frame']}–{r['end_frame']}" for r in changes])
    a.set(xlim=(-.5, len(changes) - .5), ylim=(-30, -5), yticks=[-30, -25, -20, -15, -10, -5],
          xlabel="Frames (5 min per frame)", ylabel="Axis change in one hour (degrees)")
    fs.panel(a, "a", "One-hour axis changes", dx=-34)

    t = values(dense, "hours")
    theta = values(dense, "reference_angle_deg")
    band = b.fill_between(t, values(dense, "reference_angle_lower_deg"), values(dense, "reference_angle_upper_deg"),
                          color=fs.FAINT, alpha=.55, linewidth=0)
    axis, = b.plot(t, theta, color=fs.SLATE)
    line, = b.plot(t, values(dense, "fitted_angle_deg"), color=fs.VERMILLION, lw=1.0, ls=(0, (4, 2)))
    equal = [float(np.interp(v, t, theta)) for v in (0, 3, 6)]
    visits, = b.plot((0, 3, 6), equal, "o", ms=4.8, color=fs.SLATE, mec="white", mew=.7, ls="none", zorder=4,
                     clip_on=False)
    moved, = b.plot(SHIFTED_VISIT, float(np.interp(SHIFTED_VISIT, t, theta)), "D", ms=4.6, mfc="white",
                    mec=fs.BLUE, mew=1.0, ls="none", zorder=5)
    b.set(xlim=(-.15, 6.15), xticks=range(7), yticks=[-200, -150, -100, -50],
          xlabel="Time since the first frame (h)", ylabel="Unwrapped axis angle (degrees)")
    b.legend([axis, line, band, visits, moved],
             ["Population axis, 5 min resolution", "Constant-slope fit", "95% interval",
              "Equally spaced visits", "Earlier middle visit"], loc="upper right", handlelength=2.2)
    fs.panel(b, "b", "Dense reference from the first frame", dx=-34)
    fs.save(fig, target, "Covariance-axis changes and dense reference in untreated RPE1 fluorescence")
    plt.close(fig)


# Marker sizes and drawing order: coincident outcomes remain visible as a dot inside a ring.
SIZES = {("D", True): 6.4, ("o", True): 3.4, ("o", False): 5.0}
ORDER = {("D", True): 2, ("o", False): 3, ("o", True): 4}


def rpe1_transfer(target):
    """Outcomes of the shifted schedule in the eight archive groups, at two window origins."""
    table = [r for r in rows("rpe1-transfer/results/schedule-transfer.csv") if r["schedule"] == "shifted"]
    prefixes = list(dict.fromkeys(r["filename_prefix"] for r in table))
    tracks = {r["filename_prefix"]: int(r["tracks"]) for r in table}
    series = (("reference_kept", "D", fs.SLATE, True, "Reference retained"),
              ("reference_kept_positive_alias_excluded", "o", fs.BLUE, True, "Retained, upper rival excluded"),
              ("reference_kept_both_aliases_excluded", "o", fs.BLUE, False, "Retained, both rivals excluded"))
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 76 * fs.MM))
    panels = [fs.place(fig, 34.0 + 74.5 * i, 9.5, 66.0, 46.0) for i in range(2)]
    y = np.arange(len(prefixes))
    for ax, frame, title in zip(panels, ("0", "6"), ("Window from frame 0", "Window from frame 6 (30 min)")):
        part = {r["filename_prefix"]: r for r in table if r["start_frame"] == frame}
        percent = {field: np.array([100 * int(part[p][field]) / int(part[p]["trials"]) for p in prefixes])
                   for field, *_ in series}
        ax.hlines(y, percent["reference_kept_both_aliases_excluded"], percent["reference_kept"],
                  color=fs.FAINT, lw=1.0, zorder=1)
        for field, marker, color, filled, _ in series:
            ax.plot(percent[field], y, marker, ms=SIZES[marker, filled], mfc=color if filled else "white",
                    mec="white" if filled else color, mew=.6 if filled else 1.0, ls="none",
                    zorder=ORDER[marker, filled], clip_on=False)
        ax.set(xlim=(-2, 100), ylim=(len(prefixes) - .5, -.5), xticks=[0, 25, 50, 75, 100],
               xlabel="Replays of the shifted schedule (%)")
        ax.set_title(title, loc="left", fontsize=fs.BASE_SIZE, pad=4)
        ax.set_yticks(y, [f"{p} ({tracks[p]:,})" for p in prefixes] if ax is panels[0] else [""] * len(y))
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
    panels[0].set_ylabel("Filename prefix (number of tracks)")
    handles = [Line2D([], [], marker=marker, ms=SIZES[marker, filled], mfc=color if filled else "white",
                      mec="white" if filled else color, mew=.6 if filled else 1.0, ls="none", label=label)
               for _, marker, color, filled, label in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.56, .01), ncols=3, columnspacing=2.2,
               handletextpad=.3)
    fs.save(fig, target, "Transfer of fixed reference slopes across archive groups")
    plt.close(fig)


if __name__ == "__main__":
    rpe1_axes(PAPER / "figures" / "supp-01-rpe1-axes.pdf")
    rpe1_transfer(PAPER / "figures" / "supp-02-rpe1-transfer.pdf")
