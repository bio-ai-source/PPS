"""Draw main Fig. 5 from the RPE1 summary tables."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER))
import figstyle as fs

THRESHOLD = 6.25  # tolerance at which the two rate families overlap for the shifted schedule (degrees)


def rows(filename):
    with (PAPER / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(data, field):
    return np.array([float(r[field]) for r in data])


def main():
    dense = rows("source-data/rpe1/dense-reference.csv")
    scan = rows("rpe1-windows/results/window-replay.csv")
    bands = rows("model-tolerance/tolerance-replay.csv")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    a = fs.place(fig, 14.0, 8.5, 72.0, 38.0)
    b = fs.place(fig, 105.0, 8.5, 72.0, 38.0)
    c = fs.place(fig, 14.0, 73.5, 72.0, 38.0)
    d = fs.place(fig, 105.0, 73.5, 72.0, 38.0)

    # a and b: dense reference of half A and its departures from the fitted lines.
    for origin, color in [(0, fs.SLATE), (6, fs.BLUE)]:
        part = [r for r in dense if int(r["start_frame"]) == origin]
        t = values(part, "hours")
        theta, fitted = (values(part, f) for f in ("reference_angle_deg", "fitted_angle_deg"))
        if origin == 0:
            a.fill_between(t, values(part, "reference_angle_lower_deg"), values(part, "reference_angle_upper_deg"),
                           color=fs.FAINT, alpha=.55, linewidth=0, label="95% interval")
            a.plot(t, theta, color=fs.SLATE, label="Population axis")
            a.plot(t, fitted, color=fs.VERMILLION, lw=1.0, ls=(0, (4, 2)), label="Least-squares line")
        b.plot(t, theta - fitted, color=color, label=f"Window from {origin * 5} min")
    for ax in (a, b):
        ax.set_xlabel("Time since window start (h)")
        ax.set_xticks(range(7))
        ax.set_xlim(-.15, 6.15)
    a.set_ylabel("Axis angle (degrees)")
    a.set_yticks([-200, -150, -100, -50])
    handles, labels = a.get_legend_handles_labels()
    a.legend([handles[1], handles[2], handles[0]], [labels[1], labels[2], labels[0]], loc="upper right")
    b.axhline(0, color=fs.MUTED, lw=.6, zorder=0)
    b.set_ylabel("Deviation from fitted line (degrees)")
    b.set_yticks([-10, 0, 10, 20, 30])
    b.legend(loc="upper right")
    fs.panel(a, "a", "Dense reference from frame 0", dx=-34)
    fs.panel(b, "b", "Departure from each fitted line", dx=-34)

    # c: exclusion under the shifted schedule for every window origin and both reference halves.
    for half, color, marker in [("A", fs.BLUE, "o"), ("B", fs.VERMILLION, "s")]:
        part = [r for r in scan if r["reference_half"] == half and r["schedule"] == "shifted"]
        for field, pattern, filled, outcome in [("keep_exclude_plus", "-", True, "upper rival"),
                                                ("keep_exclude_both", (0, (4, 2)), False, "both rivals")]:
            c.plot(values(part, "start_minutes"), 100 * values(part, field) / values(part, "trials"),
                   ls=pattern, color=color, marker=marker, ms=3.6 if filled else 3.2,
                   mfc=color if filled else "white", mec="white" if filled else color,
                   mew=.5 if filled else .9, label=f"Reference {half}, {outcome}", clip_on=False)
    c.set(xlabel="Start of six-hour window (min after origin)", ylabel="Reference retained, rival excluded (%)",
          xlim=(-2, 62), ylim=(-2, 100), xticks=range(0, 61, 10), yticks=[0, 25, 50, 75, 100])
    c.legend(loc="lower center", bbox_to_anchor=(.5, 1.035), ncols=2, columnspacing=1.6, borderaxespad=0)
    fs.panel(c, "c", "Rival exclusion by window start", dx=-34, dy=27)

    # d: declared tolerance, reference half A at the 30-min origin.
    part = [r for r in bands if r["origin_frame"] == "6" and r["schedule"] == "shifted"]
    tolerance, trials = values(part, "tolerance_deg"), values(part, "trials")
    d.axvline(THRESHOLD, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=0)
    series = [("reference_kept", fs.SLATE, "-", "D", True, "Reference retained"),
              ("reference_kept_positive_alias_excluded", fs.BLUE, "-", "o", True, "Retained, upper rival excluded"),
              ("reference_kept_both_aliases_excluded", fs.BLUE, (0, (4, 2)), "o", False, "Retained, both rivals excluded")]
    for field, color, pattern, marker, filled, label in series:
        d.plot(tolerance, 100 * values(part, field) / trials, ls=pattern, color=color, marker=marker,
               ms=3.6 if filled else 3.2, mfc=color if filled else "white", mec="white" if filled else color,
               mew=.5 if filled else .9, label=label, clip_on=False)
    d.set(xlabel="Declared tolerance per visit (degrees)", ylabel="Replays (%)", xlim=(-.4, 15.4),
          ylim=(-2, 102), xticks=[0, 5, 10, 15], yticks=[0, 25, 50, 75, 100])
    d.annotate("overlap threshold, 6.25°", xy=(THRESHOLD, 70), xytext=(3, 0), textcoords="offset points",
               ha="left", va="center", fontsize=fs.SMALL_SIZE + .2)
    d.legend(loc="center right", bbox_to_anchor=(1.0, .42))
    fs.panel(d, "d", "Effect of a declared axis tolerance", dx=-34, dy=27)

    fs.save(fig, PAPER / "figures" / "rpe1-sensitivity.pdf", "Model fit and rival exclusion in RPE1 trajectories")
    plt.close(fig)


if __name__ == "__main__":
    main()
