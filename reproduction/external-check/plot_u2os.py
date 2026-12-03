"""Draw the U2OS figure (Supplementary Fig. 3) from the archived calculation tables."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT.parent))
import figstyle as fs


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 64 * fs.MM))
    dense = fs.place(fig, 14.0, 8.5, 71.0, 40.0)
    phase = fs.place(fig, 106.0, 8.5, 71.0, 40.0)
    colors = {"A": fs.BLUE, "B": fs.VERMILLION}
    angles = [r for r in rows("dense.csv") if r["start_min"] == "0"]
    for cohort, n in (("A", 12), ("B", 13)):
        selected = [r for r in angles if r["cohort"] == cohort]
        ts = np.array([float(r["minutes_from_telophase"]) / 60 for r in selected])
        th = np.array([float(r["unwrapped_axis_deg"]) for r in selected])
        fit = np.array([float(r["fitted_axis_deg"]) for r in selected])
        dense.plot(ts, th, color=colors[cohort], label=f"Subset {cohort} ({n} cells)")
        dense.plot(ts, fit, color=colors[cohort], lw=.8, ls=(0, (4, 2)))

    # Total covariance of all 25 cells and its within-phase part (PCNA annotation).
    parts = [r for r in rows("phase-decomposition.csv") if r["start_min"] == "0"]
    ts = np.array([float(r["minutes_from_telophase"]) / 60 for r in parts])
    for field, rate_field, color, label in (
            ("total_axis_deg", "total_rate_deg_h", fs.SLATE, "Total covariance"),
            ("within_phase_axis_deg", "within_phase_rate_deg_h", fs.GREEN, "Within PCNA phases")):
        th = np.array([float(r[field]) for r in parts])
        slope, intercept = np.polyfit(ts, th, 1)
        # The fitted slope must agree with the archived dense rate.
        np.testing.assert_allclose(slope, float(parts[0][rate_field]), rtol=0, atol=1e-9)
        rate = f"{slope:.2f}".replace("-", "−")
        phase.plot(ts, th, color=color, label=f"{label} ({rate}° per h)")
        phase.plot(ts, intercept + slope * ts, color=color, lw=.8, ls=(0, (4, 2)))

    for axis, letter, title in ((dense, "a", "Two disjoint subsets"), (phase, "b", "Phase composition")):
        axis.set(xlabel="Time after telophase (h)", ylabel="Axis angle (degrees)",
                 xticks=range(7), xlim=(-.1, 6.1), ylim=(28, 101), yticks=[40, 60, 80, 100])
        axis.legend(loc="lower left")
        fs.panel(axis, letter, title, dx=-30)
    fs.save(fig, ROOT / "u2os-check.pdf", "Dense covariance axes in U2OS trajectories")
    plt.close(fig)


if __name__ == "__main__":
    main()
