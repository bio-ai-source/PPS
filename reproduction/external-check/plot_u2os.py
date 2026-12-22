"""Draw the U2OS figure (Supplementary Fig. 1) from the archived calculation tables."""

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
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    dense = fs.place(fig, 14.0, 9.5, 71.0, 42.0)
    phase = fs.place(fig, 105.0, 9.5, 71.0, 42.0)

    fs.style_grid(dense, axis="y")
    colors = {"A": fs.BLUE, "B": fs.VERMILLION}
    angles = [r for r in rows("dense.csv") if r["start_min"] == "0"]
    for cohort, n in (("A", 12), ("B", 13)):
        selected = [r for r in angles if r["cohort"] == cohort]
        ts = np.array([float(r["minutes_from_telophase"]) / 60 for r in selected])
        th = np.array([float(r["unwrapped_axis_deg"]) for r in selected])
        fit = np.array([float(r["fitted_axis_deg"]) for r in selected])
        slope, _ = np.polyfit(ts, th, 1)
        rate = f"{slope:.2f}".replace("-", "−")
        dense.plot(ts, th, color=colors[cohort], lw=1.4, label=f"Subset {cohort} ({n} cells; {rate}°/h)", zorder=3)
        dense.plot(ts, fit, color=colors[cohort], lw=.95, ls=(0, (4, 2)), alpha=0.85, zorder=2)

    fs.style_grid(phase, axis="y")
    parts = [r for r in rows("phase-decomposition.csv") if r["start_min"] == "0"]
    ts = np.array([float(r["minutes_from_telophase"]) / 60 for r in parts])
    curves = {}
    for field, rate_field, color, label in (
            ("total_axis_deg", "total_rate_deg_h", fs.SLATE, "Total covariance"),
            ("within_phase_axis_deg", "within_phase_rate_deg_h", fs.GREEN, "Within PCNA phases")):
        th = np.array([float(r[field]) for r in parts])
        curves[field] = th
        slope, intercept = np.polyfit(ts, th, 1)
        np.testing.assert_allclose(slope, float(parts[0][rate_field]), rtol=0, atol=1e-9)
        rate = f"{slope:.2f}".replace("-", "−")
        phase.plot(ts, th, color=color, lw=1.4, label=f"{label} ({rate}°/h)", zorder=3)
        phase.plot(ts, intercept + slope * ts, color=color, lw=.95, ls=(0, (4, 2)), alpha=0.85, zorder=2)
    phase.fill_between(ts, curves["total_axis_deg"], curves["within_phase_axis_deg"],
                       color=fs.GREEN, alpha=0.10, lw=0, zorder=1)
    phase.text(5.85, 96, "82.1% slope retained\nafter phase centring", ha="right", va="top",
               fontsize=6.1, fontweight="medium", color=fs.GREEN,
               bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=fs.FAINT, lw=0.45, alpha=0.9))

    for axis, letter, title in ((dense, "a", "Two disjoint U2OS subsets"), (phase, "b", "Within-phase vs. total covariance")):
        axis.set(xlabel="Time after telophase (h)", ylabel="Axis angle (°)",
                 xticks=range(7), xlim=(-.15, 6.15), ylim=(28, 102), yticks=[40, 60, 80, 100])
        axis.legend(loc="lower left", fontsize=6.3, handlelength=1.6)
        fs.panel(axis, letter, title, dx=-28)
    fs.save(fig, ROOT / "u2os-check.pdf", "Dense covariance axes in U2OS trajectories")
    plt.close(fig)


if __name__ == "__main__":
    main()
