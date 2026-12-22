"""Panels for the sequencing figure and the composed Supplementary figure.

    python -I seq-circadian/figures.py      # writes figures/fig-seq-circadian.pdf/.png

Each panel is drawn by a function panel_<name>(ax) that reads results/ and derived/ only,
so the main figure can be recomposed elsewhere:
    panel_plane        SCN neurons: collection means and covariance ellipses in the clock plane
    panel_angles       mean direction and covariance axis against circadian time
    panel_profiles     rate profiles from all 12 collections (exact aliases of the 4-h grid)
    panel_schedules    destructive replays: rivals excluded against neurons per collection
    panel_calibration  pilot-predicted against observed exclusion, every schedule
    panel_offsets      replicate fly plates: dispersion of the mean and of the axis
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import common as cm  # noqa: E402
import figstyle as fs  # noqa: E402

R = cm.RESULTS


def _collections(dataset="SCN neuron", plane="dynamic"):
    c = pd.read_csv(R / "collections.csv")
    return c[(c.dataset == dataset) & (c.plane == plane)].sort_values("time")


def panel_plane(ax):
    table = pd.read_csv(cm.DERIVED / "scn-plane-neuron.csv.gz")
    z = table["dyn_re"].to_numpy() + 1j * table["dyn_im"].to_numpy()
    t = table["time"].to_numpy()
    pilot = (table["part"] == "pilot").to_numpy()
    centre = np.mean([z[pilot & (t == ct)].mean() for ct in cm.SCN_TIMES])
    cmap = plt.get_cmap("twilight_shifted")
    pts = []
    for ct in cm.SCN_TIMES:
        zz = z[~pilot & (t == ct)] - centre
        m = zz.mean()
        c = zz - zz.mean()
        cov = np.cov(np.stack([c.real, c.imag]))
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        colour = cmap(((ct - 14) % 24) / 24)
        scale = 0.16
        ax.add_patch(Ellipse((m.real, m.imag), 2 * scale * np.sqrt(vals[1]), 2 * scale * np.sqrt(vals[0]), angle=angle,
                             facecolor="none", edgecolor=colour, lw=0.7, alpha=0.9))
        ax.plot(m.real, m.imag, "o", ms=3.2, color=colour, mec=fs.INK, mew=0.3, zorder=3)
        pts.append(m)
        if ct in (14, 26, 38, 50):
            dx, dy = {14: (3, 4), 26: (4, -7), 38: (-16, 4), 50: (4, -6)}[ct]
            ax.annotate(f"CT{ct}", (m.real, m.imag), xytext=(dx, dy), textcoords="offset points",
                        fontsize=fs.SMALL_SIZE, color=fs.MUTED,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
    pts = np.array(pts)
    ax.plot(pts.real, pts.imag, color=fs.FAINT, lw=0.6, zorder=1)
    ax.plot(0, 0, "+", color=fs.INK, ms=5, mew=0.8)
    ax.set_aspect("equal")
    lim = 1.15 * np.max(np.abs(pts)) + 0.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Clock plane 1")
    ax.set_ylabel("Clock plane 2")


def _unwrap(angles, times, rate, period):
    offset = np.angle(np.mean(np.exp(1j * 2 * np.pi / period * (angles - rate * times)))) * period / (2 * np.pi)
    line = offset + rate * times
    return angles + period * np.round((line - angles) / period), offset


def panel_angles(ax):
    fs.style_grid(ax, axis="y")
    c = _collections()
    t = c.time.to_numpy(float)
    mean_u, mean_off = _unwrap(c.mean_angle.to_numpy(), t, cm.TRUTH, 360.0)
    axis_u, axis_off = _unwrap(c.axis_angle.to_numpy(), t, cm.TRUTH / 2, 180.0)
    grid = np.linspace(12, 60, 2)
    small = c.p_cell.to_numpy() * c.n.to_numpy() < 40
    ax.plot(grid, mean_off + cm.TRUTH * grid, color=fs.BLUE, lw=1.15, alpha=0.65, zorder=2)
    ax.plot(t[~small], mean_u[~small], "o", ms=4.0, color=fs.BLUE, mec="white", mew=0.45, label="Mean direction", zorder=3)
    ax.plot(t[small], mean_u[small], "o", ms=3.8, mfc="white", mec=fs.BLUE, mew=0.9, zorder=3)
    ax.plot(grid, axis_off + cm.TRUTH / 2 * grid, color=fs.ORANGE, lw=1.15, alpha=0.75, zorder=2)
    ax.plot(t, axis_u, "s", ms=3.6, color=fs.ORANGE, mec="white", mew=0.45, label="Covariance axis", zorder=3)
    ax.set_xlabel("Circadian time (h)")
    ax.set_ylabel("Angle (°)")
    ax.set_xticks(cm.SCN_TIMES[::2])
    ax.legend(loc="upper left", frameon=False, handlelength=1.0, fontsize=6.1)
    ax.annotate("15.0°/h", (38, mean_off + cm.TRUTH * 38), xytext=(4, -10), textcoords="offset points",
                fontsize=6.2, fontweight="bold", color=fs.BLUE, ha="left", va="top")
    ax.annotate("7.5°/h", (44, axis_off + cm.TRUTH / 2 * 44), xytext=(4, -10), textcoords="offset points",
                fontsize=6.2, fontweight="bold", color=fs.ORANGE, ha="left")


def panel_profiles(ax):
    p = pd.read_csv(R / "profiles.csv")
    p = p[(p.dataset == "SCN neuron") & (p.plane == "dynamic")]
    ax.plot(p.rate, p.mean_profile, color=fs.BLUE, lw=0.9, label="Mean direction")
    ax.plot(p.rate, p.axis_profile, color=fs.ORANGE, lw=0.9, label="Covariance axis")
    for x, colour in ((15, fs.BLUE), (7.5, fs.ORANGE)):
        ax.axvline(x, color=colour, lw=0.6, ls=":")
    for x in (0, 12, 20, 30):
        ax.plot(x, -0.04, "v", color=fs.VERMILLION, ms=3, clip_on=False)
    ax.set_xlim(-90, 90)
    ax.set_ylim(-0.08, 1.32)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel("Rate (degrees per hour)")
    ax.set_ylabel("Normalized profile")
    ax.legend(loc="upper center", frameon=False, handlelength=1.0, fontsize=fs.SMALL_SIZE, ncol=2,
              columnspacing=0.8)


SCHEDULE_STYLES = [  # (label, selector, colour, marker)
    ("PPS max–min, 3 (14, 18, 54)", ("max-min separation", 3), fs.BLUE, "o"),
    ("Equal spacing, 3 (20 h)", ("equal 20 h", 3), fs.SLATE, "s"),
    ("Twice daily, 4 (12 h)", ("equal 12 h", 4), fs.MUTED, "D"),
    ("Daily, 2 (24 h)", ("equal 24 h", 2), fs.VERMILLION, "^"),
]


def panel_schedules(ax, event="excl all", tolerance="declared"):
    fs.style_grid(ax, axis="y")
    ax.axhspan(80, 105, color=fs.WASH, lw=0, zorder=0)
    nm = pd.read_csv(R / "design-named.csv")
    nm = nm[(nm.signal == "mean") & (nm.tolerance == tolerance) & (nm.event == event)]
    for label, (design, K), colour, marker in SCHEDULE_STYLES:
        s = nm[(nm.design == design) & (nm.K == K)].sort_values("n")
        ax.plot(s.n, 100 * s.observed, marker=marker, ms=3.8, mec="white", mew=0.45,
                lw=1.35 if design == "max-min separation" else 1.1, color=colour, label=label, zorder=3)
        if design == "max-min separation":
            ax.plot(s.n, 100 * s.predicted, ls="--", lw=0.95, color=colour, label="PPS, pilot prediction", zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400])
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_ylim(-4, 105)
    ax.set_xlabel("Neurons per collection")
    ax.set_ylabel("Ref. kept, 4 rivals excl. (%)", labelpad=1.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.4, fontsize=6.0)


def panel_calibration(ax, event="excl far", tolerance="declared"):
    """Pilot-predicted against observed exclusion for every three- and four-collection schedule and budget."""
    fs.style_grid(ax, axis="both")
    d = pd.read_csv(R / "design-replays.csv.gz")
    d = d[(d.signal == "mean") & (d.tolerance == tolerance) & (d.K >= 3)]
    ax.plot(100 * d[f"predicted {event}"], 100 * d[f"observed {event}"], "o", ms=1.8, mew=0, alpha=0.22,
            color=fs.BLUE, rasterized=True, zorder=2)
    ax.plot([0, 100], [0, 100], color=fs.INK, lw=0.8, ls="--", zorder=3)
    cal = pd.read_csv(R / "design-calibration.csv")
    r = cal[(cal.signal == "mean") & (cal.tolerance == tolerance) & (cal.event == event)].iloc[0]
    ax.text(.05, .95, f"MAE = {100 * r.mae:.1f} pp\nn = {len(d):,}", transform=ax.transAxes,
            va="top", ha="left", fontsize=5.9, color=fs.SLATE,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=fs.FAINT, lw=0.45, alpha=0.9))
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Predicted from pilot (%)")
    ax.set_ylabel("Observed (%)")


def panel_offsets(ax):
    fs.style_grid(ax, axis="y")
    d = pd.read_csv(R / "fly-plate-dispersion.csv")
    d = d[d.plane == "dynamic"].copy()
    times = [str(t) for t in cm.FLY_TIMES] + ["all"]
    x = np.r_[np.arange(len(cm.FLY_TIMES)), len(cm.FLY_TIMES) + .7]
    ax.axvspan(len(cm.FLY_TIMES) - .15, len(cm.FLY_TIMES) + 1.55, color=fs.WASH, lw=0, zorder=0)
    for condition, shift in (("LD", -0.18), ("DD", 0.18)):
        for signal, colour, marker in (("mean", fs.BLUE, "o"), ("axis", fs.ORANGE, "s")):
            s = d[(d.condition == condition) & (d.signal == signal)].set_index("time").loc[times]
            ax.plot(x + shift, s.dispersion, marker, ms=3.6, color=colour,
                    mfc=colour if condition == "LD" else "white",
                    mec="white" if condition == "LD" else colour,
                    mew=0.45 if condition == "LD" else 0.9,
                    label=f"{'Mean' if signal == 'mean' else 'Axis'}, {condition}", zorder=3)
    ax.axhline(1, color=fs.MUTED, lw=0.7, ls="--", zorder=1)
    ax.axvline(len(cm.FLY_TIMES) - .15, color=fs.FAINT, lw=.7, zorder=1)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(cm.FLY_TIMES) + 1.45)
    ax.set_ylim(0.5, 1e4)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}" for t in cm.FLY_TIMES] + ["All"])
    ax.set_xlabel("Time of day (h)")
    ax.set_ylabel("Between-plate dispersion")
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=5.9, handletextpad=0.15,
              borderaxespad=.1, labelspacing=.18)


def main():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    axes = [fs.place(fig, 14, 8, 42, 42), fs.place(fig, 76, 8, 42, 42), fs.place(fig, 136, 8, 42, 42),
            fs.place(fig, 14, 70, 42, 44), fs.place(fig, 76, 70, 42, 44), fs.place(fig, 136, 70, 42, 44)]
    panel_plane(axes[0])
    panel_angles(axes[1])
    panel_profiles(axes[2])
    panel_schedules(axes[3])
    panel_calibration(axes[4])
    panel_offsets(axes[5])
    titles = ["SCN neurons, 12 collections", "Rotation in circadian time", "Rate from all collections",
              "Destructive replays", "Prediction from a 20% pilot", "Replicate fly plates"]
    for ax, letter, title in zip(axes, "abcdef", titles):
        fs.panel(ax, letter, title, dx=-26)
    cm.FIGURES.mkdir(exist_ok=True)
    fs.save(fig, cm.FIGURES / "fig-seq-circadian.pdf", "Circadian single-cell sequencing time courses")
    fig.savefig(cm.FIGURES / "fig-seq-circadian.png", dpi=300)
    print("wrote figures/fig-seq-circadian.pdf and .png")


if __name__ == "__main__":
    main()
