"""Figures of the RPE1 sequencing analysis.

Each panel is drawn by a panel_<name>(ax) function that reads results/ and derived/, so
that a main figure can recompose any of them. `python -I figures.py` writes the
composed Supplementary figure figures/seq-rpe1.pdf (and .png) and a three-panel row
figures/seq-rpe1-row.pdf proposed for the main figure.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402
import seqcommon as sc  # noqa: E402

PLANE_STYLE = {
    "live FUCCI": dict(color=fs.SLATE, ls="-", label="Live FUCCI (imaged)"),
    "seq-FUCCI": dict(color=fs.ORANGE, ls="--", label="FUCCI of sequenced cells"),
    "expression": dict(color=fs.BLUE, ls="-", label="Expression plane"),
}
SCHEDULE_STYLE = {
    "equal": dict(color=fs.SLATE, marker="s", ls=":", label="Equal (0, 3, 6 h)"),
    "shifted": dict(color=fs.VERMILLION, marker="v", ls="--", label="Shifted (0, 2 h 35 min, 6 h)"),
    "window-early": dict(color=fs.GREEN, marker="^", ls="-.", label="Quarter turn (0, 1.5, 6 h)"),
    "window-late": dict(color=fs.PURPLE, marker="D", ls="-.", label="Quarter turn (0, 4.5, 6 h)"),
    "planned": dict(color=fs.BLUE, marker="o", ls="-", label="Planned from pilot"),
}


def _read(name):
    return pd.read_csv(sc.RESULTS / name)


def panel_plane(ax, max_cells=None):
    cells = sc.load_cells()
    plane = pd.read_csv(sc.DERIVED / "plane-coordinates.csv.gz")
    load = _read("plane-loadings.csv")
    order = np.argsort(plane.relative_position.to_numpy())
    if max_cells:
        order = order[:: max(1, len(order) // max_cells)]
    art = ax.scatter(plane.x.to_numpy()[order], plane.y.to_numpy()[order], c=cells.position.to_numpy()[order],
                     cmap="twilight", vmin=1, vmax=300, s=1.2, lw=0, rasterized=True)
    for gene_set, colour, label in (("S", fs.GREEN, "S genes"), ("G2M", fs.VERMILLION, "G2/M genes")):
        d = load[load.set == gene_set][["loading_x", "loading_y"]].mean().to_numpy()
        d = d / np.hypot(*d) * 5.2
        ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.0))
        ax.text(d[0] * 1.06 + (0.0 if gene_set == "G2M" else 0.6), d[1] * 1.06 + (0.5 if gene_set == "G2M" else -1.3),
                label, color=colour, fontsize=fs.SMALL_SIZE, ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Expression PC 1 (S direction)")
    ax.set_ylabel("Expression PC 2")
    ax.set_aspect("equal", adjustable="datalim")
    return art


def panel_angle(ax):
    curve = _read("plane-angle-by-position.csv")
    agree = _read("plane-agreement.csv")
    for name, style in (("main", dict(color=fs.BLUE, ls="-", marker="o")),
                        ("held out", dict(color=fs.ORANGE, ls="--", marker=None))):
        part = curve[curve.plane == name]
        mid = (part.position_low + part.position_high) / 2
        ax.plot(mid, part.mean_angle_unwrapped_deg - part.mean_angle_unwrapped_deg.iloc[0], ms=2.2, lw=1.0,
                label="Fitted on all cells" if name == "main" else "Held-out half", **style)
    row = agree[(agree.variant == "main") & (agree.coordinate == "published position")].iloc[0]
    ax.text(0.03, 0.97, f"Fisher–Lee r = {row.circular_correlation:.2f}\nR = {row.resultant:.2f}",
            transform=ax.transAxes, va="top", fontsize=fs.SMALL_SIZE)
    ax.axvline(int(_read("cycle-coordinate-checks.csv").set_index("quantity").loc[
        "G1/S landmark (published position)", "value"]), color=fs.MUTED, lw=.6, ls=":")
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_xlabel("FUCCI order (published position)")
    ax.set_ylabel("Expression-plane angle (°)")
    ax.legend(loc="lower right", fontsize=fs.SMALL_SIZE - .3, handlelength=1.6)


def panel_information(ax, windows=("W1", "W2")):
    prof = _read("avatar-profiles.csv")
    for plane in ("live FUCCI", "seq-FUCCI", "expression"):
        st = PLANE_STYLE[plane]
        for i, w in enumerate(windows):
            part = prof[(prof.part == "gold") & (prof.plane == plane) & (prof.window == w)]
            ax.plot(part.age_h, part["info"], color=st["color"], ls=st["ls"], lw=1.0,
                    label=st["label"] if i == 0 else None)
    if len(windows) > 1:
        ax.axvline(6.5, color=fs.FAINT, lw=.6)
    ax.set_yscale("log")
    ax.set_xlabel("Hours after division")
    ax.set_ylabel("Angular information per cell")
    ax.legend(loc="lower left", fontsize=fs.SMALL_SIZE - .3, handlelength=1.8)


def panel_axis(ax):
    prof = _read("avatar-profiles.csv")
    summ = _read("avatar-summary.csv")
    for plane in ("live FUCCI", "seq-FUCCI", "expression"):
        st = PLANE_STYLE[plane]
        for w in ("W1", "W2"):
            part = prof[(prof.part == "gold") & (prof.plane == plane) & (prof.window == w)]
            ax.plot(part.age_h, part.axis_deg - part.axis_deg.iloc[0], color=st["color"], ls=st["ls"], lw=1.0,
                    label=st["label"] if w == "W1" else None)
    ax.axvline(6.5, color=fs.FAINT, lw=.6)
    ax.axhline(0, color=fs.FAINT, lw=.5)
    ax.set_xlabel("Hours after division")
    ax.set_ylabel("Axis change in window (°)")
    ax.legend(loc="upper left", fontsize=fs.SMALL_SIZE - .3, handlelength=1.8)
    del summ


def panel_cells(ax, window="W1", plane="expression", tolerance="declared", reference=True, max_valid_n=200):
    """Predicted and observed chance to keep the truth and exclude both rivals against cells per collection.

    Observed points are destructive replays (no cell used twice) up to max_valid_n; beyond it the public
    dataset cannot supply distinct sequenced cells at the requested early-G1 ages.
    """
    pred = _read("predictions.csv")
    rep = _read("replays.csv")
    base = (pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == window) & (pred.tolerance == tolerance)
    for schedule, st in SCHEDULE_STYLE.items():
        part = pred[base & (pred.plane == plane) & (pred.schedule == schedule)].sort_values("n")
        ax.plot(part.n, 100 * part.pred_kept_excl_both, color=st["color"], ls=st["ls"], lw=1.0, label=st["label"])
        obs = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == window) & (rep.plane == plane) &
                  (rep.schedule == schedule) & (rep.tolerance == tolerance) & (rep.n <= max_valid_n)].sort_values("n")
        if len(obs):
            ax.errorbar(obs.n, 100 * obs.obs_kept_excl_both_rate,
                        yerr=[100 * np.clip(obs.obs_kept_excl_both_rate - obs.obs_kept_excl_both_low, 0, None),
                              100 * np.clip(obs.obs_kept_excl_both_high - obs.obs_kept_excl_both_rate, 0, None)],
                        fmt=st["marker"], color=st["color"], ms=2.6, lw=.7, capsize=0, mfc="white", mew=.8)
    if reference:
        part = pred[base & (pred.plane == "live FUCCI") & (pred.schedule == "planned")].sort_values("n")
        ax.plot(part.n, 100 * part.pred_kept_excl_both, color=fs.MUTED, ls=(0, (1, 1.2)), lw=.9,
                label="Live FUCCI, planned")
        obs = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == window) &
                  (rep.plane == "live FUCCI") & (rep.schedule == "planned") & (rep.tolerance == tolerance) &
                  (rep.n <= max_valid_n)].sort_values("n")
        ax.errorbar(obs.n * 1.08, 100 * obs.obs_kept_excl_both_rate,
                    yerr=[100 * np.clip(obs.obs_kept_excl_both_rate - obs.obs_kept_excl_both_low, 0, None),
                          100 * np.clip(obs.obs_kept_excl_both_high - obs.obs_kept_excl_both_rate, 0, None)],
                    fmt="o", color=fs.MUTED, ms=2.4, lw=.7, capsize=0, mfc="white", mew=.8)
    ax.axhline(80, color=fs.FAINT, lw=.6)
    ax.set_xscale("log")
    ax.set_xlim(20, 12800)
    ax.set_ylim(-2, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Cells per collection")
    ax.set_ylabel("Reference kept, both rivals excluded (%)")
    ax.legend(loc="center right", fontsize=fs.SMALL_SIZE - .7, handlelength=1.8, ncol=1)


def panel_needed(ax):
    need = _read("cells-needed.csv")
    need = need[(need.mapping == "era") & (need["pool"] == "all")]
    schedules = list(SCHEDULE_STYLE)
    top = 2e4
    for j, (window, plane) in enumerate([(w, p) for w in ("W1", "W2") for p in ("live FUCCI", "seq-FUCCI", "expression")]):
        st = PLANE_STYLE[plane]
        for i, schedule in enumerate(schedules):
            row = need[(need.window == window) & (need.plane == plane) & (need.schedule == schedule)]
            if not len(row):
                continue
            v = float(row.n80_wald_declared_tolerance.iloc[0])
            x = i + (j % 3 - 1) * 0.22 + (0.0 if window == "W1" else 0.0)
            y = v if np.isfinite(v) and v < top else top
            ax.plot(x + (5.5 if window == "W2" else 0), y, marker="o" if np.isfinite(v) and v < top else "x",
                    color=st["color"], ms=3, mfc=st["color"] if window == "W1" else "white", mew=.8, ls="none",
                    label=st["label"] if (i == 4 and window == "W1") else None)
    ax.set_yscale("log")
    ax.set_ylim(20, top * 1.6)
    ticks = list(range(5)) + [5.5 + i for i in range(5)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["Eq", "Sh", "QE", "QL", "Pl"] * 2, fontsize=fs.SMALL_SIZE - .3)
    ax.text(2, top * 1.25, "0.5–6.5 h", ha="center", fontsize=fs.SMALL_SIZE)
    ax.text(7.5, top * 1.25, "6.5–12.5 h", ha="center", fontsize=fs.SMALL_SIZE)
    ax.set_ylabel("Cells per collection for 80%")
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.86), fontsize=fs.SMALL_SIZE - .5, handlelength=1.0)


def compose():
    fs.apply()
    sc.FIGURES.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    a = fs.place(fig, 12, 7, 46, 44)
    b = fs.place(fig, 72, 7, 44, 44)
    c = fs.place(fig, 132, 7, 46, 44)
    d = fs.place(fig, 12, 68, 46, 42)
    e = fs.place(fig, 72, 68, 46, 42)
    f = fs.place(fig, 132, 68, 46, 42)
    art = panel_plane(a)
    cax = fs.place(fig, 54, 9, 1.6, 16)
    cb = fig.colorbar(art, cax=cax, ticks=[1, 150, 300])
    cb.ax.tick_params(labelsize=fs.SMALL_SIZE - .5, length=1.5)
    cb.set_label("FUCCI order", fontsize=fs.SMALL_SIZE - .3, labelpad=1)
    cb.ax.yaxis.set_label_position("left")
    panel_angle(b)
    panel_information(c)
    panel_axis(d)
    panel_cells(e)
    panel_needed(f)
    for ax, letter, title in ((a, "a", "Transcriptome-only plane"), (b, "b", "One turn per cycle"),
                              (c, "c", "Information per cell"), (d, "d", "Axis rotation"),
                              (e, "e", "Sequenced snapshots, 0.5–6.5 h"), (f, "f", "Cells needed")):
        fs.panel(ax, letter, title, dx=-24)
    fs.save(fig, sc.FIGURES / "seq-rpe1.pdf", "RPE1 sequencing: planes, information and designs")
    fig.savefig(sc.FIGURES / "seq-rpe1.png", dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(fs.FULL_WIDTH, 58 * fs.MM))
    a = fs.place(fig, 12, 7, 44, 42)
    b = fs.place(fig, 72, 7, 44, 42)
    c = fs.place(fig, 132, 7, 46, 42)
    art = panel_plane(a)
    cax = fs.place(fig, 52, 9, 1.6, 15)
    cb = fig.colorbar(art, cax=cax, ticks=[1, 150, 300])
    cb.ax.tick_params(labelsize=fs.SMALL_SIZE - .5, length=1.5)
    panel_information(b)
    panel_cells(c)
    for ax, letter, title in ((a, "a", "Transcriptome-only plane"), (b, "b", "Information per cell"),
                              (c, "c", "Sequenced snapshots")):
        fs.panel(ax, letter, title, dx=-24)
    fs.save(fig, sc.FIGURES / "seq-rpe1-row.pdf", "RPE1 sequencing: main-figure row")
    fig.savefig(sc.FIGURES / "seq-rpe1-row.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    compose()
