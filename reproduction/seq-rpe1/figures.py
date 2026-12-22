"""Figures of the RPE1 sequencing analysis.

Each panel is drawn by a panel_<name>(ax) function that reads results/ and derived/, so
that a main figure can recompose any of them. `python -I figures.py` writes the
composed Supplementary figure figures/seq-rpe1.pdf (and .png) and a three-panel row
figures/seq-rpe1-row.pdf.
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
    "live FUCCI": dict(color=fs.SLATE, ls="-", label="Live FUCCI"),
    "seq-FUCCI": dict(color=fs.ORANGE, ls="--", label="Sorted FUCCI"),
    "expression": dict(color=fs.BLUE, ls="-", label="RNA plane"),
}
SCHEDULE_STYLE = {
    "equal": dict(color=fs.SLATE, marker="s", ls=":", label="Equal"),
    "shifted": dict(color=fs.VERMILLION, marker="v", ls="--", label="Shifted"),
    "window-early": dict(color=fs.PURPLE, marker="D", ls="-.", label="Early quarter turn"),
    "window-late": dict(color=fs.ORANGE, marker="D", ls="-.", label="Late quarter turn"),
    "planned": dict(color=fs.BLUE, marker="o", ls="-", label="Pilot forecast"),
}


def _read(name):
    return pd.read_csv(sc.RESULTS / name)


def panel_plane(ax, max_cells=None):
    fs.style_grid(ax, axis="both")
    cells = sc.load_cells()
    plane = pd.read_csv(sc.DERIVED / "plane-coordinates.csv.gz")
    load = _read("plane-loadings.csv")
    order = np.argsort(plane.relative_position.to_numpy())
    if max_cells:
        order = order[:: max(1, len(order) // max_cells)]
    art = ax.scatter(plane.x.to_numpy()[order], plane.y.to_numpy()[order], c=cells.position.to_numpy()[order],
                     cmap="twilight_shifted", vmin=1, vmax=300, s=1.4, lw=0, alpha=0.85, rasterized=True, zorder=2)
    for gene_set, colour, label in (("S", fs.GREEN, "S genes"), ("G2M", fs.VERMILLION, "G2/M genes")):
        d = load[load.set == gene_set][["loading_x", "loading_y"]].mean().to_numpy()
        d = d / np.hypot(*d) * 5.2
        ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.25), zorder=4)
        ax.text(d[0] * 1.06 + (0.0 if gene_set == "G2M" else 1.2), d[1] * 1.06 + (1.2 if gene_set == "G2M" else -1.8),
                label, color=colour, fontsize=6.1, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=colour, lw=.65, alpha=0.94), zorder=5)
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
        "RFP rise landmark (published position)", "value"]), color=fs.MUTED, lw=.6, ls=":")
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_xlabel("FUCCI order (published position)")
    ax.set_ylabel("Expression-plane angle (°)")
    ax.legend(loc="lower right", fontsize=fs.SMALL_SIZE, handlelength=1.6)


def panel_information(ax, windows=("W1", "W2")):
    fs.style_grid(ax, axis="y")
    prof = _read("avatar-profiles.csv")
    for plane in ("live FUCCI", "seq-FUCCI", "expression"):
        st = PLANE_STYLE[plane]
        for i, w in enumerate(windows):
            part = prof[(prof.part == "gold") & (prof.plane == plane) & (prof.window == w)]
            ax.plot(part.age_h, part["info"], color=st["color"], ls=st["ls"],
                    lw=1.35 if plane == "expression" else 1.05,
                    label=st["label"] if i == 0 else None, zorder=3 if plane == "expression" else 2)
    if len(windows) > 1:
        ax.axvline(6.5, color=fs.MUTED, lw=.7, ls=(0, (2.5, 1.5)), alpha=0.75, zorder=1)
        ax.text(3.5, 22, "0.5–6.5 h", ha="center", va="bottom", fontsize=5.8, color=fs.MUTED)
        ax.text(9.5, 22, "6.5–12.5 h", ha="center", va="bottom", fontsize=5.8, color=fs.MUTED)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 42)
    ax.set_xlabel("Hours after division")
    ax.set_ylabel("Angular information per cell")
    ax.legend(loc="lower left", fontsize=6.1, handlelength=1.6, borderaxespad=.15, labelspacing=.2)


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
    ax.legend(loc="upper left", fontsize=fs.SMALL_SIZE, handlelength=1.8)
    del summ


def panel_cells(ax, window="W1", plane="expression", tolerance="declared", reference=True, max_valid_n=400):
    fs.style_grid(ax, axis="y")
    ax.axhspan(80, 105, color=fs.WASH, lw=0, zorder=0)
    pred = _read("predictions.csv")
    rep = _read("replays.csv")
    base = (pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == window) & (pred.tolerance == tolerance)
    for schedule, st in SCHEDULE_STYLE.items():
        part = pred[base & (pred.plane == plane) & (pred.schedule == schedule)].sort_values("n")
        ax.plot(part.n, 100 * part.pred_kept_excl_both, color=st["color"], ls=st["ls"],
                lw=1.4 if schedule == "planned" else 1.1, label=st["label"], zorder=3)
        obs = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == window) & (rep.plane == plane) &
                  (rep.schedule == schedule) & (rep.tolerance == tolerance) & (rep.n <= max_valid_n)].sort_values("n")
        if len(obs):
            ax.errorbar(obs.n, 100 * obs.obs_kept_excl_both_rate,
                        yerr=[100 * np.clip(obs.obs_kept_excl_both_rate - obs.obs_kept_excl_both_low, 0, None),
                              100 * np.clip(obs.obs_kept_excl_both_high - obs.obs_kept_excl_both_rate, 0, None)],
                        fmt=st["marker"], color=st["color"], ms=3.4, lw=.8, capsize=0, mfc="white", mew=.9, zorder=4)
    if reference:
        part = pred[base & (pred.plane == "live FUCCI") & (pred.schedule == "planned")].sort_values("n")
        ax.plot(part.n, 100 * part.pred_kept_excl_both, color=fs.MUTED, ls=(0, (1.4, 1.3)), lw=1.0,
                label="Live FUCCI readout", zorder=2)
        obs = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == window) &
                  (rep.plane == "live FUCCI") & (rep.schedule == "planned") & (rep.tolerance == tolerance) &
                  (rep.n <= max_valid_n)].sort_values("n")
        ax.errorbar(obs.n * 1.08, 100 * obs.obs_kept_excl_both_rate,
                    yerr=[100 * np.clip(obs.obs_kept_excl_both_rate - obs.obs_kept_excl_both_low, 0, None),
                          100 * np.clip(obs.obs_kept_excl_both_high - obs.obs_kept_excl_both_rate, 0, None)],
                    fmt="o", color=fs.MUTED, ms=2.8, lw=.75, capsize=0, mfc="white", mew=.85, zorder=3)
    ax.axhline(80, color=fs.MUTED, lw=.65, ls=(0, (2, 1.5)), zorder=1)
    ax.text(27, 4.5, "Equal & shifted: 0.0%", fontsize=5.8, color=fs.VERMILLION, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(22, 450)
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_ylim(-4, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Cells per collection")
    ax.set_ylabel("Reference kept, both rivals excl. (%)")
    ax.legend(loc="center right", fontsize=6.0, handlelength=1.6, ncol=1, borderaxespad=.12,
              labelspacing=.2)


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
    ax.set_xticklabels(["Eq", "Sh", "QE", "QL", "Pl"] * 2, fontsize=fs.SMALL_SIZE)
    ax.text(2, top * 1.25, "0.5–6.5 h", ha="center", fontsize=fs.SMALL_SIZE)
    ax.text(7.5, top * 1.25, "6.5–12.5 h", ha="center", fontsize=fs.SMALL_SIZE)
    ax.set_ylabel("Cells per collection for 80%")
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.86), fontsize=fs.SMALL_SIZE, handlelength=1.0)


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
    cb.ax.tick_params(labelsize=fs.SMALL_SIZE, length=1.5)
    cb.set_label("FUCCI order", fontsize=fs.SMALL_SIZE, labelpad=1)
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
    cb.ax.tick_params(labelsize=fs.SMALL_SIZE, length=1.5)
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
