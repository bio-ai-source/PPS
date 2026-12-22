"""Figures for the RPE1 biology analyses (Matplotlib only, shared figstyle).

    python rpe1-biology/figures.py

Writes fig-rpe1-biology.{pdf,png} and diagnostic biology figures.
Reads rpe1-biology/results/*.csv and, for panel a, the label arrays.
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np

from common import HERE, PAPER, RESULTS, UNTREATED, complex_matrix, load_groups, read_csv, write_csv

sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

SERIES = {g: ("early" if g <= "0603" else "late") for g in UNTREATED}
DESIGN_ORDER = ["Equal (0, 3, 6 h)", "Shifted (0, 2 h 35, 6 h)", "Unweighted window",
                "PPS, control weights", "PPS, drug weights", "PPS, drug weights, rivals from 10 deg/h"]
DESIGN_LABEL = {"Equal (0, 3, 6 h)": "Equal visits", "Shifted (0, 2 h 35, 6 h)": "Shifted (2 h 35 min)",
                "Unweighted window": "Unweighted window", "PPS, control weights": "PPS, untreated weights",
                "PPS, drug weights": "PPS, treated weights", "PPS, drug weights, rivals from 10 deg/h": "PPS, treated weights,\nrivals from 10°/h"}
DESIGN_STYLE = {"Equal (0, 3, 6 h)": (fs.SLATE, "s"), "Shifted (0, 2 h 35, 6 h)": (fs.VERMILLION, "v"),
                "Unweighted window": (fs.PURPLE, "D"), "PPS, control weights": (fs.SKY, "^"),
                "PPS, drug weights": (fs.BLUE, "o"), "PPS, drug weights, rivals from 10 deg/h": (fs.GREEN, "P")}
CONTROL, DRUG = fs.BLUE, fs.VERMILLION


def rows(name):
    return read_csv(RESULTS / name)


def num(values):
    return np.array([float(v) for v in values])


def unwrap_axial(degrees):
    return np.degrees(np.unwrap(np.radians(2 * np.asarray(degrees))) / 2)


def save(fig, stem, title):
    fs.save(fig, HERE / f"{stem}.pdf", title)
    fig.savefig(HERE / f"{stem}.png", dpi=200)
    plt.close(fig)



# --------------------------------------------------------------------------- panels
# Axial directions in the (Geminin, Cdt1) plane. Unwrapped clockwise from the Cdt1 axis:
# -90 Cdt1 axis, -135 (= 45) co-rise of both reporters, -180 (= 0) Geminin axis,
# -225 (= -45) switch (Geminin rises while Cdt1 falls), -270 (= 90) Cdt1 axis again.
DIRECTION_TICKS = [-90, -135, -180, -225, -270]
DIRECTION_LABELS = ["Cdt1", "Co-rise", "Geminin", "Switch", "Cdt1"]
MIN_GAP = 0.15        # axis drawn only where eigengap/trace exceeds this value


def direction_axis(ax):
    ax.set_yticks(DIRECTION_TICKS, DIRECTION_LABELS)
    ax.set_ylim(-280, -75)


def branch(values, start=-90.0):
    """Unwrap axial angles and shift by 180-degree multiples so that the first value is near start."""
    values = unwrap_axial(values)
    return values + 180 * np.round((start - values[0]) / 180)


def panel_plane(ax, groups):
    fs.style_grid(ax, axis="both")
    tracks = list(groups["0303"].values())
    z = complex_matrix(tracks, 124)
    mean = z.mean(axis=0)
    plotted = {
        f: dict(age_h=f / 12, mean_geminin=mean[f].real, mean_cdt1=mean[f].imag,
                ellipse_major_sd=None, ellipse_minor_sd=None, major_axis_deg=None,
                arrow_end_geminin=None, arrow_end_cdt1=None)
        for f in range(6, 121)
    }
    ax.plot(mean.real[6:121], mean.imag[6:121], color=fs.INK, lw=1.25, zorder=3)
    for h in range(1, 11):
        f = 12 * h
        ax.plot(mean.real[f], mean.imag[f], "o", ms=2.2, color=fs.INK, zorder=4)
    extent = []
    for h, shade in zip((1.5, 4, 6.5, 9), (fs.SKY, fs.BLUE, fs.PURPLE, fs.VERMILLION)):
        f = int(12 * h)
        c = z[:, f] - mean[f]
        cov = np.cov(np.vstack([c.real, c.imag]))
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse((mean.real[f], mean.imag[f]), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]),
                             angle=angle, facecolor=shade, edgecolor="none", alpha=0.13, zorder=1))
        ax.add_patch(Ellipse((mean.real[f], mean.imag[f]), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]),
                             angle=angle, facecolor="none", edgecolor=shade, lw=1.05, zorder=2))
        hx, hy = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        extent.append((mean.real[f] - hx, mean.real[f] + hx, mean.imag[f] - hy, mean.imag[f] + hy))
        v = mean[f + 3] - mean[f - 3]
        v = v / abs(v) * 0.115
        plotted[f].update(ellipse_major_sd=np.sqrt(vals[1]), ellipse_minor_sd=np.sqrt(vals[0]),
                          major_axis_deg=angle, arrow_end_geminin=mean[f].real + v.real,
                          arrow_end_cdt1=mean[f].imag + v.imag)
        ax.annotate("", xy=(mean.real[f] + v.real, mean.imag[f] + v.imag), xytext=(mean.real[f], mean.imag[f]),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color=shade, mutation_scale=6.5), zorder=5)
        x0, x1, y0, y1 = extent[-1]
        cx, cy = mean.real[f], mean.imag[f]
        where = {1.5: (x1 + .02, cy - .07, "left", "center"), 4: (cx + .05, y0 - .03, "center", "top"),
                 6.5: (cx - .06, y1 + .02, "center", "bottom"), 9: (cx + .05, y0 - .025, "center", "top")}[h]
        ax.text(where[0], where[1], f"{h:g} h", ha=where[2], va=where[3], color=shade,
                fontsize=6.4, fontweight="bold")
    write_csv(RESULTS / "fig2a-progression-path.csv", list(plotted.values()))
    extent = np.array(extent)
    ax.set_xlim(min(-0.08, extent[:, 0].min() - .03), max(0.85, extent[:, 1].max() + .03))
    ax.set_ylim(min(0.2, extent[:, 2].min() - .03), max(1.12, extent[:, 3].max() + .07))
    ax.set_xlabel("Geminin (normalized log)")
    ax.set_ylabel("Cdt1 (normalized log)")


def panel_alignment(ax):
    fs.style_grid(ax, axis="y")
    data = rows("axis-tangent-curves.csv")
    for g in UNTREATED:
        sel = [r for r in data if r["group"] == g]
        age = num(r["age_h"] for r in sel)
        axis = branch(num(r["axis_deg"] for r in sel))
        if g == "0303":
            tangent = axis - num(r["axis_minus_tangent_deg"] for r in sel)
            reference = (age, axis, tangent)
        else:
            ax.plot(age, axis, color=fs.FAINT, lw=0.75, alpha=0.85, zorder=2)
    age, axis, tangent = reference
    ax.plot(age, axis, color=CONTROL, lw=1.5, zorder=4)
    ax.plot(age, tangent, color=fs.INK, lw=1.15, ls=(0, (3, 1.6)), zorder=5)
    ax.set_xlim(1, 10)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("Hours after division")
    ax.set_ylabel("Axis direction")
    direction_axis(ax)
    handles = [Line2D([], [], color=CONTROL, lw=1.5, label="Covariance axis (0303)"),
               Line2D([], [], color=fs.INK, lw=1.15, ls=(0, (3, 1.6)), label="Mean progression"),
               Line2D([], [], color=fs.FAINT, lw=0.9, label="Other 8 acquisitions")]
    ax.legend(handles=handles, loc="lower left", fontsize=6.3, handlelength=1.6)


def panel_g1(ax):
    fs.style_grid(ax, axis="y")
    strata = rows("within-acquisition-strata.csv")
    acq = rows("acquisition-summary.csv")
    calib = [r for r in rows("time-rescaling-calibration.csv") if r["reference"] == "pooled untreated"]
    for g in UNTREATED:
        sel = sorted([r for r in strata if r["group"] == g], key=lambda r: int(r["g1_tertile"]))
        x = num(r["mean_g1"] for r in sel); y = num(r["slope_deg_h"] for r in sel)
        ax.plot(x, y, color=fs.FAINT, lw=0.75, marker="o", ms=2.0, mfc=fs.FAINT, mec="none", zorder=2)
    pooled_g1 = float(np.median([float(r["geminin_onset_0.3_median"]) for r in acq if r["group"] in UNTREATED]))
    s = num(r["pace_scale"] for r in calib); pred = num(r["predicted_slope_deg_h"] for r in calib)
    order = np.argsort(s)
    keep = (pooled_g1 * s[order] >= 2.9) & (pooled_g1 * s[order] <= 10.1)
    ax.plot((pooled_g1 * s[order])[keep], pred[order][keep], color=fs.INK, lw=1.05, ls=(0, (1.5, 1.3)), zorder=3)
    for r in acq:
        if r["group"] not in UNTREATED:
            continue
        early = SERIES[r["group"]] == "early"
        colour = fs.ORANGE if early else fs.GREEN
        x = float(r["geminin_onset_0.3_median"]); y = float(r["slope_from_frame6"])
        ax.errorbar(x, y, yerr=[[y - float(r["slope_ci_low"])], [float(r["slope_ci_high"]) - y]], color=colour,
                    lw=0.85, capsize=1.5, zorder=4)
        ax.plot(x, y, "o", ms=3.8, color=colour, mfc=colour if early else "white", mew=0.95, zorder=5)
    ax.set_xlabel("G1 duration (h; Geminin onset)")
    ax.set_ylabel("Axis rotation, 0.5–6.5 h (°/h)")
    ax.set_xlim(2.8, 10.2)
    ax.set_ylim(-28, 10)
    ax.set_yticks([-25, -20, -15, -10, -5, 0, 5])
    handles = [Line2D([], [], color=fs.FAINT, lw=0.8, marker="o", ms=2.2, mfc=fs.FAINT, mec="none", label="G1 tertiles"),
               Line2D([], [], color=fs.ORANGE, marker="o", ms=3.6, lw=0, label="Series 1"),
               Line2D([], [], color=fs.GREEN, marker="o", ms=3.6, lw=0, mfc="white", mew=.95, label="Series 2"),
               Line2D([], [], color=fs.INK, lw=1.0, ls=(0, (1.5, 1.3)), label="Uniform slowing")]
    ax.legend(handles=handles, loc="upper left", ncols=2, handlelength=1.3, columnspacing=.7,
              borderaxespad=.15, handletextpad=.35, fontsize=6.2)


def panel_drug(ax_axis, ax_gap):
    fs.style_grid(ax_axis, axis="y")
    fs.style_grid(ax_gap, axis="y")
    data = rows("drug-dense-curves.csv")
    ax_axis.axvspan(4.0, 10.0, color=fs.WASH, alpha=0.65, lw=0, zorder=0)
    ax_gap.axhspan(0, MIN_GAP, color=fs.WARM_WASH, alpha=0.75, lw=0, zorder=0)
    for label, colour in (("0303 control", CONTROL), ("drug", DRUG)):
        sel = [r for r in data if r["group"] == label]
        age = num(r["age_h"] for r in sel)
        gap = num(r["gap"] for r in sel)
        axis = num(r["axis_deg"] for r in sel)
        lo = num(r["axis_ci_low"] for r in sel); hi = num(r["axis_ci_high"] for r in sel)
        shift = 180 * np.round((-90 - axis[12]) / 180)
        window = (age >= 0.5) & (age <= 10)
        glo = num(r["gap_ci_low"] for r in sel)
        defined = window & (glo >= MIN_GAP)
        masked = np.where(defined, axis + shift, np.nan)
        ax_axis.fill_between(age, np.where(defined, lo + shift, np.nan), np.where(defined, hi + shift, np.nan),
                             color=colour, alpha=.20, lw=0, zorder=2)
        ax_axis.plot(age, masked, color=colour, lw=1.35, zorder=3)
        ghi = num(r["gap_ci_high"] for r in sel)
        ax_gap.fill_between(age[window], glo[window], ghi[window], color=colour, alpha=.20, lw=0, zorder=2)
        ax_gap.plot(age[window], gap[window], color=colour, lw=1.35, zorder=3)
    ax_gap.axhline(MIN_GAP, color=fs.VERMILLION, lw=.6, ls=(0, (2, 1.5)), alpha=0.65, zorder=2)
    ax_axis.text(7.0, -90, "Palbociclib axis unresolved\n(lower 95% confidence limit\nfor anisotropy < 0.15)", ha="center", va="top",
                 color=fs.MUTED, fontsize=5.9, linespacing=1.1,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=fs.FAINT, lw=0.45, alpha=0.9))
    for a in (ax_axis, ax_gap):
        a.set_xlim(0.5, 10)
        a.set_xticks([2, 4, 6, 8, 10])
    direction_axis(ax_axis)
    ax_axis.set_xticklabels([])
    ax_axis.set_ylabel("Axis direction")
    ax_gap.set_ylim(0, 1)
    ax_gap.set_yticks([0, .5, 1])
    ax_gap.set_ylabel("Anisotropy")
    ax_gap.set_xlabel("Hours after division")
    ax_axis.legend(handles=[Line2D([], [], color=CONTROL, lw=1.35, label="Untreated (0303)"),
                            Line2D([], [], color=DRUG, lw=1.35, label="Palbociclib (73 tracks)")],
                   loc="lower left", fontsize=6.3, handlelength=1.4)


def panel_designs(ax_info, ax_time, ax_out, ax_key):
    info = rows("information-profiles.csv")
    designs = {r["design"]: r for r in rows("drug-designs.csv")}
    replay = rows("drug-destructive-replay.csv")
    for label, colour, name in (("0303 control", CONTROL, "untreated"), ("drug", DRUG, "treated")):
        sel = [r for r in info if r["group"] == label]
        t = num(r["window_time_h"] for r in sel)
        q = num(r["per_cell_information"] for r in sel)
        ax_info.plot(t, q, color=colour, lw=1.0, label=name)
    ax_info.set_yscale("log")
    ax_info.set_ylim(5e-3, 100)
    ax_info.set_yticks([1e-2, 1, 100])
    ax_info.set_xlim(-0.15, 6.15)
    ax_info.set_xticks([0, 2, 4, 6], [])
    ax_info.set_ylabel("Information\nper cell")
    ax_info.legend(loc="lower left", fontsize=fs.SMALL_SIZE, handlelength=1.2, ncols=2, columnspacing=.8)
    for i, name in enumerate(DESIGN_ORDER):
        colour, marker = DESIGN_STYLE[name]
        times = [float(designs[name][k]) for k in ("visit_1_h", "visit_2_h", "visit_3_h")]
        ax_time.plot([0, 6], [i, i], color=fs.WASH, lw=4.0, solid_capstyle="butt", zorder=1)
        ax_time.plot(times, [i] * 3, ls="none", marker=marker, ms=3.4, color=colour, mec="white", mew=.3, zorder=3)
        for method, filled in (("angle delta method", True), ("moment ellipse (Wald)", False)):
            sel = [r for r in replay if r["design"] == name and r["arc_method"] == method]
            both = float(sel[0]["retain_and_exclude_both"]) * 100
            ax_out.plot(both, i, marker=marker, ls="none", ms=3.4, color=colour,
                        mfc=colour if filled else "white", mec=colour, mew=.8, zorder=4)
            if filled:
                sign = float(sel[0]["retain_and_all_rates_above_control"]) * 100
                ax_out.plot(sign, i + 0.33, marker="|", ls="none", ms=4.5, color=colour, mew=1.2, zorder=4)
    for a in (ax_time, ax_out):
        a.set_ylim(len(DESIGN_ORDER) - 0.4, -0.6)
    ax_time.set_xlim(-0.15, 6.15)
    ax_time.set_xticks([0, 2, 4, 6])
    ax_time.set_xlabel("Visit time after window start (h)")
    ax_time.set_yticks(range(len(DESIGN_ORDER)), [DESIGN_LABEL[n] for n in DESIGN_ORDER])
    ax_time.tick_params(axis="y", length=0, labelsize=fs.SMALL_SIZE)
    ax_time.spines["left"].set_visible(False)
    ax_out.set_yticks([])
    ax_out.spines["left"].set_visible(False)
    ax_out.set_xlim(-4, 104)
    ax_out.set_xticks([0, 50, 100])
    ax_out.set_xlabel("Destructive replays (%)")
    ax_key.axis("off")
    ax_key.legend(handles=[Line2D([], [], color=fs.INK, marker="o", ls="none", ms=3.2, label="both 60°/h aliases excluded"),
                           Line2D([], [], color=fs.INK, marker="o", ls="none", ms=3.2, mfc="white", label="same, moment-ellipse arcs"),
                           Line2D([], [], color=fs.INK, marker="|", ls="none", ms=4.5, mew=1.2, label="slower than untreated shown")],
                  loc="center left", fontsize=fs.SMALL_SIZE, handlelength=1.0, borderaxespad=0)


def main_figure(groups):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 132 * fs.MM))
    a = fs.place(fig, 13, 8, 42, 42)
    b = fs.place(fig, 77, 8, 40, 42)
    c = fs.place(fig, 136, 8, 41, 42)
    d1 = fs.place(fig, 22, 70, 36, 26)
    d2 = fs.place(fig, 22, 99, 36, 16)
    e1 = fs.place(fig, 100, 64, 41, 14)
    e2 = fs.place(fig, 100, 80, 41, 35)
    e3 = fs.place(fig, 146, 80, 31, 35)
    key = fs.place(fig, 146, 63, 31, 14)
    panel_plane(a, groups)
    panel_alignment(b)
    panel_g1(c)
    panel_drug(d1, d2)
    panel_designs(e1, e2, e3, key)
    fs.panel(a, "a", "Untreated progression path", dx=-25)
    fs.panel(b, "b", "Axis follows progression", dx=-33)
    fs.panel(c, "c", "Longer G1, slower turn", dx=-26)
    fs.panel(d1, "d", "Treated cells: the turn stalls", dx=-50)
    fs.panel(e1, "e", "Three snapshots of treated cells", dx=-82)
    save(fig, "fig-rpe1-biology", "RPE1 covariance axis, cell-cycle progression and drug treatment")


# --------------------------------------------------------------------------- supplementary
def supp_identity():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 52 * fs.MM))
    a = fs.place(fig, 12, 8, 48, 34)
    b = fs.place(fig, 74, 8, 48, 34)
    c = fs.place(fig, 136, 8, 41, 34)
    ident = rows("channel-identity.csv")
    x = (num(r["cycle_fraction_low"] for r in ident) + num(r["cycle_fraction_high"] for r in ident)) / 2
    a.plot(x, num(r["component1_mean"] for r in ident), color=fs.VERMILLION, lw=1.1, label="Component 1 (Cdt1)")
    a.plot(x, num(r["component0_mean"] for r in ident), color=fs.GREEN, lw=1.1, ls=(0, (3, 1.5)), label="Component 0 (Geminin)")
    a.set_xlabel("Fraction of the cycle"); a.set_ylabel("Mean normalized level")
    a.text(0.66, 0.42, "Cdt1\n(component 1)", color=fs.VERMILLION, fontsize=fs.SMALL_SIZE, ha="left")
    a.text(0.62, 0.98, "Geminin (component 0)", color=fs.GREEN, fontsize=fs.SMALL_SIZE, ha="left", va="bottom")
    markers = rows("track-markers.csv")
    groups = list(UNTREATED) + ["drug"]
    for i, g in enumerate(groups):
        v = num(r["geminin_onset_0.3"] for r in markers if r["group"] == g and r["geminin_onset_0.3"] not in ("nan", ""))
        v = v[np.isfinite(v)]
        q1, q2, q3 = np.quantile(v, [.25, .5, .75])
        colour = DRUG if g == "drug" else (fs.ORANGE if SERIES[g] == "early" else fs.GREEN)
        b.plot([i, i], [np.quantile(v, .1), np.quantile(v, .9)], color=colour, lw=.6)
        b.add_patch(plt.Rectangle((i - .3, q1), .6, q3 - q1, facecolor="white", edgecolor=colour, lw=.8))
        b.plot([i - .3, i + .3], [q2, q2], color=colour, lw=1.1)
    b.set_xticks(range(len(groups)), groups, rotation=60, fontsize=fs.SMALL_SIZE)
    b.set_ylabel("G1 duration (h)")
    corr = [r for r in rows("acquisition-correlations.csv") if r["start_frame"] == "6" and r["statistic"] == "median"
            and "within" not in r["marker"]]
    names = [r["marker"].replace("geminin_onset_", "Gem. >").replace("cdt1_", "Cdt1 ").replace("cycle", "Cycle") for r in corr]
    vals = num(r["pearson"] for r in corr)
    c.barh(range(len(vals)), vals, color=fs.SLATE, height=.6)
    for i, r in enumerate(corr):
        c.text(min(vals[i], 0) - 0.05, i, f"p={float(r['pearson_p']):.2f}", ha="right", va="center", fontsize=fs.SMALL_SIZE)
    c.set_yticks(range(len(vals)), names, fontsize=fs.SMALL_SIZE)
    c.invert_yaxis(); c.set_xlim(-1.45, 0.1); c.axvline(0, color=fs.INK, lw=.5)
    c.set_xlabel("Pearson r across 9 acquisitions")
    fs.panel(a, "a", "Reporter identity"); fs.panel(b, "b", "G1 duration by acquisition"); fs.panel(c, "c", "Rate vs marker medians", dx=-46)
    save(fig, "supp-biology-1", "Reporter identity and G1 markers")


def supp_alignment():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 52 * fs.MM))
    a = fs.place(fig, 12, 8, 76, 34)
    b = fs.place(fig, 101, 8, 76, 34)
    data = rows("axis-tangent-curves.csv")
    for g in (*UNTREATED, "drug"):
        sel = [r for r in data if r["group"] == g]
        age = num(r["age_h"] for r in sel)
        colour = DRUG if g == "drug" else (fs.ORANGE if SERIES[g] == "early" else fs.GREEN)
        lw = 1.0 if g in ("drug", "0303") else 0.6
        gap = num(r["gap"] for r in sel)
        a.plot(age, np.where(gap >= MIN_GAP, num(r["axis_minus_tangent_deg"] for r in sel), np.nan), color=colour, lw=lw)
        b.plot(age, num(r["tangent_variance_share"] for r in sel), color=colour, lw=lw)
    a.axhline(0, color=fs.INK, lw=.5)
    a.set_ylim(-90, 90); a.set_yticks([-90, -45, 0, 45, 90])
    a.set_xlabel("Hours after division"); a.set_ylabel("Axis − progression direction (°)")
    b.axhline(.5, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    b.set_ylim(.3, 1); b.set_xlabel("Hours after division"); b.set_ylabel("Variance share along progression")
    b.legend(handles=[Line2D([], [], color=fs.ORANGE, lw=.8, label="Series 1 acquisitions"),
                      Line2D([], [], color=fs.GREEN, lw=.8, label="Series 2 acquisitions"),
                      Line2D([], [], color=DRUG, lw=1.0, label="Drug-treated")], loc="lower left", fontsize=fs.SMALL_SIZE)
    a.text(9.9, 80, "treated axis shown only where anisotropy ≥ 0.15", ha="right", va="top", fontsize=fs.SMALL_SIZE, color=DRUG)
    fs.panel(a, "a", "Axis versus direction of mean progression"); fs.panel(b, "b", "Share of variance along that direction")
    save(fig, "supp-biology-2", "Axis and progression direction in every acquisition")


def supp_model():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    a = fs.place(fig, 22, 8, 52, 44)
    b = fs.place(fig, 104, 8, 40, 44)
    cf = rows("path-pace-counterfactuals.csv")
    m = np.array([[float(next(r["warp_only_slope"] for r in cf if r["path_from"] == p and r["pace_from"] == q))
                   for q in UNTREATED] for p in UNTREATED])
    im = a.imshow(m, cmap="viridis", aspect="auto")
    a.set_xticks(range(9), UNTREATED, rotation=60, fontsize=fs.SMALL_SIZE)
    a.set_yticks(range(9), UNTREATED, fontsize=fs.SMALL_SIZE)
    a.set_xlabel("Pace distribution from"); a.set_ylabel("Common path from")
    cb = fig.colorbar(im, ax=a, fraction=.05, pad=.03); cb.set_label("Model rate (°/h)", fontsize=fs.SMALL_SIZE)
    cb.ax.tick_params(labelsize=fs.SMALL_SIZE)
    model = rows("common-path-model.csv")
    for r in model:
        if r["group"] == "drug":
            continue
        colour = fs.ORANGE if SERIES[r["group"]] == "early" else fs.GREEN
        b.plot(float(r["observed_slope"]), float(r["warp_only_slope"]), "o", ms=3.2, color=colour)
    b.plot([-21, -8], [-21, -8], color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
    b.set_xlim(-21, -8); b.set_ylim(-21, -8)
    b.set_xlabel("Observed rate (°/h)"); b.set_ylabel("Pace-only model rate (°/h)")
    fs.panel(a, "a", "Path and pace counterfactuals", dx=-34); fs.panel(b, "b", "Observed and model rates", dx=-30)
    save(fig, "supp-biology-3", "Common-path model of the axis rotation")


def supp_drug():
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 68 * fs.MM))
    a = fs.place(fig, 12, 8, 50, 38)
    b = fs.place(fig, 76, 8, 50, 38)
    c = fs.place(fig, 140, 8, 37, 38)
    markers = rows("track-markers.csv")
    for g, colour in (("0303", CONTROL), ("drug", DRUG)):
        v = num(r["cycle"] for r in markers if r["group"] == g)
        a.hist(v, bins=np.arange(5, 60, 2), density=True, histtype="step", color=colour, lw=1.0,
               label="Untreated (0303)" if g == "0303" else "Drug-treated")
    a.set_xlabel("Cycle duration (h)"); a.set_ylabel("Density"); a.legend(fontsize=fs.SMALL_SIZE)
    ach = rows("drug-design-achievable.csv")
    for name in DESIGN_ORDER:
        colour, marker = DESIGN_STYLE[name]
        for method, ax in (("angle delta method", b), ("moment ellipse (Wald)", c)):
            sel = [r for r in ach if r["design"] == name and r["arc_method"] == method]
            if not sel:
                continue
            n = num(r["cells_per_visit"] for r in sel); y = num(r["retain_and_exclude_minus60"] for r in sel) * 100
            ax.plot(n, y, color=colour, marker=marker, ms=2.6, lw=.9)
    for ax, title in ((b, "angle arcs"), (c, "moment-ellipse arcs")):
        ax.set_xscale("log"); ax.set_ylim(-3, 103); ax.axhline(80, color=fs.MUTED, lw=.5, ls=(0, (2, 2)))
        ax.set_xlabel("Treated cells per visit"); ax.text(0.03, 0.95, title, transform=ax.transAxes, fontsize=fs.SMALL_SIZE, va="top")
    b.set_ylabel("Retain rate, exclude 60°/h alias (%)")
    fig.legend(handles=[Line2D([], [], color=DESIGN_STYLE[n][0], marker=DESIGN_STYLE[n][1], ms=2.6, lw=.9,
                               label=DESIGN_LABEL[n].replace("\n", " ")) for n in DESIGN_ORDER],
               loc="lower left", bbox_to_anchor=(72 / 180, 0.0), ncols=3, fontsize=fs.SMALL_SIZE,
               handlelength=1.4, columnspacing=1.0)
    fs.panel(a, "a", "Cycle duration"); fs.panel(b, "b", "Simulated achievable exclusion"); fs.panel(c, "c", "")
    save(fig, "supp-biology-4", "Drug-treated cohort: cycle durations and design power")


def main():
    groups = load_groups()
    main_figure(groups)
    supp_identity()
    supp_alignment()
    supp_model()
    supp_drug()


if __name__ == "__main__":
    main()
