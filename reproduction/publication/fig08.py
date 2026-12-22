"""Fig. 8. Transcriptional readouts of the SCN clock and the RPE1 cell cycle.

All inputs are archived counts or precomputed summaries. The expression strip
reapplies the pilot-only depth regression in seq-circadian/plane.py and shows
the six orientation markers defined before fitting that plane.
"""
from style import *
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

SCN = ROOT / "seq-circadian"
RPE = ROOT / "seq-rpe1"
HEIGHT = 167
TIMES = np.arange(14, 59, 4)
NS = [25, 50, 100, 200, 400]
CANONICAL = ["Nr1d1", "Dbp", "Per1", "Per2", "Cry1", "Arntl"]
WINDOWS = [("W1", 0.5), ("W2", 6.5)]
ACCENT = "#A23C5C"
LIGHT = "#F1F5F6"


def read(parent, name):
    return pd.read_csv(parent / "results" / name)


def txt(fig, x, y, text, size=7.5, color=INK, ha="left", **kw):
    return fig.text(x / 180, 1 - y / HEIGHT, text, fontsize=size, ha=ha, va="center", color=color, **kw)


def tidy(ax, grid="y"):
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=.5, pad=1.6)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=.45, ls="-")
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2


def values_scn():
    """Reuse original pilot split and standardizer. Scale rows only for display."""
    counts = pd.read_csv(SCN / "derived/scn-cells.csv.gz").query("cls == 'neuron'")
    plane = pd.read_csv(SCN / "derived/scn-plane-neuron.csv.gz")
    q = plane.merge(counts, on=["sample", "barcode"], how="left", validate="1:1")
    assert len(q) == len(counts) == 14640 and (q.time == q.ct).all()
    pilot = q.part.eq("pilot").to_numpy()
    assert pilot.sum() == 3038
    total = q.total.to_numpy()
    x = np.log1p(q[CANONICAL].to_numpy() / total[:, None] * 1e4)
    d = np.column_stack([np.ones(len(x)), np.log10(total)])
    res = x - d @ np.linalg.lstsq(d[pilot], x[pilot], rcond=None)[0]
    s = (res - res[pilot].mean(axis=0)) / res[pilot].std(axis=0)
    means = pd.DataFrame(s, columns=CANONICAL).loc[~pilot].groupby(q.time).mean()
    z = (means - means.mean()) / means.std(ddof=0)
    assert np.array_equal(z.index, TIMES) and np.abs(z.values).max() < 3
    return z


def scn_clock(fig):
    panel(fig, 1.4, 3.8, "a", "Clock transcripts in mouse SCN")
    z = values_scn()
    ref = pd.read_csv(Path(__file__).with_name("data") / "Figure-08a-expression.csv", index_col="time")
    pd.testing.assert_frame_equal(z, ref, atol=1e-8, rtol=1e-8)
    heat = axes(fig, 13.5, 11, 48, 18)
    ramp = LinearSegmentedColormap.from_list("RNA", [BLUE, "#FFFFFF", ORANGE])
    mesh = heat.pcolormesh(np.arange(12, 61, 4), np.arange(7), z.values.T, vmin=-3, vmax=3,
                           cmap=ramp, edgecolors="white", lw=.35, antialiased=False)
    heat.set(xlim=(12, 60), ylim=(6, 0), xticks=[])
    heat.set_yticks(np.arange(6) + .5, CANONICAL, fontstyle="italic", fontsize=7.25)
    heat.tick_params(length=0, pad=1.7)
    heat.spines[:].set_visible(False)
    heat.grid(False)
    txt(fig, 13.5, 8, "Mean RNA (z)", color=SLATE)
    cb = fig.colorbar(mesh, cax=axes(fig, 37, 7.1, 19, 1.8), orientation="horizontal", ticks=[])
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.4)
    txt(fig, 36, 8, "−3", 7, SLATE, "right")
    txt(fig, 57, 8, "+3", 7, SLATE)
    ax = axes(fig, 13.5, 31, 48, 21.5)
    tidy(ax)
    val = read(SCN, "collections.csv").query("dataset == 'SCN neuron' and plane == 'dynamic'").sort_values("time")
    t = val.time.to_numpy()
    assert np.array_equal(t, TIMES)
    selected = np.array([14, 18, 54])
    ax.plot(selected, [887] * 3, "v", color=TEAL, markersize=3.9, clip_on=False, zorder=3)
    for feature, step, period, color, symbol in [
            ("mean_angle", 15, 360, BLUE, "o"), ("axis_angle", 7.5, 180, ORANGE, "s")]:
        angle = val[feature].to_numpy()
        offset = np.angle(np.mean(np.exp(2j * np.pi * (angle - step * t) / period))) * period / (2 * np.pi)
        y = angle + period * np.round((step * t + offset - angle) / period)
        low = (val.p_cell * val.n).to_numpy() < 40 if period == 360 else np.zeros(len(t), bool)
        ax.plot(t, offset + step * t, lw=1.1, color=color, alpha=.82)
        ax.plot(t[~low], y[~low], symbol, ms=3.6, color=color, mec="white", mew=.4)
        ax.plot(t[low], y[low], symbol, ms=3.3, color=color, mew=.9, mfc="white")
    ax.set(xlim=(12, 60), ylim=(0, 900), yticks=[0, 360, 720], xlabel="Circadian time (h)", ylabel="Angle (°)")
    ax.set_xticks(t, [str(v) for v in t], fontsize=7)
    for label, ct in zip(ax.get_xticklabels(), t):
        if ct in selected:
            label.set_color(TEAL)
            label.set_weight("bold")
    ax.text(13.4, 593, "Mean  15°/h", fontsize=7.3, color=BLUE, weight="bold")
    ax.text(38, 69, "Axis  7.5°/h", fontsize=7.3, color=ORANGE, weight="bold")


def budget_axis(ax):
    tidy(ax)
    ax.set_xscale("log", base=2)
    ax.set(xticks=NS, xlim=(22, 455), ylim=(-4, 105), yticks=[0, 20, 40, 60, 80, 100])
    ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off()
    ax.axhline(80, color=SLATE, lw=.6, ls=(0, (3, 2)), zorder=1)


def scn_success(fig):
    panel(fig, 65, 3.8, "b", "SCN period discrimination")
    txt(fig, 71, 8.7, "At 200 neurons per visit", 7.5, SLATE)
    txt(fig, 71, 12.3, "PPS", 7.5, TEAL, weight="bold")
    txt(fig, 95, 12.3, "20-h grid", 7.5, INK, weight="bold")
    ax = axes(fig, 78, 16.5, 43, 36)
    budget_axis(ax)
    data = read(SCN, "design-named.csv").query("signal=='mean' and tolerance=='declared' and event=='excl all'")
    for label, design, k, color, mark in [
            ("PPS, 3 visits", "max-min separation", 3, TEAL, "o"),
            ("20 h, 3 visits", "equal 20 h", 3, INK, "s"),
            ("12 h, 4 visits", "equal 12 h", 4, PURPLE, "D"),
            ("24 h, 2 visits", "equal 24 h", 2, ORANGE, "^")]:
        d = data[(data.design == design) & (data.K == k)].sort_values("n")
        assert list(d.n) == NS
        ax.plot(d.n, d.observed * 100, color=color, lw=1.3 if color == TEAL else 1, marker=mark,
                ms=3.8, mec="white", mew=.45, zorder=3, label=label)
        if color == TEAL:
            assert d.schedule.eq("14-18-54").all()
            ax.plot(d.n, d.predicted * 100, color=color, lw=.9, ls=(0, (3, 2)), label="PPS forecast")
        if k == 3:
            p = d.loc[d.n == 200, "observed"].iloc[0] * 100
            txt(fig, 77 if color == TEAL else 107, 12.3, f"{p:.1f}%" if color == TEAL else f"{p:.2f}%",
                7.5, color, weight="bold")
    ax.set(xlabel="Neurons per visit", ylabel="Four-rival success (%)")
    ax.legend(loc="upper left", fontsize=7.1, handlelength=1.35, handletextpad=.45, labelspacing=.24,
              borderaxespad=.1, frameon=True, fancybox=False, framealpha=.98, edgecolor="none", facecolor="white")


def calibration(fig):
    panel(fig, 125.5, 3.8, "c", "SCN pilot calibration")
    d = read(SCN, "design-replays.csv.gz").query("signal=='mean' and tolerance=='declared' and K>=3")
    x = d["predicted excl far"].to_numpy() * 100
    y = d["observed excl far"].to_numpy() * 100
    assert len(d) == 3575
    txt(fig, 131.5, 8.7, "Constant and 12-h alternatives", 7.5, SLATE)
    txt(fig, 131.5, 12.3, f"Mean absolute error {np.mean(abs(x-y)):.1f} points", 7.5, BLUE, weight="bold")
    ax = axes(fig, 139.5, 16.5, 36, 36)
    tidy(ax, grid="both")
    ax.scatter(x, y, s=3, c=BLUE, alpha=.28, edgecolors="none")
    ax.plot([0, 100], [0, 100], lw=.75, color=INK, ls=(0, (3, 2)))
    ax.set(xlim=(-3, 103), ylim=(-3, 103), xticks=[0, 50, 100], yticks=[0, 50, 100],
           xlabel="Pilot forecast (%)", ylabel="Observed success (%)")


def fly(fig):
    panel(fig, 1.4, 67, "d", "Fly clock neurons")
    data = read(SCN, "fly-plate-dispersion.csv").query("plane=='dynamic'")
    times = ["2", "6", "10", "14", "18", "22", "all"]
    y = np.arange(7, dtype=float)
    y[-1] += .35
    for i, state in enumerate(("LD", "DD")):
        x0 = 11.8 + i * 25.5
        ax = axes(fig, x0, 78, 22.5, 29.3)
        tidy(ax, "x")
        m = data.query("condition==@state").pivot(index="time", columns="signal", values="dispersion").loc[times]
        ax.set_xscale("log")
        ax.set(xlim=(.64, 210), ylim=(6.9, -.45), yticks=y, xticks=[1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.minorticks_off()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.set_yticklabels(times[:-1] + ["All"] if i == 0 else [""] * 7)
        ax.axvline(1, color=SLATE, ls=(0, (2, 2)), lw=.65)
        ax.axhspan(5.76, 6.9, color=LIGHT, lw=0, zorder=-1)
        for y0, a, b in zip(y, m["axis"], m["mean"]):
            ax.plot([a, b], [y0+.09, y0-.09], color="#9AABB5", lw=1, zorder=2)
        ax.scatter(m["mean"], y-.09, marker="o", s=18, color=BLUE, edgecolors="white", lw=.45, zorder=3)
        ax.scatter(m["axis"], y+.09, marker="s", s=13, color=ORANGE, edgecolors="white", lw=.45, zorder=4)
        ax.set_title("Light–dark" if state == "LD" else "Darkness", fontsize=7.4, pad=2, weight="bold")
        if not i:
            ax.set_ylabel("Time (h)")
    txt(fig, 34.5, 114.3, "Between-plate dispersion", 8, INK, "center")
    for x, mark, col, label in [(10, "o", BLUE, "Mean"), (29.5, "s", ORANGE, "Second moment")]:
        fig.add_artist(mpl.lines.Line2D([x/180], [1-71.6/HEIGHT], marker=mark, color=col, ms=4, transform=fig.transFigure))
        txt(fig, x+2.5, 71.6, label, 7.3)


def rpe_plane(fig):
    panel(fig, 62.5, 67, "e", "RPE1 cell-cycle transcripts")
    cells = pd.read_csv(RPE / "derived/cells.csv.gz")
    pos = pd.read_csv(RPE / "derived/plane-coordinates.csv.gz").merge(cells[["cell","position"]], on="cell", validate="1:1")
    load = read(RPE, "plane-loadings.csv")
    assert len(pos)==5422 and len(load)==94
    ax = axes(fig, 73.2, 72, 35.3, 35.3)
    tidy(ax, None)
    ax.set(xlim=(-7.4, 14.6), ylim=(-7.4, 14.6), xlabel="RNA PC 1", ylabel="RNA PC 2",
           xticks=[-5, 0, 5, 10], yticks=[-5, 0, 5, 10])
    ramp = LinearSegmentedColormap.from_list("FUCCI", ["#423076", "#337BB5", "#18A69F", "#F1C558", "#D85733", "#872851"])
    order = np.random.default_rng(872).permutation(len(pos))
    a = ax.scatter(pos.x.iloc[order], pos.y.iloc[order], c=pos.position.iloc[order], s=1.35,
                   vmin=1, vmax=300, cmap=ramp, alpha=.75, lw=0)
    mappable = mpl.cm.ScalarMappable(norm=a.norm, cmap=ramp)
    cb = fig.colorbar(mappable, cax=axes(fig, 110.5, 75, 2.1, 27.5), ticks=[1,150,300])
    cb.ax.tick_params(length=1.5, labelsize=7.2, pad=1.3)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.4)
    cb.set_label("FUCCI order", fontsize=7.5, labelpad=1)
    for group, color, label, coords in [("S", TEAL, "S", (10.4,-2.3)), ("G2M", ACCENT, "G2/M", (8.9,12.5))]:
        g = load.loc[load["set"] == group, ["gene","loading_x","loading_y"]]
        v = g.iloc[:,1:].mean().to_numpy()
        v = v / np.linalg.norm(v)
        best = g.gene.iloc[(g.iloc[:,1:].to_numpy() @ v).argmax()]
        arrow = ax.annotate("", xy=v * 9.1, xytext=(0, 0), zorder=4,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0))
        arrow.arrow_patch.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        ax.text(*coords, label, color=color, fontsize=7.5, weight="bold", ha="center", zorder=5)
        ax.text(coords[0], coords[1]-2.1, best, color=INK, fontstyle="italic", fontsize=7, ha="center", zorder=5)


def rpe_info(fig):
    panel(fig, 125.5, 67, "f", "Information by cell age")
    d = read(RPE, "avatar-profiles.csv").query("part=='gold'")
    ax = axes(fig, 139, 75, 37, 32.3)
    tidy(ax)
    for plane, style, color, label in [
            ("live FUCCI", "-", SLATE, "Live FUCCI"), ("seq-FUCCI", "--", ORANGE, "Sorted FUCCI"),
            ("expression", "-", TEAL, "RNA")]:
        for window, shift in WINDOWS:
            s = d[(d.plane == plane) & (d.window == window)]
            ax.plot(s.age_h, s["info"], color=color, ls=style, lw=1.3 if plane == "expression" else .95,
                    label=label if window == "W1" else None)
    ax.set_yscale("log")
    ax.set(xlim=(.5, 12.5), ylim=(.019, 35), xticks=[.5, 3.5, 6.5, 9.5, 12.5], yticks=[.1,1,10],
           xlabel="Hours after division", ylabel="Information per cell")
    ax.set_yticklabels(["0.1","1","10"])
    ax.minorticks_off()
    ax.axvline(6.5, color=SLATE, lw=.75, ls=(0, (2,2)))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=1, fancybox=False, edgecolor="none", fontsize=7, handlelength=1.4, borderaxespad=.18, handletextpad=.4, labelspacing=.25)
    for j, s in enumerate(["Window 1","Window 2"]):
        txt(fig, 148.25+18.5*j, 72, s, 7.3, SLATE, "center", weight="bold")


RULES = [
    ("expression", "planned", "PPS", TEAL, "o", "-"),
    ("expression", "window-early", "Early quarter turn", PURPLE, "D", "-."),
    ("expression", "window-late", "Late quarter turn", ORANGE, "^", "--"),
    ("expression", "equal", "Equal", INK, "s", ":"),
    ("expression", "shifted", "Shifted", ACCENT, "v", "--"),
    ("live FUCCI", "planned", "Live FUCCI", SLATE, "p", (0,(1.4,1.2)))
]


def rpe_replay(fig):
    panel(fig, 1.4, 121, "g", "RPE1 cycle-matched replays in window 1")
    ax = axes(fig, 13.5, 127, 45.5, 29.8)
    budget_axis(ax)
    ax.set_xlim(20.8, 490)
    data = [read(RPE, f).query("mapping=='era' and pool=='all' and window=='W1' and tolerance=='declared'")
            for f in ["predictions.csv","replays.csv"]]
    for i,(plane, design, label, col, marker, style) in enumerate(RULES):
        sim, obs = [r[(r.plane == plane) & (r.schedule == design)].sort_values("n") for r in data]
        obs = obs[obs.n <= 400]
        ax.plot(sim.n, sim.pred_kept_excl_both * 100, color=col, lw=1.3 if i==0 else 1, ls=style)
        y = obs.obs_kept_excl_both_rate.to_numpy() * 100
        yerr = np.array([y - obs.obs_kept_excl_both_low.to_numpy() * 100,
                         obs.obs_kept_excl_both_high.to_numpy() * 100 - y]).clip(min=0)
        xshift = [-4.8, -1.6, 1.6, -1.6, 1.6, 4.8][i]
        off = mpl.transforms.ScaledTranslation(xshift / 72, 0, fig.dpi_scale_trans)
        ax.errorbar(obs.n, y, yerr=yerr, color=col, fmt=marker, ms=3.1, mfc="white", mew=.75,
                    capsize=1, elinewidth=.65, zorder=4, transform=ax.transData+off)
    handles = [mpl.lines.Line2D([], [], color=c, marker=m, ms=3.4, mfc="white", mew=.8,
                                lw=1.3 if j==0 else 1, ls=s, label=label)
               for j,(_,_,label,c,m,s) in enumerate(RULES)]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01,.5), fontsize=7.2,
              handlelength=1.65, handletextpad=.5, frameon=False, labelspacing=.5, borderaxespad=.15)
    ax.set(xlabel="Cells per visit", ylabel="Dual-rival success (%)")


def rpe_table():
    """Report three visits chosen at 50 cells and budget-adaptive n80 estimates."""
    d = read(RPE, "predictions.csv").query(
        "mapping=='era' and pool=='all' and plane=='expression' and tolerance=='declared' and n==50")
    counts = read(RPE, "cells-needed.csv").query("mapping=='era' and pool=='all' and plane=='expression'")
    rows = []
    for window, start in WINDOWS:
        for _, design, *_ in RULES[:3]:
            m = d[(d.window == window) & (d.schedule == design)].middle_frame.item()
            value = counts[(counts.window == window) & (counts.schedule == design)].n80_wald_declared_tolerance.item()
            rows.append(dict(window=window, rule=design, cells_per_visit_for_timing=50,
                             first_min_after_division=int(start*60), middle_min_after_division=int(start*60+m*5),
                             last_min_after_division=int((start+6)*60), modeled_n80=value, lower_grid_limit=25))
    return pd.DataFrame(rows)


def rpe_budgets(fig):
    panel(fig, 94, 121, "h", "RPE1 timing and projected cell requirements")
    table = rpe_table()
    ref = pd.read_csv(Path(__file__).with_name("data") / "Figure-08h-timing.csv")
    pd.testing.assert_frame_equal(table, ref, atol=1e-8, rtol=1e-8)
    for i, (window, start) in enumerate(WINDOWS):
        x = 114.5 + 34 * i
        txt(fig, x+11, 126.5, f"Window {i+1}", 7.5, SLATE, "center", weight="bold")
        ax = axes(fig, x, 130.6, 21.5, 24.2)
        ax.set(xlim=(0,72), ylim=(-.55,2.6), yticks=[], xticks=[0,36,72])
        ax.set_xticklabels([f"{start+t:g}" for t in [0,3,6]], fontsize=7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=1)
        ax.grid(False)
        ax.axvline(36, lw=.6, color=GRID, ls=(0,(2,2)))
        for j,(_,design,label,col,marker,_) in enumerate(RULES[:3]):
            y = 2-j
            row = table[(table.window == window) & (table.rule == design)].iloc[0]
            value = row.modeled_n80
            m = (row.middle_min_after_division - row.first_min_after_division) / 5
            if j == 0:
                hours, mins = divmod(row.middle_min_after_division, 60)
                ax.text(36, y+.51, f"{hours} h {mins} min", color=TEAL, weight="bold",
                        fontsize=7.25, ha="center", va="center", clip_on=False,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.4))
            ax.plot([0,72],[y,y],color=GRID, lw=1.1,clip_on=False)
            ax.plot([0,72],[y,y],"o", color=col, ms=3.7, mfc="white", mew=.9, clip_on=False)
            ax.plot(m,y,marker, color=col, ms=4.8, mec="white", mew=.45)
            ax.text(82, y, "≤25" if value == 25 else f"{value:.0f}", ha="left", va="center", color=col,
                    weight="bold", fontsize=8.3, clip_on=False)
            if not i:
                ax.text(-9, y, ["PPS","Early","Late"][j], ha="right", va="center", color=col,
                        weight="bold", fontsize=7.6, clip_on=False)
        txt(fig, x+28.3, 126.5, r"$n_{80}$", 8, INK, "center")
    txt(fig, 141, 163.2, "Hours after division at 50 cells per visit", 8, INK, "center")


def main():
    fig = canvas(HEIGHT)
    scn_clock(fig)
    scn_success(fig)
    calibration(fig)
    fly(fig)
    rpe_plane(fig)
    rpe_info(fig)
    rpe_replay(fig)
    rpe_budgets(fig)
    save(fig, 8)


if __name__ == "__main__":
    main()
