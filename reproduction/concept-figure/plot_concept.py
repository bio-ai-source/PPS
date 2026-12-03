"""Fig. 1 (concept, no formulas): destructive snapshots, half-turn aliasing and what PPS predicts.

Panels a and b are schematic. Panels c and d are computed with the ppsdesign package
from the anisotropy profile of the RPE1 control cohort (window from 30 min after
mitosis); every plotted value is written to concept-source-data.csv.

    python concept-figure/plot_concept.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER.parent / "src"))
import figstyle as fs  # noqa: E402
import ppsdesign as pd  # noqa: E402

W, H = 180.0, 104.0
CELLS = 100
EQUAL = np.array([0.0, 3.0, 6.0])
SHIFTED = np.array([0.0, 0.75, 6.0])
DOMAIN = 180.0                     # width of the admissible rate range, degrees per hour


def pilot_profile():
    rows = list(csv.DictReader((PAPER.parent / "examples" / "rpe1-pilot-anisotropy.csv").open()))
    return pd.table_anisotropy([float(r["time"]) for r in rows], [float(r["anisotropy"]) for r in rows])


def text(cv, x, y, s, size=fs.SMALL_SIZE, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    kw.setdefault("color", fs.INK)
    cv.text(x, y, s, fontsize=size, **kw)


def heading(cv, x, y, letter, title):
    cv.text(x, y, letter, fontsize=fs.LABEL_SIZE, fontweight="bold", ha="left", va="baseline")
    cv.text(x + 4.2, y, title, fontsize=fs.TITLE_SIZE, ha="left", va="baseline")


def arrow(cv, a, b, color=fs.SLATE, lw=.8, scale=6):
    cv.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, color=color,
                                 linewidth=lw, shrinkA=0, shrinkB=0))


def glyph(cv, x, y, angle, major, minor, color, alpha=1.0, lw=1.0):
    """Ellipse with its long axis; angle in degrees anticlockwise (screen y points down)."""
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-angle, facecolor=color,
                         edgecolor="none", alpha=.15 * alpha))
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-angle, facecolor="none",
                         edgecolor=color, linewidth=.5, alpha=.8 * alpha))
    r = np.radians(angle)
    dx, dy = 1.18 * major * np.cos(r), -1.18 * major * np.sin(r)
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=lw, alpha=alpha,
            solid_capstyle="round")


def cloud(cv, x, y, angle, major, minor, rng, half):
    pts = rng.standard_normal((90, 2)) * (.5 * major, .5 * minor)
    r = np.radians(angle)
    px = pts[:, 0] * np.cos(r) - pts[:, 1] * np.sin(r)
    py = -(pts[:, 0] * np.sin(r) + pts[:, 1] * np.cos(r))
    keep = np.maximum(abs(px), abs(py)) < half - .6
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-angle, facecolor=fs.WASH,
                         edgecolor=fs.FAINT, linewidth=.5, zorder=1))
    cv.scatter(x + px[keep], y + py[keep], s=1.2, color=fs.MUTED, alpha=.7, linewidths=0, zorder=2)
    dx, dy = 1.15 * major * np.cos(r), -1.15 * major * np.sin(r)
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=fs.SLATE, lw=1.3, zorder=3,
            solid_capstyle="round")


def panel_a(cv):
    heading(cv, 3, 5, "a", "Every visit measures new cells")
    rng = np.random.default_rng(7)
    centres = 12 + 19.5 * np.arange(4)
    angles = (95, 60, 25, -10)
    shapes = ((5.6, 1.9), (5.3, 2.2), (5.0, 2.5), (4.7, 2.8))
    half, mid = 7.0, 31.5
    for k, (x, angle, shape) in enumerate(zip(centres, angles, shapes), start=1):
        text(cv, x, 9.4, f"Visit {k}", ha="center")
        cv.add_patch(Circle((x, 14.6), 2.6, facecolor="white", edgecolor=fs.MUTED, linewidth=.6))
        cv.add_patch(Circle((x, 14.6), 1.7, facecolor=fs.WASH, edgecolor="none"))
        arrow(cv, (x, 17.5), (x, mid - half - .8), color=fs.MUTED, lw=.6, scale=4.5)
        cv.plot([x - half, x - half, x + half], [mid - half, mid + half, mid + half],
                color=fs.MUTED, lw=.5)
        cloud(cv, x, mid, angle, *shape, rng, half)
    text(cv, centres[0] - half - 1.6, mid, "Reporter 2", ha="center", rotation=90)
    text(cv, centres[0], mid + half + 2.4, "Reporter 1", ha="center")
    text(cv, centres[0] + 3.4, 14.6, "fix and\nmeasure", size=fs.SMALL_SIZE - .3, color=fs.MUTED,
         ha="left")
    arrow(cv, (centres[0] - half, 46.2), (centres[-1] + half + 2, 46.2), color=fs.INK, lw=.6, scale=5)
    text(cv, centres[-1] + half + 2, 43.9, "Time after synchronization", ha="right")
    text(cv, 3, 52.6, "The principal axis rotates as the cohort progresses. Because an undirected",
         color=fs.INK)
    text(cv, 3, 55.9, "axis repeats every 180° half-turn from an unknown initial angle, rates alias.",
         color=fs.INK)


def panel_b(cv):
    left = 92
    heading(cv, left, 5, "b", "Equally spaced visits cannot separate some rates")
    x0, step = 117.5, 3.62
    columns = x0 + step * np.arange(17)
    hours = np.arange(17) * 0.375               # 22.5-min columns
    slow = 80 - 18 * hours                      # degrees
    fast = slow + 60 * hours                    # 60 degrees per hour faster: half a turn per 3 h
    visits, moved = (0, 8, 16), 2               # 0, 3 and 6 h; moved visit at 45 min
    top, bottom, half = 10.0, 31.0, 1.75
    for number, j in enumerate(visits, start=1):
        cv.add_patch(Rectangle((columns[j] - half, top), 2 * half, bottom - top, facecolor=fs.WASH,
                               edgecolor="none", zorder=0))
    cv.add_patch(Rectangle((columns[moved] - half, top), 2 * half, bottom - top, facecolor="none",
                           edgecolor=fs.BLUE, linewidth=.8, linestyle=(0, (2.2, 1.6)), zorder=0))
    for j, x in enumerate(columns):
        strength = 1.0 if (j in visits or j == moved) else .35
        glyph(cv, x, 15.3, slow[j], 1.45, .55, fs.SLATE, alpha=strength)
        glyph(cv, x, 25.0, fast[j], 1.45, .55, fs.VERMILLION, alpha=strength)
    text(cv, x0 - 4, 15.3, "Slower cohort", ha="right")
    text(cv, x0 - 4, 24.0, "Faster cohort", ha="right")
    text(cv, x0 - 4, 27.0, "(half a turn more", ha="right", color=fs.MUTED)
    text(cv, x0 - 4, 29.7, "every 3 h)", ha="right", color=fs.MUTED)
    axis_y = 35.0
    cv.plot([columns[0], columns[-1]], [axis_y, axis_y], color=fs.INK, lw=.6)
    for hour in range(7):
        x = x0 + step * hour / 0.375
        cv.plot([x, x], [axis_y, axis_y + .9], color=fs.INK, lw=.6)
        text(cv, x, axis_y + 2.6, f"{hour}", ha="center")
    text(cv, x0 - 4, axis_y + 1.2, "Hours", ha="right")
    for j in visits:
        text(cv, columns[j], 8.0, "visit", ha="center", color=fs.SLATE)
    text(cv, columns[moved], 8.0, "moved", ha="center", color=fs.BLUE)
    text(cv, left, 44.0, "At 0, 3 and 6 h both cohorts share the same axis, producing identically",
         color=fs.INK)
    text(cv, left, 47.3, "distributed snapshots regardless of cell count. Moving the middle visit to",
         color=fs.INK)
    text(cv, left, 50.6, "45 min separates their axes and makes the first interval unambiguous",
         color=fs.INK)
    text(cv, left, 53.9, "across all rates within ±90°/h.", color=fs.INK)


def separation_curves(model):
    gaps = np.linspace(0.05, 180, 3601)
    out = {}
    for name, times in (("equal", EQUAL), ("moved", SHIFTED)):
        q = pd.angular_information(np.full(3, CELLS), model(times))
        out[name] = pd.closest_kl(np.deg2rad(gaps), times, q)
    return gaps, out


def panel_c(fig, cv, model, rows):
    heading(cv, 3, 63.5, "c", "Separation from each rival, computed before the experiment")
    ax = fs.place(fig, 16, 71, 66, 25)
    gaps, curves = separation_curves(model)
    floor = 1e-2
    ax.semilogy(gaps, np.maximum(curves["equal"], floor), color=fs.SLATE, lw=1.1, ls=(0, (4, 2)),
                label="Visits at 0, 3 and 6 h")
    ax.semilogy(gaps, np.maximum(curves["moved"], floor), color=fs.BLUE, lw=1.3,
                label="Middle visit moved to 45 min")
    needed = pd.psi_needed(0.8, 0.05, "np") / 2
    cap = pd.psi_needed(0.8, 0.05, "cap") / 2
    ax.axhline(needed, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.5)))
    ax.axhspan(floor, cap, color=fs.WASH, zorder=0)
    ax.text(90, needed * 1.3, "80% exclusion", fontsize=fs.SMALL_SIZE - .4,
            color=fs.MUTED, ha="center", va="bottom")
    ax.text(90, cap * .5, "unreachable", fontsize=fs.SMALL_SIZE - .4,
            color=fs.MUTED, ha="center", va="top")
    for alias in (60, 120, 180):
        ax.annotate("", xy=(alias, floor * 1.05), xytext=(alias, floor * 3.2),
                    arrowprops=dict(arrowstyle="-|>", color=fs.SLATE, lw=.6, mutation_scale=5))
    ax.set_xlim(0, 180)
    ax.set_ylim(floor, 3e3)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("Rival rate minus true rate (°/h)")
    ax.set_ylabel("Divergence of the\nclosest snapshots (nats)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.985), ncols=2, fontsize=fs.SMALL_SIZE - .4, columnspacing=1.2, handlelength=2.0)
    for g, e, m in zip(gaps[::20], curves["equal"][::20], curves["moved"][::20]):
        rows.append(dict(panel="c", rate_difference_deg_h=g, equal_kl_nats=e, moved_kl_nats=m))


def panel_d(fig, cv, model, rows):
    heading(cv, 92, 63.5, "d", "Cells per visit to exclude the hardest rival")
    ax = fs.place(fig, 120, 70, 56, 21)
    band = np.deg2rad(np.linspace(30, 180, 4097))
    entries = []
    for name, times in (("Visits 0, 3, 6 h", EQUAL), ("Middle visit\nat 45 min", SHIFTED)):
        rho = model(times)
        q = pd.angular_information(np.full(3, 1), rho)
        worst = band[int(np.argmin(pd.separation(band, times, q)))]
        best_test = pd.cells_needed(times, rho, worst, method="np")[1].max()
        any_set = pd.cells_needed(times, rho, worst, method="cap")[1].max()
        entries.append((name, best_test, any_set, np.rad2deg(worst)))
        rows.append(dict(panel="d", schedule=name.replace("\n", " "), hardest_rival_deg_h=np.rad2deg(worst),
                         cells_most_powerful_test=best_test, cells_lower_bound_any_honest_set=any_set))
    y = np.arange(len(entries))[::-1]
    for yi, (name, best_test, any_set, worst) in zip(y, entries):
        if np.isfinite(best_test):
            ax.barh(yi, best_test, height=.5, color=fs.BLUE, alpha=.85)
            ax.plot([any_set, any_set], [yi - .32, yi + .32], color=fs.INK, lw=1.0)
            ax.text(best_test + 3, yi, f"{int(best_test)} with the most powerful test;",
                    va="bottom", fontsize=fs.SMALL_SIZE - .2)
            ax.text(best_test + 3, yi, f"no valid 95% set below {int(any_set)} (black tick)",
                    va="top", fontsize=fs.SMALL_SIZE - .2, color=fs.MUTED)
        else:
            ax.barh(yi, 140, height=.5, color=fs.FAINT, hatch="////", edgecolor="white", lw=0)
            ax.text(70, yi, "impossible at any count", ha="center", va="center",
                    fontsize=fs.SMALL_SIZE, color=fs.INK)
    ax.set_yticks(y, [e[0] for e in entries])
    ax.set_xlim(0, 140)
    ax.set_ylim(-.6, 1.9)
    ax.set_xlabel("Cells per visit (80% exclusion, 5% level)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    fs.apply()
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")
    model = pilot_profile()
    rows = []
    panel_a(cv)
    panel_b(cv)
    panel_c(fig, cv, model, rows)
    panel_d(fig, cv, model, rows)
    fs.save(fig, HERE / "fig1-concept.pdf", "Destructive snapshots and half-turn aliasing")
    fig.savefig(HERE / "fig1-concept.png", dpi=220)
    fields = sorted({k for r in rows for k in r})
    with (HERE / "concept-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["panel"] == "d":
            print(r)


if __name__ == "__main__":
    main()
