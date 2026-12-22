"""Fig. 1 (concept, no formulas): destructive snapshots, half-turn aliasing, what PPS predicts
and collection geometry in traceable GEO RNA time courses.

Panels a and b are schematic. Panel c is computed with the ppsdesign package from the
anisotropy profile of the RPE1 control cohort (window from 30 min after mitosis); its
cell budgets invert the exact finite-sample likelihood-ratio distribution at the hardest
rival. Panel d summarizes the GEO schedule survey (design-survey/results/arm-summary.csv).
Every plotted value is written to concept-source-data.csv.

    python concept-figure/plot_concept.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER.parent / "src"))
sys.path.insert(0, str(PAPER / "rival-power"))
import figstyle as fs  # noqa: E402
import ppsdesign as pd  # noqa: E402
from gaussian_power import pair_at_gap  # noqa: E402

W, H = 180.0, 102.0
CELLS = 100
EQUAL = np.array([0.0, 3.0, 6.0])
SHIFTED = np.array([0.0, 0.75, 6.0])
DOMAIN = 180.0


def pilot_profile():
    rows = list(csv.DictReader((PAPER.parent / "examples" / "rpe1-pilot-anisotropy.csv").open()))
    return pd.table_anisotropy([float(r["time"]) for r in rows], [float(r["anisotropy"]) for r in rows])


def text(cv, x, y, s, size=fs.SMALL_SIZE, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    kw.setdefault("color", fs.INK)
    cv.text(x, y, s, fontsize=size, **kw)


def heading(cv, x, y, letter, title):
    cv.text(x, y, letter, fontsize=fs.LABEL_SIZE, fontweight="bold", ha="left", va="baseline", color=fs.INK)
    cv.text(x + 4.4, y, title, fontsize=fs.TITLE_SIZE, fontweight="medium", ha="left", va="baseline", color=fs.INK)


def arrow(cv, a, b, color=fs.SLATE, lw=.85, scale=6):
    cv.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, color=color,
                                 linewidth=lw, shrinkA=0, shrinkB=0))


def glyph(cv, x, y, angle, major, minor, color, alpha=1.0, lw=1.1):
    """Ellipse with its long axis; angle in degrees anticlockwise (screen y points down)."""
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-angle, facecolor=color,
                         edgecolor="none", alpha=.18 * alpha))
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-angle, facecolor="none",
                         edgecolor=color, linewidth=.55, alpha=.85 * alpha))
    r = np.radians(angle)
    dx, dy = 1.22 * major * np.cos(r), -1.22 * major * np.sin(r)
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=lw, alpha=alpha,
            solid_capstyle="round")


def cloud(cv, x, y, angle, major, minor, rng, half, axis_color):
    pts = rng.standard_normal((95, 2)) * (.48 * major, .48 * minor)
    r = np.radians(angle)
    px = pts[:, 0] * np.cos(r) - pts[:, 1] * np.sin(r)
    py = -(pts[:, 0] * np.sin(r) + pts[:, 1] * np.cos(r))
    keep = np.maximum(abs(px), abs(py)) < half - .6
    cv.add_patch(Ellipse((x, y), 2.15 * major, 2.15 * minor, angle=-angle, facecolor=axis_color,
                         edgecolor="none", alpha=.09, zorder=1))
    cv.add_patch(Ellipse((x, y), 1.85 * major, 1.85 * minor, angle=-angle, facecolor="none",
                         edgecolor=axis_color, linewidth=.55, alpha=.55, zorder=1))
    cv.scatter(x + px[keep], y + py[keep], s=1.4, color=fs.SLATE, alpha=.55, linewidths=0, zorder=2)
    dx, dy = 1.15 * major * np.cos(r), -1.15 * major * np.sin(r)
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=axis_color, lw=1.55, zorder=3,
            solid_capstyle="round")


def panel_a(cv):
    heading(cv, 3, 5.2, "a", "Destructive snapshots measure distinct cells")
    rng = np.random.default_rng(7)
    centres = 12.5 + 19.8 * np.arange(4)
    angles = (95, 60, 25, -10)
    shapes = ((5.6, 1.85), (5.3, 2.15), (5.0, 2.45), (4.7, 2.75))
    shades = (fs.BLUE, "#247BB8", "#3891C8", fs.GREEN)
    half, mid = 7.1, 32.8
    for k, (x, angle, shape, col) in enumerate(zip(centres, angles, shapes, shades), start=1):
        text(cv, x, 9.6, f"Visit {k}", ha="center", fontweight="medium")
        # Stylized cell + nucleus icon
        cv.add_patch(Circle((x, 15.0), 2.8, facecolor=fs.WASH, edgecolor=col, linewidth=.75))
        cv.add_patch(Circle((x + .3, 15.1), 1.35, facecolor=col, edgecolor="none", alpha=.28))
        arrow(cv, (x, 18.2), (x, mid - half - 1.0), color=fs.MUTED, lw=.65, scale=4.8)
        cv.add_patch(Rectangle((x - half, mid - half), 2 * half, 2 * half,
                               facecolor="#FAFCFE", edgecolor="none", zorder=0))
        cv.plot([x - half, x - half, x + half], [mid - half, mid + half, mid + half],
                color=fs.MUTED, lw=.6)
        cloud(cv, x, mid, angle, *shape, rng, half, col)
    text(cv, centres[0] - half - 1.9, mid, "Reporter 2", ha="center", rotation=90)
    text(cv, centres[0], mid + half + 2.6, "Reporter 1", ha="center")
    text(cv, centres[0] + 3.6, 15.0, "Harvest &\nmeasure", size=6.2, color=fs.MUTED,
         ha="left", linespacing=1.05)
    arrow(cv, (centres[0] - half, 47.6), (centres[-1] + half + 1.5, 47.6), color=fs.INK, lw=.75, scale=5.5)
    text(cv, centres[-1] + half + 1.5, 45.1, "Time after synchronization", ha="right")


def panel_b(cv):
    left = 93
    heading(cv, left, 5.2, "b", "Equal spacing induces exact half-turn aliases")
    x0, step = 118.2, 3.62
    columns = x0 + step * np.arange(17)
    hours = np.arange(17) * 0.375
    slow = 80 - 18 * hours
    fast = slow + 60 * hours
    visits, moved = (0, 8, 16), 2
    top, bottom, half = 11.2, 33.2, 1.85
    for j in visits:
        cv.add_patch(FancyBboxPatch((columns[j] - half, top), 2 * half, bottom - top,
                                    boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=fs.WASH, edgecolor=fs.FAINT, linewidth=.45, zorder=0))
    cv.add_patch(FancyBboxPatch((columns[moved] - half, top), 2 * half, bottom - top,
                                boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor="#EBF4FC", edgecolor=fs.BLUE, linewidth=.85,
                                linestyle=(0, (2.4, 1.4)), zorder=0))
    for j, x in enumerate(columns):
        strength = 1.0 if (j in visits or j == moved) else .30
        glyph(cv, x, 16.6, slow[j], 1.52, .56, fs.SLATE, alpha=strength, lw=1.15 if strength == 1 else .75)
        glyph(cv, x, 27.0, fast[j], 1.52, .56, fs.VERMILLION, alpha=strength, lw=1.15 if strength == 1 else .75)
    text(cv, x0 - 4.0, 16.6, "Slower cohort", ha="right", fontweight="medium")
    text(cv, x0 - 4.0, 25.4, "Faster cohort", ha="right", fontweight="medium", color=fs.VERMILLION)
    text(cv, x0 - 4.0, 28.5, "(+180° every 3 h)", ha="right", color=fs.MUTED, size=6.3)
    axis_y = 37.6
    cv.plot([columns[0], columns[-1]], [axis_y, axis_y], color=fs.INK, lw=.65)
    for hour in range(7):
        x = x0 + step * hour / 0.375
        cv.plot([x, x], [axis_y, axis_y + 1.0], color=fs.INK, lw=.65)
        text(cv, x, axis_y + 2.9, f"{hour}", ha="center")
    text(cv, x0 - 4.0, axis_y + 1.2, "Hours", ha="right")
    for j in visits:
        text(cv, columns[j], 9.1, "Equal", ha="center", color=fs.SLATE, size=6.1)
    text(cv, columns[moved], 9.1, "45 min", ha="center", color=fs.BLUE, fontweight="bold", size=6.2)
    text(cv, columns[moved], bottom + 2.1, "Diverge", ha="center", color=fs.BLUE, size=6.0)
    text(cv, columns[8], bottom + 2.1, "Match", ha="center", color=fs.MUTED, size=6.0)


def separation_curves(model):
    gaps = np.unique(np.r_[np.linspace(0.05, 180, 3601), 60, 120])
    out = {}
    for name, times in (("equal", EQUAL), ("moved", SHIFTED)):
        q = pd.angular_information(np.full(3, CELLS), model(times))
        out[name] = pd.closest_kl(np.deg2rad(gaps), times, q)
    return gaps, out


def cell_budgets(model, rows):
    band = np.deg2rad(np.linspace(30, 180, 4097))
    out = {}
    for name, times in (("equal", EQUAL), ("moved", SHIFTED)):
        rho = model(times)
        q = pd.angular_information(np.full(3, 1), rho)
        worst = band[int(np.argmin(pd.separation(band, times, q)))]
        any_set = pd.cells_needed(times, rho, worst, method="cap")[1].max()
        power_before = power_at = None
        if np.isfinite(any_set):
            def power(n):
                law, _ = pair_at_gap(times, np.full(len(times), n), rho, 1.0, worst)
                return law.ceiling(0.05)[1]

            best_test = int(any_set)
            while power(best_test) < 0.8:
                best_test += 1
            power_at = power(best_test)
            power_before = power(best_test - 1) if best_test > 1 else 0.05
        else:
            best_test = np.inf
        out[name] = (best_test, any_set, np.rad2deg(worst))
        label = "Visits 0, 3, 6 h" if name == "equal" else "Middle visit at 45 min"
        rows.append(dict(panel="c (cell budget)", schedule=label, hardest_rival_deg_h=np.rad2deg(worst),
                         cells_most_powerful_test=best_test, variation_lower_bound=any_set, cells_lower_bound_any_honest_set=best_test,
                         exact_np_power_one_cell_fewer=power_before, exact_np_power_at_count=power_at))
    return out


def panel_c(fig, cv, model, rows):
    heading(cv, 3, 56.5, "c", "Pre-experiment separation across rival rates")
    ax = fs.place(fig, 18.5, 69.5, 69.5, 23.0)
    fs.style_grid(ax, axis="y")
    gaps, curves = separation_curves(model)
    budget = cell_budgets(model, rows)
    floor = 1e-2
    equal_label = "Equal (0, 3, 6 h): exact aliases at 60, 120, 180°/h"
    moved_label = (f"Moved (0, 0.75, 6 h): ≥{int(budget['moved'][0])} cells/visit "
                   f"for 80% exclusion")
    y_eq = np.maximum(curves["equal"], floor)
    y_mv = np.maximum(curves["moved"], floor)
    ax.fill_between(gaps, floor, y_mv, color=fs.BLUE, alpha=.08, lw=0, zorder=1)
    ax.semilogy(gaps, y_eq, color=fs.SLATE, lw=1.15, ls=(0, (4, 2)), label=equal_label, zorder=3)
    ax.semilogy(gaps, y_mv, color=fs.BLUE, lw=1.45, label=moved_label, zorder=4)
    worst = budget["moved"][2]
    i = int(np.argmin(abs(gaps - worst)))
    ax.plot(gaps[i], curves["moved"][i], "o", ms=4.2, mfc="white", mec=fs.BLUE, mew=1.1, zorder=5)
    needed = pd.psi_needed(0.8, 0.05, "np") / 2
    cap = pd.psi_needed(0.8, 0.05, "cap") / 2
    ax.axhline(needed, color=fs.MUTED, lw=.7, ls=(0, (1.6, 1.5)), zorder=2)
    ax.axhspan(floor, cap, color=fs.WARM_WASH, alpha=.85, zorder=0)
    ax.axhline(cap, color=fs.VERMILLION, lw=.5, alpha=.45, zorder=2)
    ax.text(90, needed * 1.45, "Normal (3.09 nats)", color=fs.SLATE, ha="center", va="bottom", size=6.2)
    ax.text(90, np.sqrt(floor * cap), "80% power unattainable\n(<1.65 nats, Theorem 2)", color=fs.VERMILLION,
            ha="center", va="center", linespacing=1.05, size=5.7,
            bbox=dict(boxstyle="round,pad=0.14", fc=fs.WARM_WASH, ec="none", alpha=0.88), zorder=4)
    for alias in (60, 120, 180):
        ax.annotate("", xy=(alias, floor * 1.08), xytext=(alias, floor * 4.5),
                    arrowprops=dict(arrowstyle="-|>", color=fs.VERMILLION, lw=.8, mutation_scale=5.5),
                    annotation_clip=False)
    ax.set_xlim(0, 180)
    ax.set_ylim(floor, 3e3)
    ax.set_yticks([1e-2, 1, 1e2])
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("Rival rate minus true rate (°/h)")
    ax.set_ylabel("Closest-law KL\ndivergence (nats)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncols=1, handlelength=2.2,
              borderaxespad=.1, labelspacing=.28)
    for g, e, m in zip(gaps, curves["equal"], curves["moved"]):
        rows.append(dict(panel="c", rate_difference_deg_h=g, equal_kl_nats=e, moved_kl_nats=m))


SURVEY = [("equally spaced", "Equally spaced"), ("repeated step", "Repeated step"),
          ("geometric", "Geometric"), ("irregular", "Irregular")]


def panel_d(fig, cv, rows):
    heading(cv, 102, 56.5, "d", "Collection timing in single-cell RNA time courses")
    table = list(csv.DictReader((PAPER / "design-survey" / "results" / "arm-summary.csv").open(encoding="utf-8")))
    table = {r["measure"]: r for r in table if r["subset"] == "all included"}
    ax = fs.place(fig, 124.5, 67.5, 49.5, 25.0)
    fs.style_grid(ax, axis="x")
    total = int(table["equally spaced"]["of"])
    for j, (key, label) in enumerate(SURVEY):
        r = table[key]
        share = 100 * float(r["fraction"])
        color = fs.BLUE if j < 2 else fs.SLATE
        ax.barh(j, share, height=.56, color=color, alpha=.89, edgecolor="none", zorder=2)
        ax.text(share+1.2, j, f"{r['count']} ({share:.1f}%)", va="center", ha="left",
                fontsize=6.3, color=color)
        rows.append(dict(panel="d", schedule_class=label, series=int(r["count"]), of=total, percent=share))
    both = table["equal or repeated step"]
    share = 100 * float(both["fraction"])
    ax.text(0, 1.07, f"Equal or repeated step: {both['count']}/{total} ({share:.1f}%)",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=6.6,
            fontweight="bold", color=fs.BLUE)
    rows.append(dict(panel="d", schedule_class="equal or repeated step", series=int(both["count"]),
                     of=total, percent=share))
    ax.set_yticks(range(len(SURVEY)), [s[1] for s in SURVEY])
    ax.set_ylim(len(SURVEY) - .45, -.6)
    ax.set_xlim(0, 61)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"GEO time courses (% of {total})")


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
    panel_d(fig, cv, rows)
    fs.save(fig, HERE / "fig1-concept.pdf", "Destructive snapshots and half-turn aliasing")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / "concept-source-data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
