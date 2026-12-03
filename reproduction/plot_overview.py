"""Draw Fig. 1: the snapshot problem, phase-profiled separation and the main results.

Panels a and b are schematic. Panels c to f are computed from the model or read from
the result tables supplied with the paper; every plotted value is also written to
source-data/figure-1-overview.csv.

All text is typeset by XeLaTeX through Matplotlib's pgf backend (figstyle.apply_latex),
so the formulas use the math fonts and display style of the manuscript.

Run from the paper directory:  python plot_overview.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

import figstyle as fs
from pps import separation

PAPER = Path(__file__).resolve().parent
W, H = 180.0, 154.2                      # figure size in millimetres
X0, RIGHT = 6.2, 178.0                   # left and right edges of the panels
GAP = 4.0                                # space between the three columns of rows 2 and 3
COL = (RIGHT - X0 - 2 * GAP) / 3         # column width
LEFTS = [X0 + i * (COL + GAP) for i in range(3)]

# Four-visit benchmark of Fig. 4 (times in units of the observation horizon).
CELLS, EPSILON, DAMPING = 1600, 0.18, 0.9
EQUAL = np.array([0, 1 / 3, 2 / 3, 1])
MOVED = np.array([0, 1 / 3, 1 / 2, 1])
ALIAS = 3 * np.pi                        # rate difference aliased by the equal spacing
THRESHOLD = 6.25                         # overlap threshold of the shifted RPE1 schedule (degrees)
TINT = "#eaf3f9"                         # light blue fill
SMALL, BASE, FORMULA = fs.SMALL_SIZE, fs.BASE_SIZE, 7.2      # text sizes besides titles and panel letters


def table(relative):
    with (PAPER / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def information(times):
    """Angular Fisher information q_k of each visit in the four-visit benchmark."""
    radius = EPSILON * np.exp(-2 * DAMPING * np.asarray(times, dtype=float))
    return 4 * CELLS * radius**2 / (1 - radius**2)


def closest_kl(gaps, times):
    """Closest-law KL divergence Psi(h)/2 and the local information I_e of a schedule."""
    radius = EPSILON * np.exp(-2 * DAMPING * times)
    psi, local = separation(gaps, times, [CELLS] * len(times), radius, 1.0)
    return psi / 2, local


# ---------------------------------------------------------------- drawing helpers
def text(cv, x, y, string, size=SMALL, **kwargs):
    kwargs.setdefault("ha", "left")
    kwargs.setdefault("va", "center")
    kwargs.setdefault("color", fs.INK)
    return cv.text(x, y, string, fontsize=size, **kwargs)


def lines(cv, x, y, strings, *, pitch, size=SMALL, **kwargs):
    """Set lines of text on the baselines y, y + pitch, ...: the leading does not depend on the content."""
    for i, string in enumerate(strings):
        text(cv, x, y + pitch * i, string, size=size, va="baseline", **kwargs)


def box(cv, x, y, w, h, *, face="white", edge=fs.FAINT, lw=.6, radius=1.2, **kwargs):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=face, edgecolor=edge, linewidth=lw, **kwargs)
    cv.add_patch(patch)
    return patch


def arrow(cv, start, end, *, color=fs.SLATE, lw=.9, scale=6.5, style="-|>", **kwargs):
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale, color=color,
                            linewidth=lw, shrinkA=0, shrinkB=0, **kwargs)
    cv.add_patch(patch)
    return patch


def glyph(cv, x, y, angle, major, minor, color, *, alpha=1.0, lw=1.0):
    """An ellipse and its major axis; the angle is anticlockwise from the horizontal (radians)."""
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-np.degrees(angle), facecolor=color,
                         edgecolor="none", alpha=.16 * alpha))
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-np.degrees(angle), facecolor="none",
                         edgecolor=color, linewidth=.5, alpha=.8 * alpha))
    reach = 1.16 * major
    dx, dy = reach * np.cos(angle), -reach * np.sin(angle)
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=lw, alpha=alpha, solid_capstyle="round")


def cloud(cv, x, y, angle, major, minor, rng, *, cells=80, limit=np.inf):
    """A sampled population with its covariance ellipse and major axis."""
    points = rng.standard_normal((cells, 2)) * (.5 * major, .5 * minor)
    c, s = np.cos(angle), np.sin(angle)
    px = points[:, 0] * c - points[:, 1] * s
    py = -(points[:, 0] * s + points[:, 1] * c)
    inside = np.maximum(np.abs(px), np.abs(py)) < limit
    px, py = x + px[inside], y + py[inside]
    cv.add_patch(Ellipse((x, y), 2 * major, 2 * minor, angle=-np.degrees(angle), facecolor=fs.WASH,
                         edgecolor=fs.FAINT, linewidth=.5, zorder=1))
    cv.scatter(px, py, s=1.3, color=fs.MUTED, alpha=.65, linewidths=0, zorder=2)
    reach = 1.15 * major
    dx, dy = reach * c, -reach * s
    cv.plot([x - dx, x + dx], [y - dy, y + dy], color=fs.SLATE, lw=1.3, solid_capstyle="round", zorder=3)


def heading(cv, x, y, letter, title, note=""):
    cv.text(x, y, letter, fontsize=fs.LABEL_SIZE, fontweight="bold", ha="left", va="baseline", color=fs.INK)
    cv.text(x + 4.4, y, title, fontsize=fs.TITLE_SIZE, ha="left", va="baseline", color=fs.INK)
    if note:
        cv.text(x + 4.4, y + 3.3, note, fontsize=SMALL, ha="left", va="baseline", color=fs.MUTED)


def row_tag(cv, top, bottom, label):
    """A vertical tag naming the part of the argument that a row of panels presents."""
    box(cv, 1.0, top, 3.4, bottom - top, face="#dfe4e9", edge="none", radius=.9)
    cv.text(2.7, (top + bottom) / 2, label, fontsize=BASE, fontweight="bold", color=fs.SLATE,
            rotation=90, ha="center", va="center")


# ---------------------------------------------------------------- row 1: the problem
def panel_a(cv):
    """Destructive snapshots: new cells at each visit, an axis defined modulo a half-turn."""
    heading(cv, X0, 4.3, "a", "Destructive snapshots of a rotating population")
    rng = np.random.default_rng(11)
    centres = X0 + 9.6 + 14.5 * np.arange(4)
    angles = np.radians((18, 50, 82, 114))
    shapes = ((5.2, 1.9), (4.9, 2.3), (4.6, 2.75), (4.3, 3.1))
    half, mid = 6.3, 17.0
    for k, (x, angle, (major, minor)) in enumerate(zip(centres, angles, shapes), start=1):
        cv.plot([x - half, x - half, x + half], [mid - half, mid + half, mid + half], color=fs.MUTED, lw=.5)
        cloud(cv, x, mid, angle, major, minor, rng, limit=half - .7)
        text(cv, x, mid - half - 1.9, f"Visit {k}", ha="center")
    text(cv, centres[0], mid + half + 2.0, "Marker 1", ha="center")
    text(cv, centres[0] - half - 1.7, mid, "Marker 2", ha="center", rotation=90)
    axis_y = 29.3
    arrow(cv, (centres[0] - half, axis_y), (centres[-1] + half + 1.0, axis_y), color=fs.INK, lw=.6, scale=5)
    for k, x in enumerate(centres, start=1):
        cv.plot([x, x], [axis_y - .9, axis_y + .9], color=fs.INK, lw=.6)
        text(cv, x, axis_y + 2.9, rf"$t_{k}$", ha="center", size=BASE)
    text(cv, centres[-1] + half + 1.0, axis_y + 2.9, "Time", ha="right")
    lines(cv, centres[0] - half - 2.4, 37.5,
          ("Each visit measures a new sample of cells; no cell is",
           "measured twice. The long axis of the population turns",
           r"at the rate $\omega$ to be estimated, and its elongation decays.",
           "An axis has no direction: it is observed modulo 180°."), pitch=3.3)


def panel_b(cv):
    """Two rates whose axes coincide at equally spaced visits and are perpendicular at a moved one."""
    left = 69.0
    heading(cv, left, 4.3, "b",
            "Half-turn aliasing: different rates, identically distributed snapshots for any number of cells")
    x0, step = 101.0, 4.95
    columns = x0 + step * np.arange(13)
    times = np.arange(13) / 12
    slow = np.radians(15) + (np.pi / 2) * times
    fast = slow + ALIAS * times
    visits, moved = (0, 4, 8, 12), 6
    top, bottom, half = 10.4, 30.5, 2.5
    label_x = x0 - 4.0
    for number, j in enumerate(visits, start=1):
        cv.add_patch(Rectangle((columns[j] - half, top), 2 * half, bottom - top, facecolor=fs.WASH,
                               edgecolor="none", zorder=0))
        text(cv, columns[j], top - 1.7, str(number), ha="center")
    cv.add_patch(Rectangle((columns[moved] - half, top), 2 * half, bottom - top, facecolor="none",
                           edgecolor=fs.BLUE, linewidth=.8, linestyle=(0, (2.2, 1.6)), zorder=0))
    text(cv, columns[moved], top - 1.7, "3 (moved)", ha="center", color=fs.BLUE)
    text(cv, label_x, top - 1.7, "Visit", ha="right", size=BASE)
    for j, x in enumerate(columns):
        strength = 1.0 if (j in visits or j == moved) else .42
        shape = 1.75, 1.75 * (.42 + .16 * times[j])
        glyph(cv, x, 14.4, slow[j], *shape, fs.SLATE, alpha=strength)
        glyph(cv, x, 21.1, fast[j], *shape, fs.VERMILLION, alpha=strength)
    text(cv, label_x, 14.4, r"Rate $\omega$", ha="right", size=BASE)
    text(cv, label_x, 20.1, r"Rate $\omega+\pi/\Delta$", ha="right", size=BASE)
    text(cv, label_x, 23.3, r"(+ half a turn per interval $\Delta$)", ha="right")
    text(cv, label_x, 27.8, "Angle between the axes", ha="right", size=BASE)
    for j in visits:
        text(cv, columns[j], 27.8, "0°", ha="center", size=BASE)
    text(cv, columns[moved], 27.8, "90°", ha="center", color=fs.BLUE, fontweight="bold")

    # Time axis and the two schedules.
    axis_y = 33.1
    cv.plot([columns[0], columns[-1]], [axis_y, axis_y], color=fs.INK, lw=.6)
    for j, label in zip(visits, ("$0$", r"$\Delta$", r"$2\Delta$", r"$3\Delta$")):
        cv.plot([columns[j], columns[j]], [axis_y, axis_y + 1.0], color=fs.INK, lw=.6)
        text(cv, columns[j], axis_y + 2.9, label, ha="center")
    cv.plot([columns[moved], columns[moved]], [axis_y, axis_y + 1.0], color=fs.BLUE, lw=.8)
    text(cv, columns[moved], axis_y + 2.9, r"$3\Delta/2$", ha="center", color=fs.BLUE)
    text(cv, label_x, axis_y + 1.4, "Time", ha="right", size=BASE)
    rows = ((41.0, "Equal spacing", visits, "exact alias", fs.VERMILLION),
            (45.8, r"Visit 3 earlier by $\Delta/2$", (0, 4, moved, 12), "alias removed", fs.BLUE))
    for y, label, chosen, outcome, color in rows:
        text(cv, label_x, y, label, ha="right", size=BASE)
        cv.plot([columns[0], columns[-1]], [y, y], color=fs.FAINT, lw=.6, zorder=1)
        for j in chosen:
            cv.plot(columns[j], y, "o", ms=4.2, color=fs.BLUE if j == moved else fs.SLATE,
                    mec="white", mew=.6, zorder=3)
        text(cv, columns[-1] + 2.6, y, outcome, color=color, fontweight="bold")
    y = rows[1][0]
    cv.plot(columns[8], y, "o", ms=4.2, mfc="white", mec=fs.FAINT, mew=.7, zorder=2)
    arrow(cv, (columns[8] - 1.3, y), (columns[moved] + 1.5, y), color=fs.BLUE, lw=.8, scale=5, zorder=4)


# ---------------------------------------------------------------- row 2: the theory
def model_box(fig, cv, rows, top, height):
    """The statistical model, the design variables and the angular information of each visit."""
    left = LEFTS[0]
    box(cv, left, top, COL, height)
    text(cv, left + 2.0, top + 3.7, "Model and design", size=BASE, fontweight="bold")
    lines(cv, left + 2.0, top + 9.3,
          ("Independent, centred",
           "Gaussian snapshots;",
           "major axis at",
           r"$\phi+\omega t_k$ modulo $\pi$ (180°).",
           r"Unknown: rate $\omega\in\Omega$,",
           r"initial phase $\phi$.",
           r"Design: visit times $t_k$,",
           r"cells per visit $n_k$."), pitch=3.4)
    ax = fs.place(fig, left + 39.0, top + 4.6, COL - 39.0 - 2.6, 24.3)
    grid = np.linspace(0, 1, 200)
    weights = information(MOVED)
    colors = [fs.SLATE, fs.SLATE, fs.BLUE, fs.SLATE]
    ax.plot(grid, information(grid), color=fs.FAINT, lw=.8)
    ax.vlines(MOVED, 0, weights, color=colors, lw=1.1)
    ax.scatter(MOVED, weights, s=11, c=colors, edgecolors="white", linewidths=.5, zorder=3, clip_on=False)
    ax.annotate(rf"$q_3={weights[2]:.1f}$", xy=(MOVED[2] + .03, weights[2] + 7), xytext=(1.10, 128),
                fontsize=SMALL, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=.5, shrinkA=1.5, shrinkB=0))
    ax.set(xlim=(-.14, 1.08), ylim=(0, 240), xticks=MOVED, yticks=(0, 100, 200))
    ax.set_xticklabels(("1", "2", "3", "4"))
    labels = ax.get_xticklabels()
    labels[1].set_ha("right")              # visits 2 and 3 are close: set their labels apart
    labels[2].set_ha("left")
    labels[2].set_color(fs.BLUE)
    ax.spines["bottom"].set_position(("outward", 2.4))
    ax.set_xlabel("Visit", fontsize=SMALL, labelpad=1.0)
    ax.set_ylabel(r"Angular information $q_k$", fontsize=SMALL, labelpad=1.6)
    ax.tick_params(labelsize=SMALL, length=2, pad=1.5)
    for t, q in zip(MOVED, weights):
        rows.append(("c", "angular information per visit", "visit 3 earlier", "time", t, "q_k", q))
    return weights


def right_end(fig, cv, artist):
    """Right end of a text in data coordinates (millimetres)."""
    extent = artist.get_window_extent(fig.canvas.get_renderer())
    return cv.transData.inverted().transform((extent.x1, extent.y0))[0]


def separation_box(fig, cv, rows, top, height, weights):
    """Definition and closed form of the separation, and its value for the two schedules of b."""
    left, width = LEFTS[1], RIGHT - LEFTS[1]
    box(cv, left, top, width, height, face=TINT, edge=fs.BLUE, lw=.8)
    text(cv, left + 2.0, top + 3.7, r"Phase-profiled separation {\boldmath$\Psi(h)$}", size=BASE,
         fontweight="bold")
    lines(cv, left + 2.0, top + 8.6,
          ("Twice the smallest Kullback–Leibler divergence between",
           r"the snapshot distributions of two rates that differ by $h$,",
           r"over their unknown relative initial phase $b$:"), pitch=3.1)
    # Displayed equations, set in TeX's display style and aligned at the equals sign
    # (equation eq:psi of the manuscript, with q_+ written out as the sum of the q_k).
    first, second = top + 18.9, top + 26.75                  # baselines
    equals = right_end(fig, cv, text(cv, left + 3.4, first, r"$\Psi(h)$", size=FORMULA, va="baseline"))
    text(cv, equals, first, r"$\displaystyle{}=\min_{b}\sum_{k}q_k\sin^2(b+ht_k)$", size=FORMULA, va="baseline")
    closed = text(cv, equals, second,
                  r"$\displaystyle{}=\frac{1}{2}\Bigl\{\sum_{k}q_k-\Bigl|\sum_{k}q_ke^{2\mathrm{i}ht_k}\Bigr|\Bigr\}$",
                  size=FORMULA, va="baseline")
    text(cv, right_end(fig, cv, closed) + 1.4, second, "(closed form)", va="baseline", color=fs.SLATE)
    lines(cv, left + 2.0, top + 32.7,
          (r"$\Psi(h)=0$: indistinguishable; larger $\Psi(h)$: easier to distinguish.",
           r"Modulus: spectral window at angular frequency $2h$, with weights $q_k$."), pitch=3.1)

    ax = fs.place(fig, left + 73.0, top + 10.0, width - 73.0 - 3.0, 18.6)
    ax.patch.set_alpha(0)
    gaps = np.linspace(0, 4 * np.pi, 801)
    (equal, local_equal), (moved, local_moved) = closest_kl(gaps, EQUAL), closest_kl(gaps, MOVED)
    ax.plot(gaps / np.pi, equal, color=fs.SLATE, lw=1.1, ls=(0, (3.2, 1.8)), label="Equal spacing")
    ax.plot(gaps / np.pi, moved, color=fs.BLUE, lw=1.3, label=r"Visit 3 earlier by $\Delta/2$")
    at_alias = float(closest_kl(np.array([ALIAS]), MOVED)[0][0])
    assert abs(at_alias - weights[2] / 2) < 1e-9          # half the information of the moved visit
    ax.annotate("", xy=(3, at_alias - 1.9), xytext=(3, 2.1),
                arrowprops=dict(arrowstyle="-|>", color=fs.BLUE, lw=.7, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.plot(3, 0, "o", ms=4.2, color=fs.VERMILLION, mec="white", mew=.6, clip_on=False, zorder=5)
    ax.plot(3, at_alias, "o", ms=4.2, color=fs.BLUE, mec="white", mew=.6, zorder=5)
    ax.text(4.0, 61.5, r"at the alias $h=\pi/\Delta$:", fontsize=SMALL, ha="right", va="center")
    ax.text(4.0, 51.5, rf"0 $\rightarrow$ {at_alias:.1f} nats $=q_3/2$", fontsize=SMALL, ha="right", va="center")
    ax.annotate("similar local\n" + r"information $I_e$", xy=(.31, 7.4), xytext=(.80, 8.3),
                fontsize=SMALL, ha="left", va="center", color=fs.SLATE, linespacing=1.22,
                arrowprops=dict(arrowstyle="-", color=fs.SLATE, lw=.5, shrinkA=1.5, shrinkB=1.0))
    ax.set(xlim=(0, 4), ylim=(-3.5, 66), xticks=(0, 1, 2, 3, 4), yticks=(0, 20, 40))
    ax.set_xticklabels(("$0$", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$"))
    ax.spines["left"].set_bounds(0, 66)
    ax.set_xlabel(r"Rate difference $h$ (rad per time unit)", fontsize=SMALL, labelpad=1.0)
    ax.set_ylabel("Closest-law KL\n" + r"$\Psi(h)/2$ (nats)", fontsize=SMALL, labelpad=1.5, linespacing=1.3)
    ax.tick_params(labelsize=SMALL, length=2, pad=1.5)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.03), fontsize=SMALL, ncols=1,
              handlelength=2.2, labelspacing=.25, borderaxespad=0)
    for h, e, s in zip(gaps[::4], equal[::4], moved[::4]):
        rows.append(("c", "closest-law KL divergence", "equal spacing", "rate_difference", h, "nats", e))
        rows.append(("c", "closest-law KL divergence", "visit 3 earlier", "rate_difference", h, "nats", s))
    rows.append(("c", "local information I_e", "equal spacing", "", "", "I_e", local_equal))
    rows.append(("c", "local information I_e", "visit 3 earlier", "", "", "I_e", local_moved))


CONSEQUENCES = (
    ("Limits on every estimator and honest set",
     (r"Two rates cannot be resolved better than $\Psi$ allows:",
      r"$\mathcal{R}^{*}\geq\sup_{0\leq h\leq 2W}(h^2/4)\{1-d(h)\}$,",
      r"$P(v\notin C)\leq\alpha+d(v-\omega)$ for every rival rate $v$,",
      r"$d(h)=\{1-e^{-\Psi(h)/4}\}^{1/2}$\enskip(bound on total variation).")),
    ("Criteria for visit times",
     (r"Targeted PPS maximizes the smallest $\Psi(h)$ over",
      r"rivals with $h\geq\pi/2$. Two visits closer than $\pi/(2W)$",
      r"certify $\kappa\geq I_W>0$, where $\kappa=\inf_{0<h\leq 2W}\Psi(h)/h^2$",
      "bounds the error of a least-squares estimator.")),
    ("Tolerance to non-constant rotation",
     (r"If every axis may deviate by up to $\eta$ from constant",
      "rotation, two rates can give the same distributions",
      r"exactly when $\eta\geq\Lambda(h)/4$; $\Lambda(h)$ is the length of the",
      r"shortest arc covering the offsets $ht_k$ modulo $\pi$.")),
)


def panel_c(fig, cv, rows, top):
    """Model and design, the separation function, and the three results that follow from it."""
    heading(cv, X0, top - 3.0, "c",
            "Phase-profiled separation (PPS): how well a schedule distinguishes two rotation rates")
    height = 37.2
    weights = model_box(fig, cv, rows, top, height)
    separation_box(fig, cv, rows, top, height, weights)
    arrow(cv, (LEFTS[0] + COL + .6, top + height / 2), (LEFTS[1] - .6, top + height / 2), scale=5.5)

    # Three consequences, each placed above the result panel that illustrates it.
    box_top, box_height = top + height + 3.7, 18.4
    bus = top + height + 1.2
    centre = (LEFTS[1] + RIGHT) / 2
    cv.plot([centre, centre], [top + height + .3, bus], color=fs.SLATE, lw=.9, solid_capstyle="butt")
    cv.plot([LEFTS[0] + COL / 2, LEFTS[2] + COL / 2], [bus, bus], color=fs.SLATE, lw=.9)
    for left, (title, body) in zip(LEFTS, CONSEQUENCES):
        arrow(cv, (left + COL / 2, bus), (left + COL / 2, box_top - .3), scale=5.0)
        box(cv, left, box_top, COL, box_height, radius=1.1)
        text(cv, left + 1.9, box_top + 3.1, title, size=BASE, fontweight="bold")
        lines(cv, left + 1.9, box_top + 7.6, body, pitch=3.05)
        arrow(cv, (left + 2.2, box_top + box_height + .4), (left + 2.2, box_top + box_height + 4.2), scale=5.0)
    return box_top + box_height


# ---------------------------------------------------------------- row 3: the results
def panel_d(fig, cv, rows, top):
    """Cells per visit needed to exclude a rival under two three-visit schedules."""
    left = LEFTS[0]
    heading(cv, left, top, "d", "Cells required to exclude a rival rate",
            "Theoretical lower bound; three visits, no exact alias")
    counts = {r["schedule"]: int(r["cells_per_visit"]) for r in table("rival-power/oracle-counts.csv")
              if float(r["target_power"]) == .8}
    local = {r["schedule"]: float(r["effective_information"]) for r in table("source-data/figure-2-summary.csv")}
    entries = (("Near-aliased", r"$t=(0,1,1.01)$", "Near alias", fs.VERMILLION, "^", 5.4),
               ("Nonuniform", r"$t=(0,0.29,0.73)$", "Nonuniform", fs.BLUE, "o", 5.0))
    ax = fs.place(fig, left + 22.6, top + 6.4, COL - 22.6 - 2.0, 15.9)
    for i, (label, times, name, color, marker, size) in enumerate(entries):
        ax.plot(counts[name], i, marker, ms=size, color=color, mec="white", mew=.7, zorder=3)
        ax.text(counts[name] * 2.1, i, f"{counts[name]:,}", va="center", ha="left", fontsize=SMALL)
        for line, string in enumerate((label, times, rf"$I_e={local[name]:.1f}$")):
            ax.annotate(string, xy=(0, i), xycoords=("axes fraction", "data"), xytext=(-3.2, 4.7 - 6.9 * line),
                        textcoords="offset points", ha="right", va="baseline", fontsize=SMALL,
                        annotation_clip=False)
        rows.append(("d", "cells per visit for 80% exclusion at the 5% level", name, "I_e at 8,000 cells per visit",
                     local[name], "cells", counts[name]))
    ratio = counts["Near alias"] / counts["Nonuniform"]
    ax.annotate("", xy=(counts["Near alias"], .60), xytext=(counts["Nonuniform"], .60),
                arrowprops=dict(arrowstyle="<|-|>", color=fs.MUTED, lw=.6, mutation_scale=4.5, shrinkA=0, shrinkB=0))
    ax.text(np.sqrt(counts["Near alias"] * counts["Nonuniform"]), .50,
            rf"$\approx${round(ratio, -3):,.0f}-fold", ha="center", va="bottom", fontsize=SMALL)
    ax.set(xscale="log", xlim=(30, 1.2e9), ylim=(1.52, -.52), yticks=range(2), xticks=(1e2, 1e4, 1e6, 1e8))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=SMALL)
    ax.minorticks_off()
    ax.set_xlabel("Cells per visit (lower bound)", fontsize=SMALL)
    ax.xaxis.set_label_coords(.5, -.29)


def panel_e(fig, cv, rows, top):
    """Large rate errors in the four-visit benchmark for every design rule."""
    left = LEFTS[1]
    heading(cv, left, top, "e", "Large rate errors by design rule", "Simulation; four visits, 1,600 cells each")
    performance = {r["rule"]: r for r in table("schedule-benchmark/results/performance.csv")
                   if float(r["damping"]) == DAMPING and int(r["cells_per_visit"]) == CELLS}
    # (label, ((rule, colour, marker, filled, vertical offset), ...), note after the value)
    entries = (("Equal spacing", (("Equal visits", fs.SLATE, "o", True, 0),), ""),
               ("Local Fisher information", (("Local information", fs.VERMILLION, "o", True, 0),), ""),
               ("Unweighted window", (("Classical window", fs.PURPLE, "D", True, -.14),
                                      ("Classical mirror", fs.GREEN, "D", False, .14)), ""),
               (r"Global $\kappa$", (("Global kappa", fs.ORANGE, "o", True, 0),), ""),
               ("Targeted PPS", (("PPS", fs.BLUE, "o", True, 0),), " (= weighted window)"))
    assert performance["PPS"]["remote_errors"] == performance["Weighted window"]["remote_errors"]
    ax = fs.place(fig, left + 28.0, top + 6.4, COL - 28.0 - 1.4, 15.9)
    ax.plot([25, 25], [-1.15, .45], color=fs.SLATE, lw=.8, ls=(0, (1.2, 1.5)), zorder=1)
    ax.text(24.0, -.80, "lower bound, 25%", fontsize=SMALL, ha="right", va="center")
    for i, (label, rules, note) in enumerate(entries):
        values = []
        for rule, color, marker, filled, offset in rules:
            r = performance[rule]
            value = 100 * float(r["remote_rate"])
            y = i + offset
            ax.plot([0, value], [y, y], color=color, lw=1.5 if len(rules) == 1 else 1.1, solid_capstyle="butt", zorder=2)
            ax.plot(value, y, marker, ms=3.6 if marker == "o" else 3.0, mfc=color if filled else "white",
                    mec="white" if filled else color, mew=.5 if filled else .9, zorder=3, clip_on=False)
            values.append(value)
            rows.append(("e", "rate errors of at least pi/2", rule, "experiments", int(r["trials"]), "percent", value))
            rows.append(("e", "95% Wilson interval, lower end", rule, "experiments", int(r["trials"]), "percent",
                         100 * float(r["wilson_low"])))
            rows.append(("e", "95% Wilson interval, upper end", rule, "experiments", int(r["trials"]), "percent",
                         100 * float(r["wilson_high"])))
        ax.text(max(values) + 2.3, i, " and ".join(f"{v:.2f}%" for v in values) + note,
                va="center", ha="left", fontsize=SMALL)
    ax.set(xlim=(0, 40), ylim=(len(entries) - .5, -1.15), yticks=range(len(entries)), xticks=(0, 10, 20, 30))
    ax.set_yticklabels([e[0] for e in entries], fontsize=SMALL)
    ax.spines["left"].set_position(("outward", 3.0))
    ax.spines["left"].set_bounds(len(entries) - .5, -.5)
    ax.spines["bottom"].set_bounds(0, 40)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", labelsize=SMALL)
    ax.yaxis.get_major_ticks()[-1].label1.set_fontweight("bold")       # the rule proposed in this paper
    ax.set_xlabel(r"Experiments with rate error $\geq\pi/2$ (%)", fontsize=SMALL, ha="right")
    ax.xaxis.set_label_coords(1.04, -.29)


def panel_f(fig, cv, rows, top):
    """RPE1 replays: exclusion of a rival against the tolerance required by the reference slope."""
    left = LEFTS[2]
    heading(cv, left, top, "f", "Rival exclusion in RPE1 cells", "Live-imaging tracks re-sampled at three visits")
    radius = {(r["cohort"], r["group"], int(r["origin_frame"])): float(r["radius_reference_deg"])
              for r in table("source-data/rpe1-candidate-margins.csv")}
    groups = {"A": [], "B": [], "transfer": []}
    for r in table("rpe1-windows/results/window-replay.csv"):
        if r["schedule"] == "shifted":
            key = ("test_split", r["reference_half"], int(r["start_frame"]))
            groups[r["reference_half"]].append((radius[key], 100 * int(r["keep_exclude_plus"]) / int(r["trials"])))
    for r in table("rpe1-transfer/results/schedule-transfer.csv"):
        if r["schedule"] == "shifted":
            key = ("training_transfer", r["filename_prefix"], int(r["start_frame"]))
            groups["transfer"].append(
                (radius[key], 100 * int(r["reference_kept_positive_alias_excluded"]) / int(r["trials"])))
    ax = fs.place(fig, left + 12.6, top + 6.4, COL - 12.6 - 1.0, 15.9)
    ax.plot([THRESHOLD, THRESHOLD], [0, 100], color=fs.INK, lw=.8, ls=(0, (1.2, 1.5)), zorder=1)
    # (marker, face, edge, edge width, size, order, label): shapes as in Fig. 5c, open marks for cohort 2
    styles = {"transfer": ("^", "none", fs.SLATE, .6, 2.9, 2, "Cohort 2"),
              "B": ("s", fs.FAINT, fs.SLATE, .5, 2.4, 3, "Cohort 1, reference B"),
              "A": ("o", fs.SLATE, "white", .3, 2.7, 4, "Cohort 1, reference A")}
    handles = {}
    for name, (marker, face, edge, width, size, order, label) in styles.items():
        x, y = np.array(groups[name]).T
        ax.plot(x, y, marker, ms=size, mfc=face, mec=edge, mew=width, ls="none", clip_on=False, zorder=order)
        handles[name] = Line2D([], [], marker=marker, ms=size + .4, mfc=face, mec=edge, mew=width, ls="none", label=label)
        for a, b in groups[name]:
            rows.append(("f", "reference retained and upper rival excluded", label,
                         "tolerance_required_by_reference_deg", a, "percent", b))
    ax.set(xlim=(0, 18.2), ylim=(-6, 106), xticks=(0, 5, 10, 15), yticks=(0, 50, 100))
    ax.spines["left"].set_bounds(0, 100)
    ax.tick_params(labelsize=SMALL)
    ax.set_xlabel("Tolerance required by the reference slope (degrees)", fontsize=SMALL, ha="right")
    ax.xaxis.set_label_coords(1.02, -.29)
    ax.set_ylabel("Reference retained,\nrival excluded (%)", fontsize=SMALL, linespacing=1.25)
    ax.text(THRESHOLD + .45, 106, "overlap threshold, 6.25°", fontsize=SMALL, va="top", ha="left")
    ax.legend(handles=[handles[k] for k in ("A", "B", "transfer")], loc="upper right", bbox_to_anchor=(1.02, .845),
              fontsize=SMALL, handletextpad=.2, labelspacing=.12, borderaxespad=0)


def main(output):
    fs.apply_latex()
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set(xlim=(0, W), ylim=(H, 0))
    cv.axis("off")
    rows = []
    panel_a(cv)
    panel_b(cv)
    bottom = panel_c(fig, cv, rows, 57.8)
    row_tag(cv, 1.0, 48.4, "Problem")
    row_tag(cv, 51.2, bottom + .7, "Theory")
    row_tag(cv, bottom + 3.3, H - 1.0, "Results")
    for panel in (panel_d, panel_e, panel_f):
        panel(fig, cv, rows, bottom + 7.4)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "source-data").mkdir(parents=True, exist_ok=True)
    fs.save(fig, output / "figures" / "main-01-overview.pdf",
            "Snapshot aliasing, phase-profiled separation and main results")
    plt.close(fig)
    with (output / "source-data" / "figure-1-overview.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("panel", "quantity", "series", "x_name", "x", "y_units", "y"))
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PAPER)
    main(parser.parse_args().output_dir)
