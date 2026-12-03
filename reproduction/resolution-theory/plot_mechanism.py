"""Compute and draw the Gaussian timing and tolerance comparison (Fig. 4a and b).

Running the script recomputes the curves, checks the closed forms against direct
phase profiles, writes mechanism-curves.csv and draws the two panels on their own
(mechanism.pdf). The complete Fig. 4 is assembled by plot_figure4.py in the paper
directory, which calls draw() below with the archived table. All text is typeset by
XeLaTeX through the pgf backend (figstyle.apply_latex).
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import figstyle as fs

# Four-visit benchmark, in 24ths of the observation horizon.
# Each entry gives label, interior ticks, moved visit (zero based), colour, line pattern
# and the name used in the figure legend.
DESIGNS = [
    ("Equal spacing", (8, 16), None, fs.SLATE, (0, (4, 2)), "Equal spacing"),
    ("Visit 2 to 1/6", (4, 16), 1, fs.PURPLE, "-", "Visit 2 moved to 1/6"),
    ("Visit 3 to 1/2", (8, 12), 2, fs.BLUE, "-", "Visit 3 moved to 1/2"),
    ("Visit 3 to 5/6", (8, 20), 2, fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "Visit 3 moved to 5/6"),
]
CELLS = 1600
EPSILON = 0.18
DAMPING = 0.9


def geometry(ticks):
    times = np.array([0, *ticks, 24], dtype=float) / 24
    radius = EPSILON * np.exp(-2 * DAMPING * times)
    return times, 4 * CELLS * radius**2 / (1 - radius**2)


def fixed_kl(gap_over_pi, times, weights):
    """Phase-profiled KL in nats, using the nonnegative pairwise form."""
    phases = np.pi * np.asarray(gap_over_pi)[..., None] * times
    i, j = np.triu_indices(times.size, 1)
    numerator = np.sum(weights[i] * weights[j] * np.sin(phases[..., i] - phases[..., j])**2, axis=-1)
    resultant = np.abs(np.sum(weights * np.exp(2j * phases), axis=-1))
    return numerator / (weights.sum() + resultant)


def worst_gap(times, weights):
    """Compare refined local minima and both endpoints of the remote band."""
    grid = np.linspace(0.5, 4, 4097)
    values = fixed_kl(grid, times, weights)
    candidates = [grid[0], grid[-1], 3.0]
    for k in np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] < values[2:])) + 1:
        opt = minimize_scalar(fixed_kl, args=(times, weights),
                              bounds=(grid[k - 1], grid[k + 1]), method="bounded",
                              options={"xatol": 1.e-14})
        candidates.append(float(opt.x))
    # At exactly h=3 pi the derivative vanishes for these four designs.
    # Map a numerically coincident stationary point onto its exact abscissa.
    return min((3.0 if abs(x - 3.0) < 1.e-7 else x for x in candidates),
               key=lambda x: fixed_kl(x, times, weights))


def tolerant_kl(eta_degrees, moved_weight, anchor_weight):
    """Two-family profile for two phase groups a quarter-turn apart at h=3 pi."""
    residual = np.maximum(0, np.pi / 2 - 4 * np.deg2rad(eta_degrees))
    product = anchor_weight * moved_weight
    resultant = np.sqrt((anchor_weight - moved_weight)**2 + 4 * product * np.cos(residual)**2)
    return product * np.sin(residual)**2 / (anchor_weight + moved_weight + resultant)


def direct_tolerant_kl(eta_degrees, times, weights):
    """Independent profile over the relative phase, used to check the closed form."""
    slack = 2 * np.deg2rad(eta_degrees)

    def loss(phase):
        mismatch = (np.asarray(phase)[..., None] + 3 * np.pi * times + np.pi / 2) % np.pi - np.pi / 2
        return np.sum(weights * np.sin(np.maximum(np.abs(mismatch) - slack, 0))**2, axis=-1) / 2

    grid = np.linspace(-np.pi / 2, np.pi / 2, 721)
    values = loss(grid)
    best = float(values.min())
    minima = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] < values[2:])) + 1
    for k in minima:
        opt = minimize_scalar(loss, bounds=(grid[k-1], grid[k+1]), method="bounded")
        best = min(best, opt.fun)
    return best


def curves():
    """Return the plotted rows after checking the closed forms."""
    rows = []
    for label, ticks, moved, *_ in DESIGNS:
        times, weights = geometry(ticks)
        worst = worst_gap(times, weights)
        gaps = np.unique(np.r_[np.linspace(0.5, 4, 351), worst])
        values = fixed_kl(gaps, times, weights)
        if moved is None:
            values[gaps == 3.0] = 0.0
        for gap, value in zip(gaps, values):
            rows.append(("a", label, ticks[0], ticks[1], gap, 0.0, value, int(gap == worst)))
        if moved is None:
            continue
        etas = np.linspace(0, 25, 201)
        moved_weight = weights[moved]
        anchor_weight = weights.sum() - moved_weight
        values = tolerant_kl(etas, moved_weight, anchor_weight)
        np.testing.assert_allclose(values[0], fixed_kl(3, times, weights), atol=1.e-12)
        for eta in (0., 3., 10., 18., 22., 22.5, 24.):
            np.testing.assert_allclose(tolerant_kl(eta, moved_weight, anchor_weight),
                                       direct_tolerant_kl(eta, times, weights), atol=2.e-8)
        for eta, value in zip(etas, values):
            rows.append(("b", label, ticks[0], ticks[1], 3.0, eta, value, ""))
    return rows


HEADER = ("panel", "design", "tick_2_of_24", "tick_3_of_24",
          "h_over_pi", "tolerance_degrees", "closest_KL_nats", "remote_minimum")


def read_curves(path=OUT / "mechanism-curves.csv"):
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Unexpected columns in the mechanism table.")
        return [(r[0], r[1], int(r[2]), int(r[3]), float(r[4]), float(r[5]), float(r[6]), r[7]) for r in reader]


def draw(left, right, rows):
    """Draw panel a (competing rates) and panel b (deviation from constant rotation)."""
    handles = []
    for label, ticks, moved, color, linestyle, legend in DESIGNS:
        part = [r for r in rows if r[0] == "a" and r[1] == label]
        gaps, values = np.array([r[4] for r in part]), np.array([r[6] for r in part])
        line, = left.plot(gaps, values, color=color, ls=linestyle, lw=1.35, label=legend)
        handles.append(line)
        for r in part:
            if str(r[7]) == "1":
                left.plot(r[4], r[6], "D", color=color, mec="white", mew=.6, ms=4.6, clip_on=False, zorder=4)
        part = [r for r in rows if r[0] == "b" and r[1] == label]
        if part:
            right.plot([r[5] for r in part], [r[6] for r in part], color=color, ls=linestyle, lw=1.35)
    for ax in (left, right):
        ax.set_ylim(-1.5, 66)
        ax.set_yticks((0, 20, 40, 60))
    left.axvline(3, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=0)
    right.axvline(22.5, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=0)
    left.set(xlabel=r"Rate difference $h$ (rad per time unit)", ylabel="Closest-law KL (nats)",
             xlim=(0.47, 4.03), xticks=[0.5, 1, 2, 3, 4])
    left.set_xticklabels([r"$\pi/2$", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$"])
    left.annotate("equal-spacing alias", xy=(3, 66), xytext=(0, 1.5), textcoords="offset points",
                  ha="center", va="bottom", fontsize=fs.SMALL_SIZE + .2, annotation_clip=False)
    right.set(xlabel=r"Tolerance per visit, $\eta$ (degrees)", ylabel=r"Closest-law KL at $h=3\pi$ (nats)",
              xlim=(-0.3, 25.3), xticks=[0, 5, 10, 15, 20, 25])
    right.annotate("overlap at 22.5°", xy=(22.5, 64.5), xytext=(-3, 0), textcoords="offset points",
                   ha="right", va="top", fontsize=fs.SMALL_SIZE + .2)
    return handles


def make_figure():
    rows = curves()
    with (OUT / "mechanism-curves.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(rows)
    fs.apply_latex()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 62 * fs.MM))
    left = fs.place(fig, 13.0, 8.0, 74.0, 36.0)
    right = fs.place(fig, 104.0, 8.0, 73.0, 36.0)
    handles = draw(left, right, read_curves())
    fs.panel(left, "a", "Competing rates", dx=-30)
    fs.panel(right, "b", "Departure from constant rotation", dx=-30)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01), ncols=4, columnspacing=1.8)
    fs.save(fig, OUT / "mechanism.pdf", "Timing perturbations and angular tolerance")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
