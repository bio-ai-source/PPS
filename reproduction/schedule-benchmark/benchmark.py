"""Select four-visit schedules from one feasible set, then test them on fresh draws."""
import argparse
import csv
import gzip
import os
from pathlib import Path

# Small repeated complex matrix products are faster with one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import sys

import matplotlib
matplotlib.use("pgf")  # figure text is typeset by XeLaTeX (figstyle.apply_latex)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle as fs

SEED = 706139
EPSILON = .18
DESIGN_DAMPING = .9
REMOTE = np.pi / 2
LIMIT = 2 * np.pi
GRID_SIZE = 1025
REPS = 5000
BUDGETS = (400, 1600, 6400)
DAMPINGS = (.35, .9, 1.6)
RULES = ("Equal visits", "Local information", "Classical window",
         "Classical mirror", "Weighted window", "Global kappa", "PPS")
# Figure style by rule: colour, line pattern, marker and whether the marker is filled.
# A schedule keeps the colour and line pattern that it has in Fig. 4a and b.
STYLES = {"Equal visits": (fs.SLATE, (0, (4, 2)), "s", True),
          "Local information": (fs.VERMILLION, (0, (1.2, 1.5)), "v", True),
          "Classical window": (fs.PURPLE, "-", "D", True),
          "Classical mirror": (fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "D", False),
          "Weighted window": (fs.BLUE, "-", "o", True),
          "Global kappa": (fs.ORANGE, (0, (3, 1.4)), "^", True),
          "PPS": (fs.BLUE, "-", "o", True)}
LABELS = {"Equal visits": "Equal spacing", "Local information": "Local Fisher information",
          "Classical window": "Unweighted window, earlier optimum (visit 2 moved to 1/6)",
          "Classical mirror": "Unweighted window, reflected optimum (visit 3 moved to 5/6)",
          "Weighted window": "Weighted window", "PPS": "targeted PPS (visit 3 moved to 1/2)",
          "Global kappa": r"Global $\kappa$"}


def save_rows(path, records):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def peak_window(times, weights):
    """Maximum normalized window on a closed remote-gap interval.

    Use a dense search followed by scalar refinement at each grid-local peak.
    The two endpoints are candidates. This is a numerical design search.
    """
    normalized = weights / weights.sum()
    gaps = np.linspace(REMOTE, 2 * LIMIT, 2049)
    window = np.abs(np.exp(2j * gaps[:, None] * times) @ normalized)
    interior = np.where((window[1:-1] >= window[:-2]) &
                        (window[1:-1] > window[2:]))[0] + 1
    peaks = [(window[0], gaps[0]), (window[-1], gaps[-1])]
    for index in interior:
        def loss(gap):
            return -abs(np.dot(np.exp(2j * gap * times), normalized))
        opt = minimize_scalar(loss, bounds=(gaps[index - 1], gaps[index + 1]),
                              method="bounded", options={"xatol": 1e-13})
        peaks.append((-opt.fun, opt.x))
    return max(peaks)


def kappa_score(times, q):
    """Numerical minimum of Psi(h)/h² on the full gap interval, including zero."""
    gap = times[:, None] - times[None, :]
    i, j = np.triu_indices(len(times), k=1)
    differences = gap[i, j]
    pair_weights = q[i] * q[j] * differences**2

    def value(h):
        h = np.asarray(h)
        numerator = 2 * (np.sinc(h[..., None] * differences / np.pi)**2 @ pair_weights)
        modulus = np.abs(np.exp(2j * h[..., None] * times) @ q)
        return numerator / (q.sum() + modulus)

    grid = np.linspace(0, 2 * LIMIT, 2049)
    scores = value(grid)
    ix = np.flatnonzero((scores[1:-1] < scores[:-2]) & (scores[1:-1] <= scores[2:])) + 1
    minima = [scores[0], scores[-1]]
    for k in ix:
        result = minimize_scalar(value, bounds=(grid[k-1], grid[k+1]), method="bounded",
                                 options={"xatol": 1e-13})
        minima.append(result.fun)
    return min(minima)


def choose():
    candidates = []
    reference_n = 1600
    for first in range(2, 21):
        for second in range(first + 2, 23):
            times = np.array([0, first, second, 24]) / 24
            radii = EPSILON * np.exp(-2 * DESIGN_DAMPING * times)
            q = 4 * reference_n * radii**2 / (1 - radii**2)
            mean_time = np.average(times, weights=q)
            classical, _ = peak_window(times, np.ones(4))
            weighted, gap = peak_window(times, q)
            candidates.append(dict(first_tick=first, second_tick=second,
                local_information=(q * (times - mean_time)**2).sum(),
                classical_score=1 - classical, weighted_score=1 - weighted,
                kappa=kappa_score(times, q), min_remote_KL=q.sum() * max(0., 1 - weighted) / 4,
                worst_gap=gap))
    # Use one tie-breaking rule for all criteria. Reflection ties can occur
    # exactly for the classical window.
    columns = ("local_information", "classical_score", "weighted_score", "kappa", "min_remote_KL")
    selected = [next(r for r in candidates if (r["first_tick"], r["second_tick"]) == (8, 16))]
    for col in columns:
        best = max(r[col] for r in candidates)
        selected.append(next(r for r in candidates if np.isclose(r[col], best, rtol=1e-11, atol=1e-12)))
    # The two classical maxima are reflections. Retain the other optimum
    # explicitly: damping breaks reflection symmetry in observed errors.
    first, second = selected[2]["first_tick"], selected[2]["second_tick"]
    mirror = next(row for row in candidates if
                  (row["first_tick"], row["second_tick"]) == (24 - second, 24 - first))
    assert np.isclose(mirror["classical_score"], selected[2]["classical_score"])
    selected.insert(3, mirror)
    return candidates, dict(zip(RULES, selected, strict=True))


def rates_from_likelihood(observed, times):
    """Maximize the fixed-envelope Gaussian likelihood after phase profiling."""
    rates = np.linspace(-LIMIT, LIMIT, GRID_SIZE)
    spacing = rates[1] - rates[0]
    radii = EPSILON * np.exp(-2 * DESIGN_DAMPING * times)
    kernel = np.exp(-2j * times[:, None] * rates) * (radii / (1 - radii**2))[:, None]
    output = []
    for start in range(0, len(observed), 150):
        scores = np.abs(observed[start:start + 150] @ kernel)
        maxima = scores.max(axis=1)
        ix = (scores >= maxima[:, None] - (1e-12 * maxima)[:, None]).argmax(axis=1)
        estimate = rates[ix]
        interior = (ix > 0) & (ix < GRID_SIZE - 1)
        rows = np.flatnonzero(interior)
        cross = ix[rows]
        if len(rows):
            left = scores[rows, cross - 1]
            center = scores[rows, cross]
            right = scores[rows, cross + 1]
            offset = (left - right) / (2 * (left + right - 2 * center))
            estimate[rows] += np.clip(offset, -.5, .5) * spacing
        output.extend(estimate)
    return np.array(output)


def wilson(hits, count):
    p, z = hits / count, norm.ppf(.975)
    denom = 1 + z**2 / count
    middle = (p + z**2 / (2 * count)) / denom
    radius = z / denom * np.sqrt(p * (1 - p) / count + z**2 / (4 * count**2))
    return middle - radius, middle + radius


def evaluate(selections, output):
    aggregate, contrasts = [], []
    with gzip.open(output / "trials.csv.gz", "wt", newline="") as stream:
        trials = csv.writer(stream)
        trials.writerow(("damping", "cells_per_visit", "replicate", "truth", *RULES))
        seeds = np.random.SeedSequence(SEED).spawn(len(DAMPINGS) * len(BUDGETS))
        for setting, (damping, n) in enumerate((d, n) for d in DAMPINGS for n in BUDGETS):
            rng = np.random.default_rng(seeds[setting])
            truth = rng.uniform(-LIMIT, LIMIT, REPS)
            phase = rng.uniform(0, np.pi, REPS)
            # Common random numbers: independent Bartlett scatter at four ordered
            # visits, shared across design rules within the same replicate.
            u = np.sqrt(rng.chisquare(n, size=(REPS, 4)))
            v = rng.standard_normal((REPS, 4))
            w = rng.chisquare(n - 1, size=(REPS, 4))
            fitted, failed = {}, {}
            for rule, row in selections.items():
                times = np.array([0, row["first_tick"], row["second_tick"], 24]) / 24
                r = EPSILON * np.exp(-2 * damping * times)
                anisotropy = (((1 + r) * u**2 - (1 - r) * (v**2 + w)) / 2
                              + 1j * np.sqrt(1 - r**2) * u * v) / n
                z = anisotropy * np.exp(2j * (phase[:, None] + truth[:, None] * times))
                fitted[rule] = rates_from_likelihood(z, times)
                error = fitted[rule] - truth
                failed[rule] = (np.abs(error) >= REMOTE).astype(float)
                hits = int(failed[rule].sum())
                lo, hi = wilson(hits, REPS)
                aggregate.append(dict(damping=damping, cells_per_visit=n, rule=rule,
                    trials=REPS, remote_errors=hits, remote_rate=hits / REPS,
                    wilson_low=lo, wilson_high=hi, mse=np.mean(error**2),
                    mse_mcse=np.std(error**2, ddof=1) / np.sqrt(REPS),
                    median_abs_error=np.median(np.abs(error))))
            for rule in RULES[:-1]:
                diff = failed["PPS"] - failed[rule]
                se = np.std(diff, ddof=1) / np.sqrt(REPS)
                # Discordances retain the joint event information for paired comparisons.
                n10 = int(np.sum((failed["PPS"] == 1) & (failed[rule] == 0)))
                n01 = int(np.sum((failed["PPS"] == 0) & (failed[rule] == 1)))
                contrasts.append(dict(damping=damping, cells_per_visit=n,
                    comparator=rule, difference_pps_minus_comparator=np.mean(diff),
                    paired_mcse=se, only_pps_failed=n10, only_comparator_failed=n01))
            for i in range(REPS):
                trials.writerow((damping, n, i, truth[i], *(fitted[rule][i] for rule in RULES)))
    save_rows(output / "performance.csv", aggregate)
    save_rows(output / "paired-comparisons.csv", contrasts)
    return aggregate


def draw_panels(axes, aggregate, selections):
    """Draw the large-error frequencies on one axes per true damping; return the legend handles."""
    x = np.arange(len(BUDGETS))
    # Co-display rules whenever the *selected schedules* coincide. Both tied
    # optima of the classical window are drawn.
    distinct, grouped = {}, {}
    for rule, row in selections.items():
        ticks = (row["first_tick"], row["second_tick"])
        distinct[ticks] = rule
        grouped.setdefault(ticks, []).append(LABELS.get(rule, rule))
    centre = (len(distinct) - 1) / 2
    handles = []
    for a, damping in zip(axes, DAMPINGS):
        # Uniform-rate lower bound for the equally spaced schedule (Supplementary Note 3).
        a.axhline(25, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=1)
        for j, (ticks, rule) in enumerate(distinct.items()):
            selected = [r for r in aggregate if r["damping"] == damping and r["rule"] == rule]
            y = np.array([r["remote_rate"] for r in selected]) * 100
            lo = np.array([r["wilson_low"] for r in selected]) * 100
            hi = np.array([r["wilson_high"] for r in selected]) * 100
            color, pattern, marker, filled = STYLES[rule]
            position = x + .055 * (j - centre)
            a.errorbar(position, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], ls="none",
                       color=color, elinewidth=.7, capsize=1.6, capthick=.7, zorder=3)
            a.plot(position, y, ls=pattern, marker=marker, ms=3.9 if filled else 3.4, lw=1.2, color=color,
                   mfc=color if filled else "white", mec=color if not filled else "white",
                   mew=.9 if not filled else .5, zorder=4, clip_on=False)
            if damping == DAMPINGS[0]:
                label = " and ".join(grouped[ticks])
                handles.append(Line2D([], [], ls=pattern, marker=marker, ms=3.9 if filled else 3.4, lw=1.2, color=color,
                                      mfc=color if filled else "white", mec=color if not filled else "white",
                                      mew=.9 if not filled else .5, label=label[0].upper() + label[1:]))
        a.set_title(f"Relaxation {damping:.2f}" + (" (planning value)" if damping == DESIGN_DAMPING else ""),
                    loc="left", fontsize=fs.BASE_SIZE, pad=3)
        a.set_xticks(x, [f"{n:,}" for n in BUDGETS])
        a.set_xlim(-.35, len(BUDGETS) - .65)
        a.set_ylim(-2, 75)
        a.set_yticks([0, 25, 50, 75])
        a.set_xlabel("Cells per visit")
    handles.append(Line2D([], [], color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)),
                          label="Lower bound for equal spacing (25%)"))
    return handles


def draw(aggregate, selections, target):
    fs.apply_latex()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 72 * fs.MM))
    axes = [fs.place(fig, 13.0 + 57.0 * i, 9.0, 50.0, 34.0) for i in range(3)]
    handles = draw_panels(axes, aggregate, selections)
    axes[0].set_ylabel(r"Rate errors $\geq\pi/2$ (%)")
    for a in axes[1:]:
        a.set_yticklabels([])
    fs.panel(axes[0], "c", "Observed large errors", dx=-30, dy=17)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005), ncols=2, columnspacing=2.0)
    fs.save(fig, target, "Whole-domain rate recovery by four-visit design")
    plt.close(fig)


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def redraw(output):
    """Draw the figure from the saved performance and schedule tables."""
    numeric = ("remote_rate", "wilson_low", "wilson_high")
    aggregate = [dict(damping=float(r["damping"]), cells_per_visit=int(r["cells_per_visit"]),
                      rule=r["rule"], **{k: float(r[k]) for k in numeric})
                 for r in load_rows(output / "performance.csv")]
    selections = {r["rule"]: dict(first_tick=int(r["first_tick"]), second_tick=int(r["second_tick"]))
                  for r in load_rows(output / "selected-schedules.csv")}
    if tuple(selections) != RULES:
        raise ValueError("The saved schedule table does not list the expected rules.")
    draw(aggregate, selections, output / "schedule-comparison.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--plot-only", action="store_true",
                    help="Draw the figure from the tables already in the output directory")
    args = ap.parse_args()
    if args.plot_only:
        redraw(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    candidates, selections = choose()
    save_rows(args.output / "candidate-scores.csv", candidates)
    save_rows(args.output / "selected-schedules.csv", [dict(rule=k, **v) for k, v in selections.items()])
    aggregate = evaluate(selections, args.output)
    draw(aggregate, selections, args.output / "schedule-comparison.pdf")
    print(f"{len(candidates)} candidate schedules; {len(aggregate)} evaluated rule/setting combinations.")
    for rule, row in selections.items():
        print(rule, row["first_tick"], row["second_tick"])
    for row in aggregate:
        if row["damping"] == DESIGN_DAMPING and row["cells_per_visit"] == 1600:
            print(row)


if __name__ == "__main__":
    main()
