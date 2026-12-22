"""Calibrated profile-likelihood sets in the four-visit benchmark (Supplementary Note 4).

Same experiments as schedule-benchmark/benchmark.py at true and planning damping 0.9 and
1,600 cells per visit (seed 706139, setting 4: identical truth, phase and Bartlett draws),
the seven selected schedules, rates uniform on [-2pi, 2pi], known radial parameters.

For each schedule we record
  * coverage of the PLR set at the true rate (statistic refined as in common.py),
  * large errors (>= pi/2) of the PLR point estimate (lattice argmax of |X| on the domain),
    to be compared with the four-visit benchmark counts,
  * how often the set is localized: it excludes every rate at least pi/2 from the truth,
  * median number of components and total length of the set.
The set on the rate grid uses the lattice-only statistic with its own critical value,
so both statistics are exactly calibrated under their specified null distributions.

    python benchmark_sets.py     # about 10 minutes with 2 processes
"""
import argparse
import gzip
import csv
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import maximum_filter1d

import common as cm

SEED, REPS, N, EPS, DAMPING = 706139, 5000, 1600, 0.18, 0.9
LIMIT = 2 * np.pi
HALF = 2048
U = np.linspace(-3 * LIMIT, 3 * LIMIT, 3 * HALF + 1)                # 6,145 points, spacing pi/512
D = np.linspace(-2 * LIMIT, 2 * LIMIT, 2 * HALF + 1)                 # |d| <= 2W = 4pi, same spacing
GRID = slice(HALF, 2 * HALF + 1)                                     # U restricted to [-2pi, 2pi]
assert np.isclose(U[1] - U[0], D[1] - D[0]) and np.isclose(U[GRID][0], -LIMIT) and np.isclose(U[GRID][-1], LIMIT)
NULL_DRAWS = 100_000
RULES = ("Equal visits", "Local information", "Classical window", "Classical mirror",
         "Weighted window", "Global kappa", "PPS")


def benchmark_draws():
    seeds = np.random.SeedSequence(SEED).spawn(9)
    rng = np.random.default_rng(seeds[4])           # damping 0.9, 1,600 cells per visit
    truth = rng.uniform(-LIMIT, LIMIT, REPS)
    phase = rng.uniform(0, np.pi, REPS)
    u = np.sqrt(rng.chisquare(N, size=(REPS, 4)))
    v = rng.standard_normal((REPS, 4))
    w = rng.chisquare(N - 1, size=(REPS, 4))
    return truth, phase, u, v, w


def lattice_statistic(wk, t):
    """2 [max over the D lattice of |X(d)| - |X(0)|], no refinement."""
    F = np.abs(wk @ np.exp(-2j * np.outer(t, D)))
    return 2 * (F.max(axis=1) - np.abs(wk.sum(axis=1)))


def job(item):
    rule, ticks = item
    t = np.array([0, *ticks, 24]) / 24
    r = EPS * np.exp(-2 * DAMPING * t)
    c = N * r / (1 - r * r)
    rng = np.random.default_rng(np.random.SeedSequence([20261205, *ticks]))
    z0, _ = cm.eigenbasis_moments(r, [N] * 4, rng, NULL_DRAWS)
    critical_ref = cm.upper_quantile(2 * (cm.profile_max(c * z0, t, lattice=D) - np.abs((c * z0).sum(axis=1))))
    critical_lat = cm.upper_quantile(np.concatenate(
        [lattice_statistic(c * z0[i:i + 5000], t) for i in range(0, NULL_DRAWS, 5000)]))
    truth, phase, u, v, w = benchmark_draws()
    z_tilde = (((1 + r) * u**2 - (1 - r) * (v**2 + w)) / 2 + 1j * np.sqrt(1 - r**2) * u * v) / N
    z = z_tilde * np.exp(2j * (phase[:, None] + truth[:, None] * t))
    # coverage at each trial's own true rate (refined statistic, rate-relative lattice)
    wk = c * z * np.exp(-2j * truth[:, None] * t[None, :])
    covered = 2 * (cm.profile_max(wk, t, lattice=D) - np.abs(wk.sum(axis=1))) <= critical_ref
    E = np.exp(-2j * np.outer(t, U))
    grid = U[GRID]
    localized = np.empty(REPS, dtype=bool)
    large = np.empty(REPS, dtype=bool)
    components = np.empty(REPS, dtype=int)
    length = np.empty(REPS)
    step = U[1] - U[0]
    for start in range(0, REPS, 250):
        F = np.abs((c * z[start:start + 250]) @ E)
        M = maximum_filter1d(F, size=2 * HALF + 1, axis=1, mode="nearest")[:, GRID]
        T = 2 * (M - F[:, GRID])
        inside = T <= critical_lat
        estimate = grid[np.argmax(F[:, GRID], axis=1)]
        tr = truth[start:start + 250]
        far = np.abs(grid[None, :] - tr[:, None]) >= np.pi / 2
        localized[start:start + 250] = ~np.any(inside & far, axis=1)
        large[start:start + 250] = np.abs(estimate - tr) >= np.pi / 2
        components[start:start + 250] = inside[:, 0] + np.sum(inside[:, 1:] & ~inside[:, :-1], axis=1)
        length[start:start + 250] = inside.sum(axis=1) * step
    lo, hi = cm.wilson(int(covered.sum()), REPS)
    return dict(rule=rule, first_tick=ticks[0], second_tick=ticks[1], trials=REPS,
                critical_refined=critical_ref, critical_lattice=critical_lat,
                coverage=covered.mean(), coverage_low=lo, coverage_high=hi,
                point_large_errors=int(large.sum()), localized=int(localized.sum()),
                localized_rate=localized.mean(), median_components=float(np.median(components)),
                median_length=float(np.median(length)), mean_length=float(length.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    schedules = cm.read_rows(cm.PAPER / "schedule-benchmark" / "results" / "selected-schedules.csv")
    items = [(r["rule"], (int(r["first_tick"]), int(r["second_tick"]))) for r in schedules]
    with Pool(args.processes) as pool:
        rows = pool.map(job, items)
    archived = {r["rule"]: int(r["remote_errors"]) for r in cm.read_rows(
        cm.PAPER / "schedule-benchmark" / "results" / "performance.csv")
        if float(r["damping"]) == DAMPING and int(r["cells_per_visit"]) == N}
    for row in rows:
        row["benchmark_large_errors"] = archived[row["rule"]]
    cm.write_rows(cm.RESULTS / "benchmark-sets.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
