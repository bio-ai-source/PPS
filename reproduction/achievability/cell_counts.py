"""Cells per visit needed to exclude a rival pi away, by procedure (bounds and achievable).

Schedules (0, 0.29, 0.73) "Nonuniform" and (0, 1, 1.01) "Near alias", equal counts n
at every visit, lambda = 1, epsilon = 0.20, a = 1, truth 3pi/4 at phase 0.23, rival
-pi/4, size 0.05. Exclusion means that the rival is not in the 95% set (for the
tests, that H0: rate = rival is rejected).

  cap      Theorem 2 cap alpha + d(h): a bound (no honest set can do better)
  np       most powerful test between the two closest laws (archived exact counts,
           rival-power/oracle-counts.csv, re-verified here): a bound
  maximin  most powerful rotation-invariant test (Hunt-Stein): the exact maximin power
           for a pre-specified rival, attained by that test
  plr      calibrated profile-likelihood set (rival not pre-specified)
  gated    archived projected Gaussian set with the variance-order gate

Monte Carlo procedures use common random numbers across n: chi-square variates are
obtained by inverting fixed uniforms, so each draw is exact at every n and draws are
coupled monotonically across n. Smallest n meeting each target is found by bisection
on the coupled curve; its uncertainty is assessed by recomputing the crossing on
bootstrap resamples of the alternative draws (critical values held fixed).

    python cell_counts.py      # about 25 minutes with 4 processes
"""
import argparse
import sys
from multiprocessing import Pool

import numpy as np

import common as cm

sys.path.insert(0, str(cm.PAPER))
sys.path.insert(0, str(cm.PAPER / "rival-power"))

SEED = 20261203
SCHEDULES = {"Nonuniform": (0.0, 0.29, 0.73), "Near alias": (0.0, 1.00, 1.01)}
TARGETS = (0.8, 0.9)
NULL_DRAWS = 100_000
ALT_DRAWS = 20_000
GATED_DRAWS = 10_000
BOOTSTRAP = 200
GRIDS = {"Nonuniform": np.unique(np.round(np.geomspace(60, 8000, 15)).astype(int)),
         "Near alias": np.unique(np.round(np.geomspace(1.5e6, 1.2e9, 15)).astype(int))}


def coupled(rng, reps, K=3):
    return rng.uniform(size=(reps, K, 2)), rng.standard_normal((reps, K))


class Procedure:
    """Exclusion probability as a deterministic function of n under fixed random numbers."""

    def __init__(self, name, times, seed_key, null_draws=None, alt_draws=None):
        self.name = name
        self.t = np.asarray(times)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, *seed_key]))
        self.null = coupled(rng, null_draws or NULL_DRAWS)
        self.alt = coupled(rng, alt_draws or (GATED_DRAWS if name == "gated" else ALT_DRAWS))
        self.cache = {}

    def outcomes(self, n):
        """Per-draw indicator of rival exclusion (and of the joint event) at count n."""
        if n in self.cache:
            return self.cache[n]
        counts = [int(n)] * 3
        r = cm.radii(self.t)
        c = cm.weights(self.t, counts)
        z_alt, a_alt = cm.eigenbasis_moments_coupled(r, counts, *self.alt)
        if self.name == "maximin":
            z0, _ = cm.eigenbasis_moments_coupled(r, counts, *self.null)
            critical = cm.upper_quantile(cm.invariant_log_ratio(z0, self.t, c, 0.0, cm.H))
            s1 = cm.invariant_log_ratio(cm.rotate(z_alt, self.t, cm.H, 0.0), self.t, c, 0.0, cm.H)
            excluded = s1 > critical
            joint = excluded
        elif self.name == "plr":
            z0, _ = cm.eigenbasis_moments_coupled(r, counts, *self.null)
            critical = cm.upper_quantile(cm.plr_statistic(z0, self.t, c, 0.0))
            z = cm.rotate(z_alt, self.t, cm.TRUTH, cm.PHASE)
            excluded = cm.plr_statistic(z, self.t, c, cm.RIVAL) > critical
            joint = excluded & (cm.plr_statistic(z, self.t, c, cm.TRUTH) <= critical)
        elif self.name == "gated":
            import pps
            z = cm.rotate(z_alt, self.t, cm.TRUTH, cm.PHASE)
            M = np.empty(z.shape + (2, 2))
            M[..., 0, 0] = a_alt + z.real
            M[..., 1, 1] = a_alt - z.real
            M[..., 0, 1] = M[..., 1, 0] = z.imag
            excluded = np.empty(len(z), dtype=bool)
            joint = np.empty(len(z), dtype=bool)
            for e in range(len(z)):
                accepted = pps.gaussian_rate_set(self.t, counts, M[e], cm.DOMAIN, alpha=cm.ALPHA, ordered=True)
                rival_in = any(lo <= cm.RIVAL <= hi for lo, hi in accepted)
                truth_in = any(lo <= cm.TRUTH <= hi for lo, hi in accepted)
                excluded[e] = not rival_in
                joint[e] = truth_in and not rival_in
            critical = np.nan
        else:
            raise ValueError(self.name)
        self.cache[n] = (excluded, joint, critical)
        return self.cache[n]


def crossing(proc, target, grid, which=0):
    """Smallest n with mean outcome >= target on the coupled curve (bisection)."""
    def value(n):
        return proc.outcomes(int(n))[which].mean()
    values = [value(n) for n in grid]
    above = [n for n, v in zip(grid, values) if v >= target]
    if not above:
        return np.nan
    high = int(min(above))
    lower = [int(n) for n in grid if n < high]
    low = max(lower) if lower else max(1, high // 2)
    if value(low) >= target:
        return low
    while high - low > max(1, int(0.003 * high)):
        middle = (low + high) // 2
        if value(middle) >= target:
            high = middle
        else:
            low = middle
    return high


def bootstrap_crossings(proc, target, which, rng, replicates=BOOTSTRAP):
    """Crossing recomputed on resampled alternative draws, interpolating (in log n)
    between the counts already evaluated; critical values are held fixed."""
    ns = np.array(sorted(proc.cache))
    outcome = np.stack([proc.cache[n][which] for n in ns]).astype(float)   # (len(ns), draws)
    draws = outcome.shape[1]
    out = np.empty(replicates)
    for b in range(replicates):
        sample = rng.integers(draws, size=draws)
        values = outcome[:, sample].mean(axis=1)
        above = np.flatnonzero(values >= target)
        if not len(above):
            out[b] = np.nan
            continue
        j = above[0]
        if j == 0:
            out[b] = ns[0]
            continue
        x0, x1, y0, y1 = np.log(ns[j - 1]), np.log(ns[j]), values[j - 1], values[j]
        out[b] = np.exp(x0 + (target - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else ns[j]
    return out


REFINE_NULL, REFINE_ALT = 500_000, 200_000


def run_task(task):
    label, name = task[:2]
    refine = len(task) > 2 and task[2] == "refine"
    times = SCHEDULES[label]
    grid = GRIDS[label]
    if refine:   # independent, larger Monte Carlo sample for the maximin test
        proc = Procedure(name, times, (hash_key(label), hash_key(name), 7), REFINE_NULL, REFINE_ALT)
    else:
        proc = Procedure(name, times, (hash_key(label), hash_key(name)))
    counts = []
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 99, hash_key(label), hash_key(name)]))
    draws = len(proc.outcomes(int(grid[0]))[0])
    points = {}
    for target in TARGETS:
        for which, event in ((0, "exclusion"), (1, "joint")):
            points[target, which] = crossing(proc, target, grid, which=which)
    for target in TARGETS:
        for which, event in ((0, "exclusion"), (1, "joint")):
            point = points[target, which]
            boots = bootstrap_crossings(proc, target, which, rng) if np.isfinite(point) else np.array([])
            counts.append(dict(schedule=label, procedure=name, event=event, target_power=target,
                               cells_per_visit=point,
                               bootstrap_low=float(np.nanpercentile(boots, 2.5)) if len(boots) else np.nan,
                               bootstrap_high=float(np.nanpercentile(boots, 97.5)) if len(boots) else np.nan,
                               KL_at_count=float(cm.psi(cm.H, times, [int(point)] * 3)[0] / 2)
                               if np.isfinite(point) else np.nan,
                               draws=draws))
    curve = []
    for n in sorted(proc.cache):          # grid points and every bisection point
        excluded, joint, critical = proc.cache[n]
        lo, hi = cm.wilson(excluded.sum(), len(excluded))
        curve.append(dict(schedule=label, procedure=name, cells_per_visit=int(n),
                          KL_to_rival=float(cm.psi(cm.H, times, [int(n)] * 3)[0] / 2),
                          exclusion=float(excluded.mean()), exclusion_low=lo, exclusion_high=hi,
                          joint=float(joint.mean()), critical_value=critical, draws=len(excluded)))
    print(label, name, [(c["event"], c["target_power"], c["cells_per_visit"]) for c in counts], flush=True)
    return curve, counts


def hash_key(text):
    return int.from_bytes(text.encode()[:8].ljust(8, b"\0"), "little") % (2**31)


def bounds():
    """Cap and Neyman-Pearson counts (closed form and the archived exact inversion)."""
    from gaussian_power import ALPHA, pair_at_gap
    rows = []
    archived = cm.read_rows(cm.PAPER / "rival-power" / "oracle-counts.csv")
    for label, times in SCHEDULES.items():
        psi_one = float(cm.psi(cm.H, times, [1, 1, 1])[0])
        for target in TARGETS:
            need = -4 * np.log1p(-(target - cm.ALPHA)**2)
            n_cap = int(np.ceil(need / psi_one))
            rows.append(dict(schedule=label, procedure="cap", event="exclusion", target_power=target,
                             cells_per_visit=n_cap, bootstrap_low="", bootstrap_high="",
                             KL_at_count=n_cap * psi_one / 2, draws=""))
            record = next(r for r in archived if r["schedule"] == label and float(r["target_power"]) == target)
            n_np = int(record["cells_per_visit"])
            radii = cm.radii(times)
            power = lambda n: pair_at_gap(times, [n] * 3, radii, 1., np.pi)[0].ceiling(ALPHA)[1]
            assert power(n_np) >= target > power(n_np - 1)
            rows.append(dict(schedule=label, procedure="np", event="exclusion", target_power=target,
                             cells_per_visit=n_np, bootstrap_low="", bootstrap_high="",
                             KL_at_count=n_np * psi_one / 2, draws=""))
    curves = []
    for label, times in SCHEDULES.items():
        psi_one = float(cm.psi(cm.H, times, [1, 1, 1])[0])
        radii = cm.radii(times)
        for n in GRIDS[label]:
            n = int(n)
            curves.append(dict(schedule=label, procedure="cap", cells_per_visit=n, KL_to_rival=n * psi_one / 2,
                               exclusion=float(cm.tv_cap(n * psi_one)), exclusion_low="", exclusion_high="",
                               joint="", critical_value="", draws=""))
            curves.append(dict(schedule=label, procedure="np", cells_per_visit=n, KL_to_rival=n * psi_one / 2,
                               exclusion=float(pair_at_gap(times, [n] * 3, radii, 1., np.pi)[0].ceiling(ALPHA)[1]),
                               exclusion_low="", exclusion_high="", joint="", critical_value="", draws=""))
    return rows, curves


def refine_maximin(processes):
    """Replace the maximin rows by a run with 500,000 null and 200,000 alternative draws."""
    tasks = [(label, "maximin", "refine") for label in SCHEDULES]
    with Pool(min(processes, len(tasks))) as pool:
        results = pool.map(run_task, tasks)
    curves = [r for r in cm.read_rows(cm.RESULTS / "cell-count-curves.csv") if r["procedure"] != "maximin"]
    counts = [r for r in cm.read_rows(cm.RESULTS / "cell-counts.csv") if r["procedure"] != "maximin"]
    curves += [row for curve, _ in results for row in curve]
    counts += [row for _, rows in results for row in rows]
    cm.write_rows(cm.RESULTS / "cell-count-curves.csv", curves)
    cm.write_rows(cm.RESULTS / "cell-counts.csv", counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--refine-maximin", action="store_true",
                        help="after a full run, recompute the maximin rows with larger samples")
    args = parser.parse_args()
    if args.refine_maximin:
        refine_maximin(args.processes)
        return
    bound_rows, bound_curves = bounds()
    tasks = [(label, name) for label in SCHEDULES for name in ("gated", "plr", "maximin")]
    with Pool(args.processes) as pool:
        results = pool.map(run_task, tasks)
    curves = bound_curves + [row for curve, _ in results for row in curve]
    counts = bound_rows + [row for _, rows in results for row in rows]
    cm.write_rows(cm.RESULTS / "cell-count-curves.csv", curves)
    cm.write_rows(cm.RESULTS / "cell-counts.csv", counts)
    for row in counts:
        print(row)


if __name__ == "__main__":
    main()
