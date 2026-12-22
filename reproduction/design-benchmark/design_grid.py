"""Fair four-visit design benchmark (Four-visit Gaussian benchmark, Supplementary Note 5).

Every rule chooses visit times (and, where stated, a cell allocation) from the same
feasible set and total budget, using planning values only (initial anisotropy 0.18,
damping 0.9). The chosen schedules are then tested on fresh Gaussian draws that use
the archived seed, SeedSequence spawning and Bartlett draw structure of
schedule-benchmark/benchmark.py, so the archived rules reproduce the archived counts
and mean squared errors exactly. Nothing is tuned on the evaluation draws.

    python design-benchmark/design_grid.py               # select, simulate, tabulate, plot
    python design-benchmark/design_grid.py --plot-only   # redraw from results/
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "schedule-benchmark"))
sys.path.insert(0, str(HERE))
import benchmark as bm                      # noqa: E402  (selects the pgf backend on import)
import matplotlib.pyplot as plt             # noqa: E402
plt.switch_backend("Agg")                   # plain Matplotlib text; no LaTeX needed
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Patch        # noqa: E402
import figstyle as fs                       # noqa: E402
import criteria as cr                       # noqa: E402

RESULTS = HERE / "results"
SEED = bm.SEED
EPS = bm.EPSILON
PLAN = bm.DESIGN_DAMPING
REMOTE = bm.REMOTE                          # large-error threshold Delta = pi/2
LIMIT = bm.LIMIT
WIDTH = 2 * LIMIT                           # T = 2W, the largest rate difference
REPS = bm.REPS
BUDGETS = bm.BUDGETS
DAMPINGS = bm.DAMPINGS
SWEEP = tuple(round(.35 + .05 * i, 2) for i in range(26))
PLACEMENTS = [(a, b) for a in range(2, 21) for b in range(a + 2, 23)]
MIN_SHARE = 0.025                           # every visit keeps at least 0.1 n of the 4 n cells
LE_FLOOR = 1e-3                             # stabilizer of the robust large-error regret ratio
WORKERS = 4

ARCHIVED = {"Equal visits": (8, 16), "Local information": (15, 17), "Classical window": (4, 16),
            "Classical mirror": (8, 20), "Weighted window": (8, 12), "Global kappa": (2, 4),
            "PPS": (8, 12)}
RULES = ("Equal visits", "Local information", "Classical window", "Classical mirror",
         "Weighted window", "Global kappa", "PPS",
         "Equal-5", "Equal-6", "PowerCHORD", "PowerCHORD mirror", "Saunders geometric",
         "PPS-risk (LE)", "PPS-risk (MSE)", "Robust PPS-risk", "Robust PPS-risk (LE)",
         "PPS-risk (MSE) + allocation", "PPS-risk (LE) + allocation",
         "Equal + PPS allocation", "Classical window + PPS allocation")
PPS_RULES = ("PPS", "PPS-risk (LE)", "PPS-risk (MSE)", "Robust PPS-risk", "Robust PPS-risk (LE)",
             "PPS-risk (MSE) + allocation", "PPS-risk (LE) + allocation",
             "Equal + PPS allocation", "Classical window + PPS allocation")
BASELINES = ("Equal visits", "Equal-5", "Equal-6", "Local information", "Classical window",
             "Classical mirror", "Global kappa", "PowerCHORD", "PowerCHORD mirror",
             "Saunders geometric")
DESCRIPTION = {
    "Equal visits": "Equal spacing (0, 1/3, 2/3, 1)",
    "Local information": "Maximum local Fisher information I_e",
    "Classical window": "Unweighted spectral window, earlier of two tied optima (short gap first)",
    "Classical mirror": "Unweighted spectral window, reflected tied optimum",
    "Weighted window": "Information-weighted normalized window",
    "Global kappa": "Maximum global separation constant kappa",
    "PPS": "Targeted PPS: maximum of min Psi on the remote band (also the robust targeted rule)",
    "Equal-5": "Five equally spaced visits, same total cells",
    "Equal-6": "Six equally spaced visits, same total cells",
    "PowerCHORD": "PowerCHORD worst-case cosinor criterion, earlier tied optimum",
    "PowerCHORD mirror": "PowerCHORD worst-case cosinor criterion, reflected tied optimum",
    "Saunders geometric": "Geometric sampling, base minimizing the RMS window, snapped to the lattice",
    "PPS-risk (LE)": "Minimum Ziv-Zakai large-error risk (budget-aware)",
    "PPS-risk (MSE)": "Minimum predicted mean squared error (interval errors; budget-aware)",
    "Robust PPS-risk": "Minimum worst-case regret ratio of predicted MSE over damping 0.35-1.60",
    "Robust PPS-risk (LE)": "Minimum worst-case ratio (P_LE + 0.001)/(best + 0.001) over damping 0.35-1.60",
    "PPS-risk (MSE) + allocation": "Joint times and cell allocation minimizing predicted MSE",
    "PPS-risk (LE) + allocation": "Joint times and cell allocation minimizing the large-error risk",
    "Equal + PPS allocation": "Equal spacing with the allocation minimizing predicted MSE",
    "Classical window + PPS allocation": "Earlier unweighted-window optimum with the allocation minimizing predicted MSE",
}


# ----------------------------------------------------------------------------
# Designs


def lattice_times(ticks):
    return np.array([0, ticks[0], ticks[1], 24]) / 24


def per_cell(times, damping):
    """Angular information per cell, 4 r^2/(1 - r^2), at the given damping."""
    r = cr.ou_radii(times, EPS, damping)
    return 4 * r**2 / ((1 - r) * (1 + r))


def equal_counts(total, visits):
    base, remainder = divmod(int(total), visits)
    return [base + 1] * remainder + [base] * (visits - remainder)


def round_counts(fractions, total, minimum):
    """Largest-remainder rounding of an allocation; every count stays >= minimum."""
    raw = np.asarray(fractions, float) * total
    counts = np.floor(raw + 1e-9).astype(int)
    order = np.argsort(-(raw - counts), kind="stable")
    for k in order[:int(total - counts.sum())]:
        counts[k] += 1
    if counts.sum() != total or counts.min() < minimum:
        raise ValueError(f"Allocation {fractions} cannot be rounded to {total} cells")
    return [int(c) for c in counts]


def minima_record(times, q1, scales=(), need_minima=True):
    """Psi minima (for R) and Ziv-Zakai log P_LE at count multipliers `scales`."""
    rec = dict(ie=float(cr.information(times, q1)))
    if need_minima:
        rec["hs"], rec["vs"] = cr.local_minima(times, q1, WIDTH, 8193)
    if scales:
        rec["zz"] = dict(zip(scales, cr.zz_large_error_scales(times, q1, WIDTH, REMOTE, scales)))
    return rec


def mse_risk(rec, scale):
    return cr.risk_from_minima(rec["hs"], rec["vs"], rec["ie"], WIDTH, REMOTE, scale)[2]


def _record_task(args):
    damping, ticks = args
    times = lattice_times(ticks)
    return (damping, ticks), minima_record(times, per_cell(times, damping), BUDGETS)


def _minpsi_task(args):
    damping, ticks = args
    times = lattice_times(ticks)
    return (damping, ticks), cr.remote_min_psi(times, per_cell(times, damping), REMOTE, WIDTH, 2049)[0]


def _simplex(step=10):
    points = [(a, b, c, step - a - b - c) for a in range(step + 1) for b in range(step + 1 - a)
              for c in range(step + 1 - a - b)]
    return MIN_SHARE + (1 - 4 * MIN_SHARE) * np.array(points, float) / step


def _alloc_task(ticks):
    """Coarse allocation grid for one placement at the planning damping."""
    times = lattice_times(ticks)
    cell = per_cell(times, PLAN)
    totals = tuple(4 * n for n in BUDGETS)
    return ticks, [(tuple(f), minima_record(times, f * cell, totals)) for f in _simplex()]


def _fractions(y):
    e = np.exp(y - y.max())
    return MIN_SHARE + (1 - 4 * MIN_SHARE) * e / e.sum()


def refine_allocation(ticks, start, objective, total):
    """Nelder-Mead refinement of the allocation fractions for one placement."""
    times = lattice_times(ticks)
    cell = per_cell(times, PLAN)
    g = (np.asarray(start) - MIN_SHARE) / (1 - 4 * MIN_SHARE)
    y0 = np.log(np.maximum(g, 1e-4))

    def loss(y):
        q1 = _fractions(y) * cell
        if objective == "LE":
            return cr.zz_large_error_scales(times, q1, WIDTH, REMOTE, (total,))[0]
        return float(np.log(mse_risk(minima_record(times, q1), total)))

    res = minimize(loss, y0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=400))
    return _fractions(res.x), float(res.fun)


def design(rule, n, ticks=None, times=None, counts=None, fractions=None):
    if times is None:
        times = lattice_times(ticks)
    if counts is None:
        counts = [n] * len(times)
    label = f"equal-{len(times)}" if ticks is None else f"({ticks[0]},{ticks[1]})"
    return dict(rule=rule, n=n, ticks=label, times=[float(t) for t in times],
                counts=[int(c) for c in counts],
                fractions=None if fractions is None else [float(f) for f in fractions])


def select():
    """Choose every rule's schedule (and allocation) from planning values only."""
    start = time.time()
    with Pool(WORKERS) as pool:
        records = dict(pool.map(_record_task, [(d, p) for d in SWEEP for p in PLACEMENTS], chunksize=40))
        minpsi = dict(pool.map(_minpsi_task, [(d, p) for d in SWEEP for p in PLACEMENTS], chunksize=40))
        coarse = dict(pool.map(_alloc_task, PLACEMENTS, chunksize=4))
    print(f"Selection records in {time.time() - start:.0f} s", flush=True)
    pc = {p: cr.powerchord_score(lattice_times(p), REMOTE / np.pi, WIDTH / np.pi, 4001) for p in PLACEMENTS}
    best_pc = max(pc.values())
    tied_pc = sorted(p for p in PLACEMENTS if np.isclose(pc[p], best_pc, rtol=1e-9, atol=1e-12))
    first_pc = tied_pc[0]
    mirror_pc = (24 - first_pc[1], 24 - first_pc[0])
    assert np.isclose(pc[mirror_pc], best_pc, rtol=1e-9)
    x, _, _, _ = cr.saunders_optimal_base(4, REMOTE / np.pi, WIDTH / np.pi)
    t = cr.saunders_times(x, 4)
    snapped = min(PLACEMENTS, key=lambda p: (24 * t[1] - p[0])**2 + (24 * t[2] - p[1])**2)
    selected = {}
    for n in BUDGETS:
        rows = {rule: design(rule, n, ticks) for rule, ticks in ARCHIVED.items()}
        rows["Equal-5"] = design("Equal-5", n, times=np.arange(5) / 4, counts=equal_counts(4 * n, 5))
        rows["Equal-6"] = design("Equal-6", n, times=np.arange(6) / 5, counts=equal_counts(4 * n, 6))
        rows["PowerCHORD"] = design("PowerCHORD", n, first_pc)
        rows["PowerCHORD mirror"] = design("PowerCHORD mirror", n, mirror_pc)
        rows["Saunders geometric"] = design("Saunders geometric", n, snapped)
        le = {p: records[PLAN, p]["zz"][n] for p in PLACEMENTS}
        mse = {p: mse_risk(records[PLAN, p], n) for p in PLACEMENTS}
        rows["PPS-risk (LE)"] = design("PPS-risk (LE)", n, min(PLACEMENTS, key=lambda p: (le[p], p)))
        rows["PPS-risk (MSE)"] = design("PPS-risk (MSE)", n, min(PLACEMENTS, key=lambda p: (mse[p], p)))
        best_r = {d: min(mse_risk(records[d, p], n) for p in PLACEMENTS) for d in SWEEP}
        regret = {p: max(mse_risk(records[d, p], n) / best_r[d] for d in SWEEP) for p in PLACEMENTS}
        rows["Robust PPS-risk"] = design("Robust PPS-risk", n, min(PLACEMENTS, key=lambda p: (regret[p], p)))
        best_le = {d: min(np.exp(records[d, p]["zz"][n]) for p in PLACEMENTS) for d in SWEEP}
        regret_le = {p: max((np.exp(records[d, p]["zz"][n]) + LE_FLOOR) / (best_le[d] + LE_FLOOR) for d in SWEEP)
                     for p in PLACEMENTS}
        rows["Robust PPS-risk (LE)"] = design("Robust PPS-risk (LE)", n,
                                              min(PLACEMENTS, key=lambda p: (regret_le[p], p)))
        for rule, objective, pool_ in (("PPS-risk (MSE) + allocation", "MSE", PLACEMENTS),
                                       ("PPS-risk (LE) + allocation", "LE", PLACEMENTS),
                                       ("Equal + PPS allocation", "MSE", [(8, 16)]),
                                       ("Classical window + PPS allocation", "MSE", [(4, 16)])):
            scored = []
            for p in pool_:
                for fractions, rec in coarse[p]:
                    value = rec["zz"][4 * n] if objective == "LE" else np.log(mse_risk(rec, 4 * n))
                    scored.append((value, p, fractions))
            scored.sort(key=lambda s: (s[0], s[1]))
            candidates, seen = [], set()
            for value, p, fractions in scored:
                if p not in seen:
                    seen.add(p)
                    candidates.append((p, fractions))
                if len(candidates) == 5:
                    break
            refined = [(refine_allocation(p, f, objective, 4 * n), p) for p, f in candidates]
            (fractions, value), p = min(refined, key=lambda item: (item[0][1], item[1]))
            counts = round_counts(fractions, 4 * n, int(np.ceil(0.1 * n)))
            rows[rule] = design(rule, n, p, counts=counts, fractions=fractions)
        selected[n] = rows
        print(f"Selected schedules for n = {n}", flush=True)
    best = {d: max(minpsi[d, p] for p in PLACEMENTS) for d in SWEEP}
    robust_targeted = max(PLACEMENTS, key=lambda p: (min(minpsi[d, p] / best[d] for d in SWEEP), -p[0], -p[1]))
    meta = dict(robust_targeted_pps=list(robust_targeted), targeted_pps=[8, 12],
                powerchord_tied=[list(p) for p in tied_pc], powerchord_min_lambda=best_pc,
                saunders_base=x, saunders_times=[float(v) for v in t], saunders_snapped=list(snapped))
    return selected, meta


def design_scores(row, damping=PLAN):
    """Criterion values of one selected design at the given damping and its own counts."""
    times = np.asarray(row["times"])
    q = np.asarray(row["counts"]) * per_cell(times, damping)
    pred = cr.risk_proxy(times, q, WIDTH, REMOTE)
    return dict(min_remote_psi=cr.remote_min_psi(times, q, REMOTE, WIDTH)[0],
                local_information=cr.information(times, q), kappa=cr.kappa(times, q, WIDTH),
                predicted_P_LE=pred["P_LE"], predicted_P_LE_interior=pred["P_LE_interior"],
                predicted_MSE=pred["R"], bound_P_LE=pred["LB_P_LE"], bound_MSE=pred["LB_MSE"],
                unweighted_peak=cr.unweighted_peak(times, REMOTE, WIDTH),
                powerchord_score=cr.powerchord_score(times, REMOTE / np.pi, WIDTH / np.pi))


# ----------------------------------------------------------------------------
# Simulation


def fit(z, times, weights):
    """The benchmark's phase-profiled working-likelihood estimator with arbitrary weights.

    Identical to schedule-benchmark/benchmark.py:rates_from_likelihood when the weights
    are r/(1 - r^2) at the planning amplitudes (checked for every archived rule).
    """
    rates = np.linspace(-LIMIT, LIMIT, bm.GRID_SIZE)
    spacing = rates[1] - rates[0]
    kernel = np.exp(-2j * times[:, None] * rates) * weights[:, None]
    output = []
    for start in range(0, len(z), 150):
        scores = np.abs(z[start:start + 150] @ kernel)
        maxima = scores.max(axis=1)
        ix = (scores >= maxima[:, None] - (1e-12 * maxima)[:, None]).argmax(axis=1)
        estimate = rates[ix]
        rows = np.flatnonzero((ix > 0) & (ix < bm.GRID_SIZE - 1))
        cross = ix[rows]
        if len(rows):
            left, center, right = (scores[rows, cross + d] for d in (-1, 0, 1))
            offset = (left - right) / (2 * (left + right - 2 * center))
            estimate[rows] += np.clip(offset, -.5, .5) * spacing
        output.extend(estimate)
    return np.array(output)


def likelihood_weights(times, counts, damping, equal_counts_exact):
    """Working-likelihood weights n_k r_k/(1 - r_k^2) (n_k dropped when all counts are equal)."""
    radii = EPS * np.exp(-2 * damping * times)
    weights = radii / (1 - radii**2)
    if not equal_counts_exact:
        counts = np.asarray(counts, float)
        weights = weights * counts / counts.mean()
    return weights


def moments(u, v, w, counts, r, phase, truth, times):
    anisotropy = (((1 + r) * u**2 - (1 - r) * (v**2 + w)) / 2 + 1j * np.sqrt(1 - r**2) * u * v) / counts
    return anisotropy * np.exp(2j * (phase[:, None] + truth[:, None] * times))


def evaluate(selected):
    """Simulate every rule on common truths and phases; equal-count four-visit rules share scatter."""
    seeds = np.random.SeedSequence(SEED).spawn(len(DAMPINGS) * len(BUDGETS))
    aggregate, contrasts, trial_rows = [], [], []
    columns = (["damping", "cells_per_visit", "replicate", "truth"] +
               [f"{rule} | planning" for rule in RULES] + [f"{rule} | calibrated" for rule in RULES])
    for setting, (damping, n) in enumerate((d, n) for d in DAMPINGS for n in BUDGETS):
        rng = np.random.default_rng(seeds[setting])
        truth = rng.uniform(-LIMIT, LIMIT, REPS)
        phase = rng.uniform(0, np.pi, REPS)
        u = np.sqrt(rng.chisquare(n, size=(REPS, 4)))
        v = rng.standard_normal((REPS, 4))
        w = rng.chisquare(n - 1, size=(REPS, 4))
        fits = {"planning": {}, "calibrated": {}}
        shared = {}
        for index, rule in enumerate(RULES):
            row = selected[n][rule]
            times = np.asarray(row["times"])
            counts = np.asarray(row["counts"])
            equal4 = len(times) == 4 and bool(np.all(counts == n))
            r = EPS * np.exp(-2 * damping * times)
            if equal4:
                z = moments(u, v, w, n, r, phase, truth, times)
            else:
                child = np.random.default_rng(np.random.SeedSequence([SEED, 2, setting, index]))
                uu = np.sqrt(child.chisquare(counts, size=(REPS, len(counts))))
                vv = child.standard_normal((REPS, len(counts)))
                ww = child.chisquare(counts - 1, size=(REPS, len(counts)))
                z = moments(uu, vv, ww, counts, r, phase, truth, times)
            shared[rule] = equal4
            fits["planning"][rule] = fit(z, times, likelihood_weights(times, counts, PLAN, equal4))
            if rule in ARCHIVED and not np.array_equal(bm.rates_from_likelihood(z, times), fits["planning"][rule]):
                raise AssertionError(f"Estimator mismatch for {rule}")
            if damping != PLAN:
                fits["calibrated"][rule] = fit(z, times, likelihood_weights(times, counts, damping, equal4))
        for fit_name, estimates in fits.items():
            if not estimates:
                continue
            failed = {}
            for rule in RULES:
                error = estimates[rule] - truth
                failed[rule] = (np.abs(error) >= REMOTE).astype(float)
                hits = int(failed[rule].sum())
                lo, hi = bm.wilson(hits, REPS)
                aggregate.append(dict(damping=damping, cells_per_visit=n, fit=fit_name, rule=rule,
                    schedule=selected[n][rule]["ticks"], visits=len(selected[n][rule]["times"]),
                    total_cells=int(sum(selected[n][rule]["counts"])), trials=REPS, large_errors=hits,
                    large_error_rate=hits / REPS, wilson_low=lo, wilson_high=hi,
                    mse=float(np.mean(error**2)), mse_mcse=float(np.std(error**2, ddof=1) / np.sqrt(REPS)),
                    median_abs_error=float(np.median(np.abs(error))), shared_scatter=shared[rule]))
            for left in PPS_RULES:
                for right in BASELINES:
                    d_le = failed[left] - failed[right]
                    d_se = (estimates[left] - truth)**2 - (estimates[right] - truth)**2
                    same = (selected[n][left]["ticks"] == selected[n][right]["ticks"]
                            and selected[n][left]["counts"] == selected[n][right]["counts"])
                    contrasts.append(dict(damping=damping, cells_per_visit=n, fit=fit_name,
                        pps_rule=left, baseline=right, same_schedule=same,
                        paired_scatter=shared[left] and shared[right],
                        large_error_difference=float(d_le.mean()),
                        large_error_mcse=float(d_le.std(ddof=1) / np.sqrt(REPS)),
                        only_pps_failed=int(np.sum((failed[left] == 1) & (failed[right] == 0))),
                        only_baseline_failed=int(np.sum((failed[left] == 0) & (failed[right] == 1))),
                        mse_difference=float(d_se.mean()),
                        mse_difference_mcse=float(d_se.std(ddof=1) / np.sqrt(REPS))))
        for i in range(REPS):
            trial_rows.append([damping, n, i, truth[i]] + [fits["planning"][rule][i] for rule in RULES] +
                              [fits["calibrated"][rule][i] if fits["calibrated"] else "" for rule in RULES])
        print(f"Simulated damping {damping}, {n} cells per visit", flush=True)
    with gzip.open(RESULTS / "development-trials.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(trial_rows)
    return aggregate, contrasts


def _floor_task(args):
    damping, n, ticks = args
    times = lattice_times(ticks)
    q = n * per_cell(times, damping)
    return (damping, n, ticks), (cr.zz_large_error(times, q, WIDTH, REMOTE, rigorous=True)[0],
                                 cr.zz_mse_bound(times, q, WIDTH))


def lower_bound_floor():
    """Smallest every-estimator Bayes bound over the 190 equal-allocation lattice schedules."""
    with Pool(WORKERS) as pool:
        values = dict(pool.map(_floor_task, [(d, n, p) for d in DAMPINGS for n in BUDGETS for p in PLACEMENTS],
                               chunksize=30))
    rows = []
    for d in DAMPINGS:
        for n in BUDGETS:
            le = {p: values[d, n, p][0] for p in PLACEMENTS}
            ms = {p: values[d, n, p][1] for p in PLACEMENTS}
            p_le, p_ms = min(PLACEMENTS, key=lambda p: le[p]), min(PLACEMENTS, key=lambda p: ms[p])
            rows.append(dict(damping=d, cells_per_visit=n, floor_large_error=le[p_le],
                             floor_large_error_schedule=f"({p_le[0]},{p_le[1]})", floor_mse=ms[p_ms],
                             floor_mse_schedule=f"({p_ms[0]},{p_ms[1]})",
                             equal_spacing_large_error_bound=le[(8, 16)], equal_spacing_mse_bound=ms[(8, 16)]))
    return rows


PROXY_RULE_LABELS = {
    "PPS-risk (MSE)": "Interval-error MSE",
    "Robust PPS-risk": "Robust interval-error MSE",
    "PPS-risk (MSE) + allocation": "Interval-error MSE + allocation",
}


def proxy_table(selected, aggregate):
    """Planning and oracle Ziv-Zakai and interval-error risk proxies next to the simulations."""
    rows, keys = [], []
    for damping in DAMPINGS:
        for n in BUDGETS:
            for rule in RULES:
                row = selected[n][rule]
                times = np.asarray(row["times"])
                sim = next(a for a in aggregate if a["damping"] == damping and a["cells_per_visit"] == n
                           and a["rule"] == rule and a["fit"] == "planning")
                record = dict(damping=damping, cells_per_visit=n,
                              rule=PROXY_RULE_LABELS.get(rule, rule), schedule=row["ticks"])
                for tag, d in (("planning", PLAN), ("oracle", damping)):
                    q = np.asarray(row["counts"]) * per_cell(times, d)
                    pred = cr.risk_proxy(times, q, WIDTH, REMOTE)
                    record[f"{tag}_P_LE"] = pred["P_LE"]
                    record[f"{tag}_ZZ_MSE"] = float(cr.zz_mse_scales(times, q, WIDTH, (1.0,))[0])
                    record[f"{tag}_P_LE_interior"] = pred["P_LE_interior"]
                    record[f"{tag}_MSE"] = pred["R"]
                    if tag == "oracle":
                        record["bound_P_LE"] = pred["LB_P_LE"]
                        record["bound_MSE"] = pred["LB_MSE"]
                record.update(simulated_large_error_rate=sim["large_error_rate"], simulated_mse=sim["mse"])
                rows.append(record)
                keys.append((row["ticks"], tuple(row["counts"])))
    summary = []
    for damping in DAMPINGS:
        for n in BUDGETS:
            sub, seen = [], set()
            for r, key in zip(rows, keys):
                if r["damping"] == damping and r["cells_per_visit"] == n and key not in seen:
                    seen.add(key)
                    sub.append(r)
            for tag in ("planning", "oracle"):
                summary.append(dict(damping=damping, cells_per_visit=n, prediction=tag, schedules=len(sub),
                    spearman_large_error=spearmanr([r[f"{tag}_P_LE"] for r in sub],
                                                   [r["simulated_large_error_rate"] for r in sub]).statistic,
                    spearman_zz_mse=spearmanr([r[f"{tag}_ZZ_MSE"] for r in sub],
                                              [r["simulated_mse"] for r in sub]).statistic,
                    spearman_large_error_interior=spearmanr([r[f"{tag}_P_LE_interior"] for r in sub],
                                                            [r["simulated_large_error_rate"] for r in sub]).statistic,
                    spearman_mse=spearmanr([r[f"{tag}_MSE"] for r in sub],
                                           [r["simulated_mse"] for r in sub]).statistic))
    return rows, summary


# ----------------------------------------------------------------------------
# Output


def save_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


FIG_RULES = ("Equal visits", "Equal-5", "Local information", "Classical window", "Classical mirror",
             "PowerCHORD", "Saunders geometric", "PPS", "PPS-risk (MSE)", "Robust PPS-risk",
             "PPS-risk (MSE) + allocation")
FIG_LABELS = {
    "Equal visits": "Equal spacing, 4 visits",
    "Equal-5": "Equal spacing, 5 visits (same total cells)",
    "Local information": "Local Fisher information",
    "Classical window": "Unweighted window, earlier optimum (short gap first)",
    "Classical mirror": "Unweighted window, reflected optimum",
    "PowerCHORD": "PowerCHORD criterion",
    "Saunders geometric": "Geometric sampling (Saunders)",
    "PPS": "Targeted PPS (= weighted window)",
    "PPS-risk (MSE)": "PPS-risk, MSE target",
    "Robust PPS-risk": "PPS-risk, robust to damping",
    "PPS-risk (MSE) + allocation": "PPS-risk, MSE target, with cell allocation",
}
FIG_STYLES = {   # colour, line pattern, marker, filled
    "Equal visits": (fs.SLATE, (0, (4, 2)), "s", True),
    "Equal-5": (fs.SLATE, (0, (1, 1.3)), "s", False),
    "Local information": (fs.VERMILLION, (0, (1.2, 1.5)), "v", True),
    "Classical window": (fs.PURPLE, "-", "D", True),
    "Classical mirror": (fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "D", False),
    "PowerCHORD": (fs.ORANGE, (0, (3, 1.4)), "^", True),
    "Saunders geometric": (fs.SKY, (0, (5, 1.5)), "<", True),
    "PPS": (fs.BLUE, (0, (2.2, 1.2)), "o", False),
    "PPS-risk (MSE)": (fs.BLUE, "-", "o", True),
    "Robust PPS-risk": (fs.BLUE, (0, (6, 1.5, 1, 1.5)), "h", True),
    "PPS-risk (MSE) + allocation": (fs.INK, "-", "*", True),
}


def draw_benchmark(aggregate, floor, target, rules=FIG_RULES):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    x = np.arange(len(BUDGETS))
    offsets = np.linspace(-.3, .3, len(rules))
    axes = [[fs.place(fig, 15 + 56 * c, 8 + 44 * r, 47, 32) for c in range(3)] for r in range(2)]
    for c, damping in enumerate(DAMPINGS):
        for r, metric in enumerate(("large_error_rate", "mse")):
            ax = axes[r][c]
            if metric == "large_error_rate":
                ax.axhline(25, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)), zorder=1)
            fl = sorted((f for f in floor if float(f["damping"]) == damping), key=lambda f: int(f["cells_per_visit"]))
            key = "floor_large_error" if metric == "large_error_rate" else "floor_mse"
            yf = np.array([float(f[key]) for f in fl]) * (100 if metric == "large_error_rate" else 1)
            ax.fill_between(x, -10 if metric == "large_error_rate" else 1e-9, yf, color=fs.WASH, lw=0, zorder=0,
                            step=None)
            ax.plot(x, yf, color=fs.FAINT, lw=.8, zorder=1)
            for j, rule in enumerate(rules):
                sel = sorted((a for a in aggregate if float(a["damping"]) == damping and a["rule"] == rule
                              and a["fit"] == "planning"), key=lambda a: int(a["cells_per_visit"]))
                y = np.array([float(a[metric]) for a in sel])
                color, pattern, marker, filled = FIG_STYLES[rule]
                position = x + offsets[j]
                if metric == "large_error_rate":
                    y = y * 100
                    lo = np.array([float(a["wilson_low"]) for a in sel]) * 100
                    hi = np.array([float(a["wilson_high"]) for a in sel]) * 100
                    ax.errorbar(position, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], ls="none",
                                color=color, elinewidth=.6, capsize=1.2, capthick=.6, zorder=3)
                else:
                    se = np.array([float(a["mse_mcse"]) for a in sel])
                    ax.errorbar(position, y, yerr=[np.minimum(se, y * .95), se], ls="none", color=color,
                                elinewidth=.6, capsize=1.2, capthick=.6, zorder=3)
                ax.plot(position, y, ls=pattern, marker=marker, lw=.9, color=color,
                        ms=4.4 if marker == "*" else 3.2, mfc=color if filled else "white",
                        mec=color if not filled else "white", mew=.7 if not filled else .4, zorder=4,
                        clip_on=False)
            ax.set_xticks(x, [f"{n:,}" for n in BUDGETS])
            ax.set_xlim(-.45, len(BUDGETS) - .55)
            if metric == "large_error_rate":
                ax.set_ylim(-1.5, 55)
                ax.set_yticks([0, 10, 25, 40, 55])
                title = f"True damping {damping:g}" + (" (planning value)" if damping == PLAN else
                                                        ", planned at 0.9")
                ax.set_title(title, loc="left", fontsize=fs.TITLE_SIZE, pad=3)
            else:
                ax.set_yscale("log")
                ax.set_ylim(2e-3, 60)
                ax.set_xlabel("Cells per visit (total = 4 x cells per visit)")
            if c == 0:
                ax.set_ylabel("Rate errors >= pi/2 (%)" if metric == "large_error_rate"
                              else "Mean squared rate error")
            else:
                ax.set_yticklabels([])
    fs.panel(axes[0][0], "a", "", dx=-30, dy=14)
    fs.panel(axes[1][0], "b", "", dx=-30, dy=6)
    handles = []
    for rule in rules:
        color, pattern, marker, filled = FIG_STYLES[rule]
        handles.append(Line2D([], [], ls=pattern, marker=marker, lw=.9, color=color,
                              ms=4.4 if marker == "*" else 3.2, mfc=color if filled else "white",
                              mec=color if not filled else "white", mew=.7 if not filled else .4,
                              label=FIG_LABELS[rule]))
    handles.append(Line2D([], [], color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)),
                          label="Floor for 4 equally spaced visits (25%)"))
    handles.append(Patch(facecolor=fs.WASH, edgecolor=fs.FAINT, lw=.6,
                         label="Below the Bayes bound of every 4-visit lattice schedule"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(14 / 180, .004), ncols=3,
               columnspacing=1.1, handlelength=2.6, fontsize=fs.SMALL_SIZE)
    fs.save(fig, target.with_suffix(".pdf"), "Fair comparison of schedule-design rules")
    fig.savefig(target.with_suffix(".png"), dpi=200)
    plt.close(fig)


ALLOC_RULES = ("PPS-risk (MSE) + allocation", "PPS-risk (LE) + allocation", "Equal + PPS allocation",
               "Classical window + PPS allocation")


def draw_allocation(selection_rows, aggregate, target):
    """Allocation fractions chosen by PPS-risk and their effect at the planning damping."""
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 70 * fs.MM))
    ax1 = fs.place(fig, 14, 8, 70, 36)
    ax2 = fs.place(fig, 106, 8, 68, 36)
    hatch = ("", "////", "....", "xxxx")
    colours = (fs.BLUE, fs.SKY, fs.ORANGE, fs.VERMILLION)
    width = .18
    for j, rule in enumerate(ALLOC_RULES):
        for i, n in enumerate(BUDGETS):
            row = next(r for r in selection_rows if r["rule"] == rule and int(r["cells_per_visit"]) == n)
            counts = np.array(json.loads(row["counts"]))
            bottom = 0
            for k, s in enumerate(counts / counts.sum()):
                ax1.bar(i + (j - 1.5) * width, s, width * .92, bottom=bottom, color=colours[k],
                        edgecolor="white", lw=.3, hatch=hatch[j])
                bottom += s
    ax1.set_xticks(range(len(BUDGETS)), [f"{n:,}" for n in BUDGETS])
    ax1.set_ylabel("Share of the total cells")
    ax1.set_xlabel("Cells per visit n (total 4n)")
    ax1.set_ylim(0, 1)
    fs.panel(ax1, "a", "Allocation chosen by PPS-risk (bars: four rules)", dx=-28, dy=6)
    leg = [Patch(color=c, label=f"Visit {k + 1}") for k, c in enumerate(colours)]
    leg += [Patch(facecolor="white", edgecolor=fs.INK, hatch=hatch[j], lw=.4,
                  label=("Joint, MSE target", "Joint, large-error target", "Equal times",
                         "Unweighted-window times")[j]) for j in range(4)]
    ax1.legend(handles=leg, ncols=4, loc="upper left", bbox_to_anchor=(-.05, -.3), fontsize=fs.SMALL_SIZE - .3,
               columnspacing=.8, handlelength=1.4)
    pairs = (("PPS-risk (MSE)", "PPS-risk (MSE) + allocation", "PPS-risk times (MSE)"),
             ("Classical window", "Classical window + PPS allocation", "Unweighted-window times"),
             ("Equal visits", "Equal + PPS allocation", "Equal times"))
    for j, (base, alloc, label) in enumerate(pairs):
        ratios = []
        for n in BUDGETS:
            a = next(r for r in aggregate if r["rule"] == alloc and int(r["cells_per_visit"]) == n
                     and float(r["damping"]) == PLAN and r["fit"] == "planning")
            b = next(r for r in aggregate if r["rule"] == base and int(r["cells_per_visit"]) == n
                     and float(r["damping"]) == PLAN and r["fit"] == "planning")
            ratios.append(float(a["mse"]) / float(b["mse"]))
        ax2.plot(range(len(BUDGETS)), ratios, marker="os^"[j], color=(fs.BLUE, fs.PURPLE, fs.SLATE)[j],
                 ls=("-", (0, (4, 1.5)), (0, (1.2, 1.4)))[j], lw=1, label=label)
    ax2.axhline(1, color=fs.MUTED, lw=.6, ls=(0, (1.2, 1.6)))
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(BUDGETS)), [f"{n:,}" for n in BUDGETS])
    ax2.set_xlabel("Cells per visit n (total 4n)")
    ax2.set_ylabel("MSE with / without allocation")
    ax2.legend(loc="best", fontsize=fs.SMALL_SIZE)
    fs.panel(ax2, "b", "Effect of allocation at damping 0.9", dx=-28, dy=6)
    fs.save(fig, target.with_suffix(".pdf"), "Cell allocation chosen by PPS-risk")
    fig.savefig(target.with_suffix(".png"), dpi=200)
    plt.close(fig)


def draw_proxy(proxy_rows, target):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 66 * fs.MM))
    axes = [fs.place(fig, 16, 8, 64, 44), fs.place(fig, 106, 8, 64, 44)]
    markers = {0.35: ("o", fs.GREEN), 0.9: ("s", fs.BLUE), 1.6: ("^", fs.VERMILLION)}
    for ax, (pred, bound, sim, floor, label) in zip(axes, (
            ("oracle_P_LE", "bound_P_LE", "simulated_large_error_rate", 1e-4, "large-error rate"),
            ("oracle_MSE", "bound_MSE", "simulated_mse", 1e-3, "MSE"))):
        for damping, (marker, color) in markers.items():
            rows = [r for r in proxy_rows if float(r["damping"]) == damping]
            xs = np.maximum([float(r[pred]) for r in rows], floor)
            ys = np.maximum([float(r[sim]) for r in rows], floor)
            ax.scatter(xs, ys, s=9, marker=marker, facecolor="white", edgecolor=color, lw=.7,
                       label=f"True damping {damping:g}", zorder=3)
        lims = (floor, 60 if label == "MSE" else 1)
        ax.plot(lims, lims, color=fs.MUTED, lw=.6, ls=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_xlabel(("Ziv-Zakai prediction" if label != "MSE" else "Interval-error prediction") +
                      f" of the {label}")
        ax.set_ylabel(f"Simulated {label}")
        ax.legend(loc="upper left", fontsize=fs.SMALL_SIZE)
    fs.panel(axes[0], "a", "Large errors (values floored at 0.01%)", dx=-30, dy=6)
    fs.panel(axes[1], "b", "Mean squared error", dx=-30, dy=6)
    fs.save(fig, target.with_suffix(".pdf"), "Calibration of the PPS-risk predictions")
    fig.savefig(target.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        selected, meta = select()
        selection_rows = []
        for n in BUDGETS:
            for rule in RULES:
                row = selected[n][rule]
                selection_rows.append(dict(rule=rule, cells_per_visit=n, schedule=row["ticks"],
                    times=json.dumps([round(t, 6) for t in row["times"]]), counts=json.dumps(row["counts"]),
                    total_cells=sum(row["counts"]), description=DESCRIPTION[rule], **design_scores(row)))
        save_rows(RESULTS / "selected-schedules.csv", selection_rows)
        meta.update(planning_damping=PLAN, planning_epsilon=EPS, sweep=list(SWEEP), delta=REMOTE,
                    width=WIDTH, seed=SEED, le_floor=LE_FLOOR, min_share=MIN_SHARE)
        complex_scores = [cr.complex_window_score(lattice_times(p), .5, 4.0, 4001) for p in PLACEMENTS]
        peaks = [cr.unweighted_peak(lattice_times(p), REMOTE, WIDTH, 2049) for p in PLACEMENTS]
        meta["complex_powerchord_equivalence"] = dict(
            spearman_with_minus_window_peak=float(spearmanr(complex_scores, [-p for p in peaks]).statistic),
            complex_best=[list(PLACEMENTS[i]) for i in np.flatnonzero(np.isclose(complex_scores, max(complex_scores), rtol=1e-9))],
            window_best=[list(PLACEMENTS[i]) for i in np.flatnonzero(np.isclose(peaks, min(peaks), rtol=1e-9))])
        (RESULTS / "selection-meta.json").write_text(json.dumps(meta, indent=1))
        aggregate, contrasts = evaluate(selected)
        save_rows(RESULTS / "performance.csv", aggregate)
        save_rows(RESULTS / "paired-contrasts.csv", contrasts)
        proxy_rows, proxy_summary = proxy_table(selected, aggregate)
        save_rows(RESULTS / "proxy-vs-simulated.csv", proxy_rows)
        save_rows(RESULTS / "proxy-rank-correlation.csv", proxy_summary)
        save_rows(RESULTS / "lower-bound-floor.csv", lower_bound_floor())
    aggregate = load_rows(RESULTS / "performance.csv")
    selection_rows = load_rows(RESULTS / "selected-schedules.csv")
    proxy_rows = load_rows(RESULTS / "proxy-vs-simulated.csv")
    floor = load_rows(RESULTS / "lower-bound-floor.csv")
    draw_benchmark(aggregate, floor, RESULTS / "design-performance")
    draw_allocation(selection_rows, aggregate, RESULTS / "fig-allocation")
    draw_proxy(proxy_rows, RESULTS / "fig-proxy-calibration")
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
