"""Relaxation-robust cell allocation (minimax regret over relaxation rates), Supplementary Note 5.

    python design-benchmark/robust_allocation.py        # about 5 minutes

Allocating cells unevenly at a single planning relaxation rate (0.9) concentrates cells in early
visits and costs precision when relaxation is much slower than planned (lambda = 0.35). This
script adds the relaxation-robust Ziv-Zakai MSE allocation rule. For every lattice placement,
per-visit fractions (each at least 0.1 n of the 4 n cells) minimize the worst-case ratio of
valley-filled Ziv-Zakai MSE risk to the best equal-allocation risk across the planning sweep
lambda in {0.35, 0.40, ..., 1.60}:
    Robust PPS-risk (MSE, ZZ) + allocation   risk = Ziv-Zakai MSE
Selection uses planning values only (initial anisotropy 0.18). The rule is then simulated on the
confirmatory stream of confirm_zz_mse.py (seed (706139, 3)): truths and phases are the stored ones,
and the new rule draws its scatter from its own fixed child seed (index 14), so existing
benchmark rows are unchanged. As a check, the baseline rule "PPS-risk (MSE, ZZ) + allocation" is
re-simulated from its own child seed (index 13) and must reproduce its stored large-error count
and MSE exactly. Paired contrasts use the stored per-trial estimates in results/confirm-trials.csv.gz.

Outputs: results/robust-allocation-selected.csv, robust-allocation-performance.csv,
robust-allocation-contrasts.csv.
"""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_grid as b2       # noqa: E402
import confirm_zz_mse as cz     # noqa: E402
import criteria as cr           # noqa: E402

RESULTS = HERE / "results"
COARSE = (0.35, 0.5, 0.7, 0.9, 1.15, 1.35, 1.6)
NEW_RULES = ("Robust PPS-risk (MSE, ZZ) + allocation",)
CHECK_RULE = "PPS-risk (MSE, ZZ) + allocation"
SEED_INDICES = {
    CHECK_RULE: 13,
    "Robust PPS-risk (MSE, ZZ) + allocation": 14,
}
BASELINES = ("Equal visits", "Equal-6", "Classical mirror", "Classical window", "Saunders geometric", "PowerCHORD",
             "Robust PPS-risk (MSE, ZZ)", "PPS-risk (MSE, ZZ) + allocation", "PPS-risk (LE) + allocation")


def _risk_task(args):
    damping, ticks = args
    times = b2.lattice_times(ticks)
    cell = b2.per_cell(times, damping)
    mse = cr.zz_mse_scales(times, cell, b2.WIDTH, b2.BUDGETS)
    le = [np.exp(v) for v in cr.zz_large_error_scales(times, cell, b2.WIDTH, b2.REMOTE, b2.BUDGETS)]
    return (damping, ticks), (mse, le)


def risk(times, fractions, damping, total, objective):
    q1 = np.asarray(fractions) * b2.per_cell(times, damping)
    if objective == "MSE":
        return cr.zz_mse_scales(times, q1, b2.WIDTH, (total,))[0]
    return float(np.exp(cr.zz_large_error_scales(times, q1, b2.WIDTH, b2.REMOTE, (total,))[0]))


def regret(times, fractions, total, objective, best, dampings):
    if objective == "MSE":
        return max(risk(times, fractions, d, total, "MSE") / best[d] for d in dampings)
    return max((risk(times, fractions, d, total, "LE") + b2.LE_FLOOR) / (best[d] + b2.LE_FLOOR) for d in dampings)


def optimize(args):
    ticks, total, objective, best, starts = args
    times = b2.lattice_times(ticks)
    results = []
    for start in starts:
        g = (np.asarray(start) - b2.MIN_SHARE) / (1 - 4 * b2.MIN_SHARE)
        y0 = np.log(np.maximum(g, 1e-4))
        res = minimize(lambda y: np.log(regret(times, b2._fractions(y), total, objective, best, COARSE)), y0,
                       method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=300))
        f = b2._fractions(res.x)
        results.append((regret(times, f, total, objective, best, b2.SWEEP), tuple(ticks), tuple(f)))
    return min(results)


def select():
    with Pool(b2.WORKERS) as pool:
        risks = dict(pool.map(_risk_task, [(d, p) for d in b2.SWEEP for p in b2.PLACEMENTS], chunksize=40))
    stored_sel = list(csv.DictReader(open(RESULTS / "confirm-selected.csv", newline="", encoding="utf-8")))
    selected, rows = {}, []
    for i, n in enumerate(b2.BUDGETS):
        total = 4 * n
        selected[n] = {}
        for objective, rule in (("MSE", NEW_RULES[0]),):
            k = 0 if objective == "MSE" else 1
            best = {d: min(risks[d, p][k][i] for p in b2.PLACEMENTS) for d in b2.SWEEP}
            equal_regret = {p: regret(b2.lattice_times(p), np.full(4, .25), total, objective, best, b2.SWEEP)
                            for p in b2.PLACEMENTS}
            candidates = sorted(b2.PLACEMENTS, key=lambda p: (equal_regret[p], p))[:5]
            alloc = next(r for r in stored_sel if r["rule"] == CHECK_RULE and int(r["cells_per_visit"]) == n)
            alloc_ticks = tuple(int(x) for x in alloc["schedule"].strip("()").split(","))
            if alloc_ticks not in candidates:
                candidates.append(alloc_ticks)
            starts = [np.full(4, .25), np.array([.3, .3, .3, .1]), np.array([.2, .2, .5, .1])]
            with Pool(b2.WORKERS) as pool:
                found = pool.map(optimize, [(p, total, objective, best, starts) for p in candidates])
            value, ticks, fractions = min(found)
            counts = b2.round_counts(fractions, total, int(np.ceil(0.1 * n)))
            selected[n][rule] = b2.design(rule, n, ticks, counts=counts, fractions=fractions)
            at = {d: risk(b2.lattice_times(ticks), fractions, d, total, objective) / best[d] for d in (0.35, 0.9, 1.6)}
            rows.append(dict(rule=rule, cells_per_visit=n, schedule=f"({ticks[0]},{ticks[1]})", counts=json.dumps(counts),
                             fractions=json.dumps([round(f, 4) for f in fractions]), worst_regret=value,
                             equal_allocation_best_regret=min(equal_regret.values()),
                             regret_at_035=at[0.35], regret_at_09=at[0.9], regret_at_16=at[1.6]))
            print(f"n={n} {rule}: {ticks} {counts} worst regret {value:.3f}", flush=True)
        check = next(r for r in stored_sel if r["rule"] == CHECK_RULE and int(r["cells_per_visit"]) == n)
        ticks = tuple(int(x) for x in check["schedule"].strip("()").split(","))
        selected[n][CHECK_RULE] = b2.design(CHECK_RULE, n, ticks, counts=json.loads(check["counts"]))
    return selected, rows


def simulate(selected):
    seeds = np.random.SeedSequence(list(cz.CONFIRM_SEED)).spawn(len(b2.DAMPINGS) * len(b2.BUDGETS))
    stored = {}
    with gzip.open(RESULTS / "confirm-trials.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for r in reader:
            key = (float(r["damping"]), int(r["cells_per_visit"]))
            stored.setdefault(key, []).append(r)
    stored_perf = list(csv.DictReader(open(RESULTS / "confirm-performance.csv", newline="", encoding="utf-8")))
    performance, contrasts = [], []
    indices = dict(SEED_INDICES)
    for setting, (damping, n) in enumerate((d, n) for d in b2.DAMPINGS for n in b2.BUDGETS):
        rng = np.random.default_rng(seeds[setting])
        truth = rng.uniform(-b2.LIMIT, b2.LIMIT, b2.REPS)
        phase = rng.uniform(0, np.pi, b2.REPS)
        rows = stored[damping, n]
        if not np.allclose([float(r["truth"]) for r in rows], truth, rtol=0, atol=1e-9):
            raise ValueError("Stored truths do not match the confirmatory stream")
        est = {}
        for rule, index in indices.items():
            row = selected[n][rule]
            times, counts = np.asarray(row["times"]), np.asarray(row["counts"])
            r = b2.EPS * np.exp(-2 * damping * times)
            child = np.random.default_rng(np.random.SeedSequence([*cz.CONFIRM_SEED, setting, index]))
            z = b2.moments(np.sqrt(child.chisquare(counts, size=(b2.REPS, len(counts)))),
                           child.standard_normal((b2.REPS, len(counts))),
                           child.chisquare(counts - 1, size=(b2.REPS, len(counts))), counts, r, phase, truth, times)
            est[rule] = b2.fit(z, times, b2.likelihood_weights(times, counts, b2.PLAN, False))
        # reproduction check of the baseline allocation rule
        err = est[CHECK_RULE] - truth
        ref = next(p for p in stored_perf if float(p["damping"]) == damping and int(p["cells_per_visit"]) == n
                   and p["rule"] == CHECK_RULE)
        hits = int(np.sum(np.abs(err) >= b2.REMOTE))
        if hits != int(ref["large_errors"]) or not np.isclose(np.mean(err**2), float(ref["mse"]), rtol=1e-9):
            raise ValueError(f"Reproduction check failed at damping {damping}, n {n}")
        for rule in NEW_RULES:
            error = est[rule] - truth
            failed = (np.abs(error) >= b2.REMOTE).astype(float)
            lo, hi = b2.bm.wilson(int(failed.sum()), b2.REPS)
            performance.append(dict(damping=damping, cells_per_visit=n, rule=rule, schedule=selected[n][rule]["ticks"],
                                    counts=json.dumps(selected[n][rule]["counts"]), trials=b2.REPS,
                                    large_errors=int(failed.sum()), large_error_rate=float(failed.mean()),
                                    wilson_low=lo, wilson_high=hi, mse=float(np.mean(error**2)),
                                    mse_mcse=float(np.std(error**2, ddof=1) / np.sqrt(b2.REPS))))
            for base in BASELINES:
                other = np.array([float(r[base]) for r in rows]) - truth
                d_le = failed - (np.abs(other) >= b2.REMOTE)
                d_se = error**2 - other**2
                ratio = float(np.mean(error**2) / np.mean(other**2))
                contrasts.append(dict(damping=damping, cells_per_visit=n, rule=rule, baseline=base,
                                      large_error_difference=float(d_le.mean()),
                                      large_error_mcse=float(d_le.std(ddof=1) / np.sqrt(b2.REPS)),
                                      mse_difference=float(d_se.mean()),
                                      mse_difference_mcse=float(d_se.std(ddof=1) / np.sqrt(b2.REPS)),
                                      mse_ratio=ratio))
        print(f"simulated damping {damping}, n {n} (baseline allocation rule reproduced exactly)", flush=True)
    return performance, contrasts


def main():
    start = time.time()
    selected, rows = select()
    b2.save_rows(RESULTS / "robust-allocation-selected.csv", rows)
    print(f"selection done ({time.time() - start:.0f} s)", flush=True)
    performance, contrasts = simulate(selected)
    b2.save_rows(RESULTS / "robust-allocation-performance.csv", performance)
    b2.save_rows(RESULTS / "robust-allocation-contrasts.csv", contrasts)
    for p in performance:
        print(f"d={p['damping']} n={p['cells_per_visit']:5d} {p['rule']:42s} {p['schedule']:8s} {p['counts']:28s} "
              f"LE={100 * p['large_error_rate']:6.2f}% MSE={p['mse']:.4g}")
    print(f"Total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
