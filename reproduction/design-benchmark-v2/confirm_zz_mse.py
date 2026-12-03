"""Confirmatory run for the Ziv-Zakai MSE criterion on fresh, independent draws.

The interval-error MSE proxy (PPS-risk (MSE)) weights a near-alias at the edge of the
rate domain (h -> 2W) by zero, and its optimizer selected schedules whose simulated
MSE was 16-70 times the prediction (diagnosis-mse-proxy.txt). The valley-filled
Ziv-Zakai MSE does not have this blind spot. Because that diagnosis used the
evaluation draws, the Ziv-Zakai rules are selected here from planning values only and
compared with the key rules on NEW draws (independent seeds), so that no rule is
judged on the draws that motivated it.

    python design-benchmark-v2/confirm_zz_mse.py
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
import benchmark_v2 as b2       # noqa: E402
import criteria as cr           # noqa: E402
import rpe1_calibrated as rb    # noqa: E402

RESULTS = HERE / "results"
CONFIRM_SEED = (b2.SEED, 3)
CONFIRM_SEED_B = rb.SEED_B + 1
EXISTING = ("Equal visits", "Equal-6", "Classical window", "Classical mirror", "PowerCHORD",
            "Saunders geometric", "PPS", "PPS-risk (LE)", "Robust PPS-risk (LE)", "PPS-risk (LE) + allocation",
            "PPS-risk (MSE)")
NEW = ("PPS-risk (MSE, ZZ)", "Robust PPS-risk (MSE, ZZ)", "PPS-risk (MSE, ZZ) + allocation")
RULES = EXISTING + NEW
BASELINES = ("Equal visits", "Equal-6", "Classical window", "Classical mirror", "PowerCHORD",
             "Saunders geometric", "PPS-risk (MSE)")


def _zz_task(args):
    damping, ticks = args
    times = b2.lattice_times(ticks)
    return (damping, ticks), cr.zz_mse_scales(times, b2.per_cell(times, damping), b2.WIDTH, b2.BUDGETS)


def _alloc_task(ticks):
    times = b2.lattice_times(ticks)
    cell = b2.per_cell(times, b2.PLAN)
    totals = tuple(4 * n for n in b2.BUDGETS)
    return ticks, [(tuple(f), cr.zz_mse_scales(times, f * cell, b2.WIDTH, totals)) for f in b2._simplex()]


def refine(ticks, start, total):
    times = b2.lattice_times(ticks)
    cell = b2.per_cell(times, b2.PLAN)
    g = (np.asarray(start) - b2.MIN_SHARE) / (1 - 4 * b2.MIN_SHARE)

    def loss(y):
        return float(np.log(cr.zz_mse_scales(times, b2._fractions(y) * cell, b2.WIDTH, (total,))[0]))

    res = minimize(loss, np.log(np.maximum(g, 1e-4)), method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-5, maxiter=400))
    return b2._fractions(res.x), float(res.fun)


def select_config_a():
    with Pool(b2.WORKERS) as pool:
        zz = dict(pool.map(_zz_task, [(d, p) for d in b2.SWEEP for p in b2.PLACEMENTS], chunksize=40))
        coarse = dict(pool.map(_alloc_task, b2.PLACEMENTS, chunksize=4))
    existing = list(csv.DictReader(open(RESULTS / "selected-schedules.csv", newline="", encoding="utf-8")))
    selected = {}
    for i, n in enumerate(b2.BUDGETS):
        rows = {}
        for rule in EXISTING:
            r = next(x for x in existing if x["rule"] == rule and int(x["cells_per_visit"]) == n)
            times = json.loads(r["times"])
            counts = json.loads(r["counts"])
            if len(times) == 4:
                rows[rule] = b2.design(rule, n, (round(times[1] * 24), round(times[2] * 24)), counts=counts)
            else:
                rows[rule] = b2.design(rule, n, times=np.arange(len(times)) / (len(times) - 1), counts=counts)
        plan = {p: zz[b2.PLAN, p][i] for p in b2.PLACEMENTS}
        rows["PPS-risk (MSE, ZZ)"] = b2.design("PPS-risk (MSE, ZZ)", n, min(b2.PLACEMENTS, key=lambda p: (plan[p], p)))
        best = {d: min(zz[d, p][i] for p in b2.PLACEMENTS) for d in b2.SWEEP}
        regret = {p: max(zz[d, p][i] / best[d] for d in b2.SWEEP) for p in b2.PLACEMENTS}
        rows["Robust PPS-risk (MSE, ZZ)"] = b2.design("Robust PPS-risk (MSE, ZZ)", n,
                                                      min(b2.PLACEMENTS, key=lambda p: (regret[p], p)))
        scored = sorted(((np.log(v[i]), p, f) for p in b2.PLACEMENTS for f, v in coarse[p]), key=lambda s: (s[0], s[1]))
        candidates, seen = [], set()
        for _, p, f in scored:
            if p not in seen:
                seen.add(p)
                candidates.append((p, f))
            if len(candidates) == 5:
                break
        refined = [(refine(p, f, 4 * n), p) for p, f in candidates]
        (fractions, _), p = min(refined, key=lambda item: (item[0][1], item[1]))
        rows["PPS-risk (MSE, ZZ) + allocation"] = b2.design("PPS-risk (MSE, ZZ) + allocation", n, p,
            counts=b2.round_counts(fractions, 4 * n, int(np.ceil(0.1 * n))), fractions=fractions)
        selected[n] = rows
    return selected


def simulate_config_a(selected):
    seeds = np.random.SeedSequence(list(CONFIRM_SEED)).spawn(len(b2.DAMPINGS) * len(b2.BUDGETS))
    aggregate, contrasts, trial_rows = [], [], []
    for setting, (damping, n) in enumerate((d, n) for d in b2.DAMPINGS for n in b2.BUDGETS):
        rng = np.random.default_rng(seeds[setting])
        truth = rng.uniform(-b2.LIMIT, b2.LIMIT, b2.REPS)
        phase = rng.uniform(0, np.pi, b2.REPS)
        u = np.sqrt(rng.chisquare(n, size=(b2.REPS, 4)))
        v = rng.standard_normal((b2.REPS, 4))
        w = rng.chisquare(n - 1, size=(b2.REPS, 4))
        est, shared = {}, {}
        for index, rule in enumerate(RULES):
            row = selected[n][rule]
            times, counts = np.asarray(row["times"]), np.asarray(row["counts"])
            equal4 = len(times) == 4 and bool(np.all(counts == n))
            r = b2.EPS * np.exp(-2 * damping * times)
            if equal4:
                z = b2.moments(u, v, w, n, r, phase, truth, times)
            else:
                child = np.random.default_rng(np.random.SeedSequence([*CONFIRM_SEED, setting, index]))
                z = b2.moments(np.sqrt(child.chisquare(counts, size=(b2.REPS, len(counts)))),
                               child.standard_normal((b2.REPS, len(counts))),
                               child.chisquare(counts - 1, size=(b2.REPS, len(counts))), counts, r, phase, truth, times)
            shared[rule] = equal4
            est[rule] = b2.fit(z, times, b2.likelihood_weights(times, counts, b2.PLAN, equal4))
        failed = {}
        for rule in RULES:
            error = est[rule] - truth
            failed[rule] = (np.abs(error) >= b2.REMOTE).astype(float)
            hits = int(failed[rule].sum())
            lo, hi = b2.bm.wilson(hits, b2.REPS)
            aggregate.append(dict(damping=damping, cells_per_visit=n, rule=rule, schedule=selected[n][rule]["ticks"],
                                  counts=json.dumps(selected[n][rule]["counts"]), trials=b2.REPS, large_errors=hits,
                                  large_error_rate=hits / b2.REPS, wilson_low=lo, wilson_high=hi,
                                  mse=float(np.mean(error**2)),
                                  mse_mcse=float(np.std(error**2, ddof=1) / np.sqrt(b2.REPS)),
                                  median_abs_error=float(np.median(np.abs(error)))))
        for left in NEW + ("PPS-risk (LE)", "Robust PPS-risk (LE)", "PPS-risk (LE) + allocation"):
            for right in BASELINES:
                d_le = failed[left] - failed[right]
                d_se = (est[left] - truth)**2 - (est[right] - truth)**2
                contrasts.append(dict(damping=damping, cells_per_visit=n, pps_rule=left, baseline=right,
                                      paired_scatter=shared[left] and shared[right],
                                      large_error_difference=float(d_le.mean()),
                                      large_error_mcse=float(d_le.std(ddof=1) / np.sqrt(b2.REPS)),
                                      mse_difference=float(d_se.mean()),
                                      mse_difference_mcse=float(d_se.std(ddof=1) / np.sqrt(b2.REPS))))
        for i in range(b2.REPS):
            trial_rows.append([damping, n, i, truth[i]] + [est[rule][i] for rule in RULES])
        print(f"Confirmatory draws: damping {damping}, n {n}", flush=True)
    with gzip.open(RESULTS / "confirm-trials.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["damping", "cells_per_visit", "replicate", "truth", *RULES])
        writer.writerows(trial_rows)
    return aggregate, contrasts


def config_b():
    """Ziv-Zakai MSE choice of the middle visit and fresh RPE1-calibrated draws."""
    angle, gap = rb.profile()
    rows, _, _ = rb.select(gap)
    js = range(1, rb.FRAMES)
    zz = {j: cr.zz_mse_scales(rb.visit_times(j), rb.per_cell(gap, j)[1], rb.WIDTH, rb.BUDGETS, rb.ZZ_GRID) for j in js}
    for i, n in enumerate(rb.BUDGETS):
        rows[n]["PPS-risk (MSE, ZZ)"] = int(min(js, key=lambda j: (zz[j][i], j)))
    original = rb.SEED_B
    rules_backup = rb.RULES
    try:
        rb.SEED_B = CONFIRM_SEED_B
        rb.RULES = rules_backup + ("PPS-risk (MSE, ZZ)",)
        results = rb.RESULTS
        rb.RESULTS = RESULTS / "confirm-b"
        rb.RESULTS.mkdir(exist_ok=True)
        aggregate, contrasts = rb.simulate(gap, rows)
    finally:
        rb.SEED_B, rb.RULES, rb.RESULTS = original, rules_backup, results
    return rows, aggregate, contrasts


def main():
    start = time.time()
    selected = select_config_a()
    rows = []
    for n in b2.BUDGETS:
        for rule in RULES:
            r = selected[n][rule]
            times = np.asarray(r["times"])
            q = np.asarray(r["counts"]) * b2.per_cell(times, b2.PLAN)
            rows.append(dict(rule=rule, cells_per_visit=n, schedule=r["ticks"], counts=json.dumps(r["counts"]),
                             zz_mse_planning=cr.zz_mse_scales(times, q, b2.WIDTH, (1.0,))[0],
                             interval_error_mse_planning=cr.risk_proxy(times, q, b2.WIDTH, b2.REMOTE)["R"]))
    b2.save_rows(RESULTS / "confirm-selected.csv", rows)
    print(f"Selection done in {time.time() - start:.0f} s", flush=True)
    aggregate, contrasts = simulate_config_a(selected)
    b2.save_rows(RESULTS / "confirm-performance.csv", aggregate)
    b2.save_rows(RESULTS / "confirm-paired-contrasts.csv", contrasts)
    rows_b, agg_b, con_b = config_b()
    b2.save_rows(RESULTS / "confirm-config-b-performance.csv", agg_b)
    b2.save_rows(RESULTS / "confirm-config-b-paired-contrasts.csv", con_b)
    (RESULTS / "confirm-meta.json").write_text(json.dumps(dict(seed=list(CONFIRM_SEED), seed_b=CONFIRM_SEED_B,
        config_b_selected={str(n): rows_b[n] for n in rb.BUDGETS}), indent=1))
    for a in aggregate:
        if a["rule"] in NEW or a["rule"] in ("Classical window", "PowerCHORD", "PPS-risk (LE)", "Equal-6", "PPS-risk (MSE)"):
            print(f"d={a['damping']} n={a['cells_per_visit']:5d} {a['rule']:32s} {a['schedule']:8s} "
                  f"LE={100 * a['large_error_rate']:6.2f}% MSE={a['mse']:.4g}")
    for a in agg_b:
        print(f"B n={a['cells_per_visit']:3d} {a['rule']:26s} j={a['middle_frame']:2d} LE={100 * a['large_error_rate']:6.2f}% "
              f"MSE={a['mse_deg2_h2']:.4g}")
    print(f"Total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
