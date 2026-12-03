"""Diagnose the interval-error MSE proxy and check the rigorous bounds against Monte Carlo noise.

1. For the schedules that PPS-risk (MSE) selected, list the local minima of Psi, their
   contributions to the predicted MSE and where the simulated large errors land.
2. Compare the interval-error prediction with the valley-filled Ziv-Zakai MSE
   (planning approximation) for all distinct schedules.
3. For every case where the rigorous large-error bound exceeds the simulated rate, give
   the exact Poisson-binomial tail probability of observing so few errors if the true
   rate equalled the bound.

    python design-benchmark-v2/diagnose_mse_proxy.py
"""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import binom, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criteria as cr  # noqa: E402

RESULTS = HERE / "results"
WIDTH, REMOTE, EPS = 4 * np.pi, np.pi / 2, .18


def rows(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(RESULTS / name, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def zz_mse_planning(times, q):
    h, _, logv = cr.zz_curves(times, q, WIDTH)
    integrand = h * np.exp(logv)
    return float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(h)) / WIDTH)


def main():
    out = []
    trials = rows("trials-v2.csv.gz")
    sel = rows("selected-schedules.csv")
    perf = rows("performance.csv")
    for rule, n, damping in (("PPS-risk (MSE)", 1600, .9), ("Robust PPS-risk", 6400, .9),
                             ("Classical window", 1600, .9), ("PPS-risk (LE)", 1600, .9)):
        s = next(r for r in sel if r["rule"] == rule and int(r["cells_per_visit"]) == n)
        times = np.array(json.loads(s["times"]))
        counts = np.array(json.loads(s["counts"]))
        r = cr.ou_radii(times, EPS, damping)
        q = counts * 4 * r**2 / (1 - r**2)
        hs, vs = cr.local_minima(times, q, WIDTH, 8193)
        weight = (WIDTH - hs) / (WIDTH / 2)
        contrib = weight * hs**2 * np.exp(log_ndtr(-np.sqrt(vs) / 2))
        _, _, risk = cr.risk_from_minima(hs, vs, cr.information(times, q), WIDTH, REMOTE)
        sub = [t for t in trials if float(t["damping"]) == damping and int(t["cells_per_visit"]) == n]
        err = np.array([float(t[f"{rule} | planning"]) - float(t["truth"]) for t in sub])
        truth = np.array([float(t["truth"]) for t in sub])
        big = np.abs(err) >= REMOTE
        sim = next(p for p in perf if p["rule"] == rule and int(p["cells_per_visit"]) == n
                   and float(p["damping"]) == damping and p["fit"] == "planning")
        out.append(f"\n{rule} {s['schedule']} n={n} damping={damping}: predicted MSE {risk:.4f} "
                   f"(1/I_e = {1 / cr.information(times, q):.4f}); ZZ planning MSE {zz_mse_planning(times, q):.4f}; "
                   f"simulated MSE {float(sim['mse']):.4f}, large errors {int(sim['large_errors'])}")
        for h, v, w, c in zip(hs, vs, weight, contrib):
            out.append(f"   minimum h = {h:7.4f} ({h / np.pi:5.3f} pi): Psi = {v:9.3f}, weight {w:6.4f}, "
                       f"MSE contribution {c:.3g}")
        if big.any():
            share = np.sum(err[big]**2) / np.sum(err**2)
            out.append(f"   large errors: |error| quantiles (5,50,95%) = "
                       f"{np.round(np.quantile(np.abs(err[big]), [.05, .5, .95]), 3)}; "
                       f"truth within pi/2 of a domain end in {np.mean(np.abs(np.abs(truth[big]) - 2 * np.pi) < np.pi / 2):.2f} "
                       f"of them; they carry {share:.1%} of the squared error")
    # 2. Interval-error vs ZZ planning MSE across distinct schedules (oracle parameters).
    proxy = rows("proxy-vs-simulated.csv")
    seen, ie, zz, sim = set(), [], [], []
    for r in proxy:
        s = next(x for x in sel if x["rule"] == r["rule"] and x["cells_per_visit"] == r["cells_per_visit"])
        key = (r["damping"], r["cells_per_visit"], r["schedule"], s["counts"])
        if key in seen:
            continue
        seen.add(key)
        times = np.array(json.loads(s["times"]))
        counts = np.array(json.loads(s["counts"]))
        rr = cr.ou_radii(times, EPS, float(r["damping"]))
        q = counts * 4 * rr**2 / (1 - rr**2)
        ie.append(float(r["oracle_MSE"]))
        zz.append(zz_mse_planning(times, q))
        sim.append(float(r["simulated_mse"]))
    ie, zz, sim = map(np.array, (ie, zz, sim))
    out.append(f"\nDistinct (schedule, setting) pairs: {len(sim)}")
    for name, pred in (("interval errors", ie), ("Ziv-Zakai (planning approx.)", zz)):
        ratio = pred / sim
        out.append(f"   {name}: Spearman {spearmanr(pred, sim).statistic:.3f}; median ratio {np.median(ratio):.3f}; "
                   f"ratio < 0.2 in {np.sum(ratio < .2)} pairs; worst ratio {ratio.min():.3g}")
    # 3. Rigorous large-error bound versus simulated counts.
    out.append("\nCases with rigorous large-error bound above the simulated rate (5,000 trials each):")
    worst = 1.0
    for r in proxy:
        b, p = float(r["bound_P_LE"]), float(r["simulated_large_error_rate"])
        if b > p + 1e-12:
            k = round(p * 5000)
            tail = binom.cdf(k, 5000, b)
            worst = min(worst, tail)
            out.append(f"   {r['rule']:34s} d={r['damping']:4s} n={r['cells_per_visit']:4s}: bound {b * 100:.4f}% "
                       f"(expected {b * 5000:.2f} errors), observed {k}; P(X <= {k}) = {tail:.3f}")
    out.append(f"   smallest tail probability: {worst:.3f}")
    text = "\n".join(out)
    (RESULTS / "diagnosis-mse-proxy.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
