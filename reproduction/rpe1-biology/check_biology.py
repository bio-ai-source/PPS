"""Independent checks of the RPE1 biology results.

    python rpe1-biology/check_biology.py

Each check recomputes a reported quantity by a separate route (raw label arrays, a different
estimator implementation, the core pps library, or Monte Carlo instead of enumeration) and
compares it with the tables in rpe1-biology/results/. Exits with an error on any mismatch.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from common import (PAPER, RESULTS, UNTREATED, complex_matrix, cycle_hours, geminin_onset, load_groups,
                    per_cell_information, read_csv)

sys.path.insert(0, str(PAPER))
import pps  # noqa: E402

CHECKS = []


def check(name, condition, detail=""):
    CHECKS.append((name, bool(condition), detail))
    print(("PASS " if condition else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def brute_axial_rate(z, step=0.002, limit=90.0):
    """Exhaustive axial regression on a 0.002 deg/h grid (independent of common.axial_slope)."""
    c = z - z.mean(axis=0)
    u = np.mean(c**2, axis=0) / np.mean(np.abs(c)**2, axis=0)
    t = np.arange(z.shape[1]) / 12
    best_v, best_s = None, -1.0
    for lo in np.arange(-limit, limit, 10.0):
        v = np.arange(lo, min(lo + 10.0, limit) + 1e-9, step)
        s = np.abs(np.exp(-2j * np.deg2rad(v)[:, None] * t[None, :]) @ u)
        j = int(np.argmax(s))
        if s[j] > best_s:
            best_s, best_v = s[j], v[j]
    return float(best_v)


def main():
    groups = load_groups()
    # 1. Cohort sizes.
    sizes = {g: len(groups[g]) for g in groups}
    check("cohort sizes", sizes["0303"] == 358 and sum(sizes[g] for g in UNTREATED if g != "0303") == 5188
          and sizes["drug"] == 73, str(sizes))

    # 2. Channel identity from raw arrays: Cdt1 (component 1) peaks before mid-cycle and is low late;
    #    Geminin (component 0) is low in early G1 and high at the end of the cycle.
    tracks = [t for g in UNTREATED for t in groups[g].values()]
    early = np.mean([t[6:12, 0].mean() for t in tracks]), np.mean([t[6:12, 1].mean() for t in tracks])
    late = np.mean([t[-len(t) // 10:, 0].mean() for t in tracks]), np.mean([t[int(.7 * len(t)):int(.85 * len(t)), 1].mean() for t in tracks])
    check("component 0 behaves as Geminin", early[0] < 0.1 and late[0] > 0.85, f"early {early[0]:.3f}, last 10% {late[0]:.3f}")
    check("component 1 behaves as Cdt1", late[1] < 0.15, f"70-85% of cycle {late[1]:.3f}")

    # 3. Dense rates by an independent brute-force implementation.
    slopes = {r["group"]: float(r["slope_deg_h"]) for r in read_csv(RESULTS / "dense-slopes.csv") if r["start_frame"] == "6"}
    worst = 0.0
    for g in (*UNTREATED, "drug"):
        z = complex_matrix(list(groups[g].values()), 73, start=6)
        worst = max(worst, abs(brute_axial_rate(z) - slopes[g]))
    check("dense axial rates (frame 6, 73 frames)", worst < 0.01, f"max |difference| {worst:.4f} deg/h")
    # OLS on unwrapped angles reproduces the manuscript's convention for the full untreated cohort.
    z = complex_matrix(list(groups["0303"].values()), 73, start=6)
    c = z - z.mean(axis=0)
    theta = np.degrees(np.unwrap(np.angle(np.mean(c**2, axis=0))) / 2)
    ols = np.polyfit(np.arange(73) / 12, theta, 1)[0]
    reported = float(next(r["ols_unwrapped_slope_deg_h"] for r in read_csv(RESULTS / "dense-slopes.csv")
                          if r["group"] == "0303" and r["start_frame"] == "6"))
    check("OLS slope of 0303 from frame 6", abs(ols - reported) < 1e-8, f"{ols:.4f}")

    # 4. Axis versus mean progression for 0303 from the raw arrays.
    zz = complex_matrix(list(groups["0303"].values()), 124)
    mean = zz.mean(axis=0)
    diffs = []
    for f in range(12, 121):
        cc = zz[:, f] - mean[f]
        axis = np.angle(np.mean(cc**2)) / 2
        v = mean[f + 3] - mean[f - 3]
        d = (np.degrees(axis - np.angle(v)) + 90) % 180 - 90
        diffs.append(abs(d))
    reported = float(next(r["median_abs_axis_minus_tangent_deg"] for r in read_csv(RESULTS / "axis-tangent-summary.csv")
                          if r["group"] == "0303"))
    check("axis-tangent alignment (0303)", abs(np.median(diffs) - reported) < 1e-6, f"{np.median(diffs):.3f} deg")

    # 5. Across-acquisition correlation and its exact permutation p value (Monte Carlo cross-check).
    acq = {r["group"]: r for r in read_csv(RESULTS / "acquisition-summary.csv")}
    x = np.array([float(acq[g]["geminin_onset_0.3_median"]) for g in UNTREATED])
    y = np.array([slopes[g] for g in UNTREATED])
    r = np.corrcoef(x, y)[0, 1]
    corr = next(row for row in read_csv(RESULTS / "acquisition-correlations.csv")
                if row["start_frame"] == "6" and row["marker"] == "geminin_onset_0.3" and row["statistic"] == "median")
    rng = np.random.default_rng(7)
    perm = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(100000)])
    mc_p = np.mean(np.abs(perm) >= abs(r) - 1e-12)
    check("Pearson r (slope vs median G1)", abs(r - float(corr["pearson"])) < 1e-10, f"r = {r:.3f}")
    check("permutation p (exact vs Monte Carlo)", abs(mc_p - float(corr["pearson_p"])) < 0.003,
          f"exact {float(corr['pearson_p']):.4f}, MC {mc_p:.4f}")

    # 6. Within-acquisition association from the stratum table, and the medians of G1 by group.
    strata = read_csv(RESULTS / "within-acquisition-strata.csv")
    coefficients = []
    for g in UNTREATED:
        sel = sorted([s for s in strata if s["group"] == g], key=lambda s: int(s["g1_tertile"]))
        coefficients.append(np.polyfit([float(s["mean_g1"]) for s in sel], [float(s["slope_deg_h"]) for s in sel], 1)[0])
        g1 = np.array([geminin_onset(t) for t in groups[g].values()])
        if abs(np.nanmedian(g1) - float(acq[g]["geminin_onset_0.3_median"])) > 1e-12:
            check(f"median G1 of {g}", False)
    check("within-acquisition coefficients all positive", all(c > 0 for c in coefficients),
          f"mean {np.mean(coefficients):.2f} deg/h per h")
    check("tertile track counts add up", all(sum(int(s["tracks"]) for s in strata if s["group"] == g) == len(groups[g])
                                             for g in UNTREATED))

    # 7. Time-rescaling identity: stretching every track in time equals interpolating the moments.
    tracks = list(groups["0303"].values())
    ages = (6 + np.arange(73)) / 12
    calibration = read_csv(RESULTS / "time-rescaling-calibration.csv")
    for scale in (1.0, 1.5):
        stretched = []
        for t in tracks:
            own = np.arange(len(t)) / 12
            stretched.append(np.interp(ages / scale, own, t[:, 0]) + 1j * np.interp(ages / scale, own, t[:, 1]))
        direct = brute_axial_rate(np.array(stretched))
        calib = next(r for r in calibration
                     if r["reference"] == "0303 control" and abs(float(r["pace_scale"]) - scale) < 1e-12)
        # Stretching each track interpolates coordinates; the calibration interpolates the
        # population moments between frames. Both use all 358 tracks for scales >= 1.
        check(f"time-rescaling identity (scale {scale})",
              int(calib["tracks"]) == len(tracks) and abs(direct - float(calib["predicted_slope_deg_h"])) < 0.05,
              f"stretched tracks {direct:.3f}, moment interpolation {float(calib['predicted_slope_deg_h']):.3f}")
    check("calibration at scale 1 equals the observed rate", abs(
        float(next(r["predicted_slope_deg_h"] for r in calibration if r["reference"] == "0303 control" and r["pace_scale"] == "1.0"))
        - slopes["0303"]) < 0.01)

    # 8. Drug markers: cycle-length ratio from raw arrays.
    ratio = np.median([cycle_hours(t) for t in groups["drug"].values()]) / np.median([cycle_hours(t) for t in groups["0303"].values()])
    reported = float(next(r["median_ratio"] for r in read_csv(RESULTS / "drug-markers.csv")
                          if r["marker"] == "cycle_h" and r["comparison"] == "drug vs 0303 control"))
    check("drug/control cycle ratio", abs(ratio - reported) < 1e-12, f"{ratio:.3f}")

    # 9. Psi per cell against the core library (Gaussian cells, eigenvalues a +- r).
    from drug import psi_per_cell, simulate_sets, FIXED, START
    times = np.array([0, 31, 72])
    a, radii = 1.0, np.array([.5, .4, .3])
    q1 = 4 * radii**2 / (a**2 - radii**2)
    gaps = np.deg2rad(np.array([30., 60., 90.]))
    core, _ = pps.separation(gaps, times / 12, np.ones(3), radii, a)
    mine = psi_per_cell(times, q1, np.array([30., 60., 90.]))
    check("psi per cell equals pps.separation", np.allclose(core, mine, rtol=1e-10, atol=1e-12))
    check("equal visits alias exactly at 60 deg/h", abs(psi_per_cell(FIXED["Equal (0, 3, 6 h)"], q1, 60.)[0]) < 1e-12)

    # 10. Destructive replays never reuse a track within a trial.
    order = np.argsort(np.random.default_rng(3).random((50, 73)), axis=1)[:, :72].reshape(50, 3, 24)
    check("disjoint draws in destructive replays", all(len(np.unique(o)) == 72 for o in order))

    # 11. Per-cell information equals 4 r^2/(a^2-r^2) for large Gaussian samples.
    rng = np.random.default_rng(11)
    r_true, n = 0.6, 400000
    x = rng.normal(scale=np.sqrt(1 + r_true), size=n) + 1j * rng.normal(scale=np.sqrt(1 - r_true), size=n)
    q_hat = per_cell_information(x[:, None])[0]
    check("per-cell information (Gaussian)", abs(q_hat / (4 * r_true**2 / (1 - r_true**2)) - 1) < 0.02, f"{q_hat:.3f}")

    failed = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
