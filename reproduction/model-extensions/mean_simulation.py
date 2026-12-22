"""Four-visit Gaussian benchmark with a rotating mean (four-visit OU geometry).

Rotating OU: dX = (-lambda I + w J) X dt + sqrt(2 lambda) dB, X_0 ~ N(m_0, I + eps Q_phi).
At visit k the n cells have mean c + mu_k u(psi + w t_k), mu_k = |m_0| e^{-lambda t_k}, and
covariance I + r_k Q(phi + w t_k), r_k = eps e^{-2 lambda t_k}. The mean direction psi and the
covariance axis phi are independent unknown phases. Each visit is summarized by its sample
mean and its centred scatter matrix (independent sufficient statistics), drawn exactly.

Estimators (1,025-point rate grid on [-2 pi, 2 pi] with quadratic refinement, as in the
four-visit benchmark; planning values equal the truth):
    covariance only        |sum_k c_k Zc_k e^{-2iwt_k}|, centred moments (offset invariant)
    mean, given centre     |sum_k d_k (M_k - c0) e^{-iwt_k}| with the given centre c0 = origin
    mean, centre estimated centre profiled by weighted least squares, known amplitudes
    joint (given / estimated centre)  sum of the covariance and mean profiles (independent phases)
Scenarios: clean; per-visit isotropic offsets with SD s x mu_0 (s = 0.25, 0.5, 1); a true
rotation centre at distance mu_0 from the given centre ('centre misspecified').

    python mean_simulation.py            # writes results/mean-simulation-*.csv
"""
import csv
import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mean_theory import DESIGNS, matched_mean_level  # noqa: E402

SEED = 914061
REPS = 5000
EPS, DAMPING, A = .18, .9, 1.0
LIMIT = 2 * np.pi
GRID = np.linspace(-LIMIT, LIMIT, 1025)
BUDGETS = (400, 1600)
LEVELS = {"matched": 1.0, "mean-dominant": 10.0}       # ratio of mean to covariance local information
SCENARIOS = (("clean", 0.0, False), ("offsets 0.25", .25, False), ("offsets 0.5", .5, False),
             ("offsets 1", 1.0, False), ("centre misspecified", 0.0, True))
# 'given centre' estimators use the origin as the rotation centre: correct in the first four
# scenarios, wrong by mu_0 in the last. 'centre estimated' estimators profile the centre.
ESTIMATORS = ("covariance only", "mean, given centre", "mean, centre estimated",
              "joint, given centre", "joint, centre estimated")
CENTRE_DIRECTION = np.array([.8, -.6])


def wilson(k, n):
    p, z = k / n, norm.ppf(.975)
    d = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    rad = z / d * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return mid - rad, mid + rad


def argmax_refined(scores):
    """Grid argmax with the benchmark's tie rule and quadratic refinement."""
    spacing = GRID[1] - GRID[0]
    maxima = scores.max(axis=1)
    ix = (scores >= maxima[:, None] - 1e-12 * np.abs(maxima)[:, None]).argmax(axis=1)
    est = GRID[ix].copy()
    rows = np.flatnonzero((ix > 0) & (ix < len(GRID) - 1))
    if len(rows):
        c = ix[rows]
        left, centre, right = scores[rows, c - 1], scores[rows, c], scores[rows, c + 1]
        denom = left + right - 2 * centre
        offset = np.where(denom < 0, (left - right) / (2 * np.where(denom < 0, denom, -1)), 0.)
        est[rows] += np.clip(offset, -.5, .5) * spacing
    return est


def profiles(times, n, mu, r, Zc, M, centre_known):
    """Return the five profile-likelihood score matrices (trials x grid)."""
    w = n / A
    c = (n - 1) * r / (A**2 - r**2)
    d = n * mu / A
    e2 = np.exp(-2j * np.outer(times, GRID))           # K x G
    e1 = np.exp(-1j * np.outer(times, GRID))
    cov = np.abs((Zc * c) @ e2)
    mean_known = np.abs(((M - centre_known) * d) @ e1)
    # centre profiled: e_k(w) = mu_k e^{i w t_k}; weighted centring with equal weights w
    ek = mu[:, None] * np.exp(1j * np.outer(times, GRID))            # K x G
    ek_t = ek - ek.mean(axis=0, keepdims=True)
    Mt = M - M.mean(axis=1, keepdims=True)
    cross = np.abs(Mt @ np.conj(ek_t)) * w
    penalty = .5 * w * np.sum(np.abs(ek_t)**2, axis=0)
    mean_est = cross - penalty[None, :]
    return {"covariance only": cov, "mean, given centre": mean_known, "mean, centre estimated": mean_est,
            "joint, given centre": cov + mean_known, "joint, centre estimated": cov + mean_est}


def simulate():
    perf, paired = [], []
    blocks = [(lvl, n) for lvl in LEVELS for n in BUDGETS]
    seeds = np.random.SeedSequence(SEED).spawn(len(blocks))
    for (level, n), seed in zip(blocks, seeds):
        mu0 = matched_mean_level(ratio=LEVELS[level])
        rng = np.random.default_rng(seed)
        truth = rng.uniform(-LIMIT, LIMIT, REPS)
        psi = rng.uniform(0, 2 * np.pi, REPS)
        phi = rng.uniform(0, np.pi, REPS)
        u = np.sqrt(rng.chisquare(n - 1, (REPS, 4)))
        v = rng.standard_normal((REPS, 4))
        wchi = rng.chisquare(n - 2, (REPS, 4))
        xi = rng.standard_normal((REPS, 4, 2))
        eta = rng.standard_normal((REPS, 4, 2))
        for design, times in DESIGNS.items():
            r = EPS * np.exp(-2 * DAMPING * times)
            mu = mu0 * np.exp(-DAMPING * times)
            axis = phi[:, None] + truth[:, None] * times
            Zc = (((A + r) * u**2 - (A - r) * (v**2 + wchi)) / 2 + 1j * np.sqrt(A**2 - r**2) * u * v) / (n - 1)
            Zc = Zc * np.exp(2j * axis)
            noise = np.exp(1j * axis) * (np.sqrt(A + r) * xi[..., 0] + 1j * np.sqrt(A - r) * xi[..., 1]) / np.sqrt(n)
            signal = mu * np.exp(1j * (psi[:, None] + truth[:, None] * times))
            cov_reference = None
            for scenario, s, moved in SCENARIOS:
                centre = mu0 * complex(*CENTRE_DIRECTION) if moved else 0j
                M = centre + signal + noise + s * mu0 * (eta[..., 0] + 1j * eta[..., 1])
                failed = {}
                for start in range(0, REPS, 250):
                    sl = slice(start, start + 250)
                    sc = profiles(times, n, mu, r, Zc[sl], M[sl], 0j)   # the given centre is the origin
                    for est_name, scores in sc.items():
                        failed.setdefault(est_name, []).append(argmax_refined(scores))
                for est_name in ESTIMATORS:
                    est = np.concatenate(failed[est_name])
                    err = est - truth
                    if est_name == "covariance only":
                        if cov_reference is None:
                            cov_reference = est
                        elif not np.array_equal(est, cov_reference):
                            raise AssertionError("Covariance-only estimates changed with the mean scenario")
                    big = np.abs(err) >= np.pi / 2
                    lo, hi = wilson(big.sum(), REPS)
                    perf.append(dict(mean_level=level, mu0=round(mu0, 6), cells_per_visit=n, scenario=scenario,
                                     offset_sd_over_mu0=s, centre_offset=moved, design=design, estimator=est_name,
                                     trials=REPS, large_errors=int(big.sum()), large_error_rate=big.mean(),
                                     wilson_low=lo, wilson_high=hi, mse=float(np.mean(err**2)),
                                     mse_mcse=float(np.std(err**2, ddof=1) / np.sqrt(REPS)),
                                     median_abs_error=float(np.median(np.abs(err)))))
                    failed[est_name] = (big.astype(float), err**2)
                base_big, base_sq = failed["covariance only"]
                for est_name in ESTIMATORS[1:]:
                    big, sq = failed[est_name]
                    diff = big - base_big
                    dsq = sq - base_sq
                    paired.append(dict(mean_level=level, cells_per_visit=n, scenario=scenario, design=design,
                                       estimator=est_name, comparator="covariance only",
                                       large_error_difference=diff.mean(),
                                       large_error_mcse=diff.std(ddof=1) / np.sqrt(REPS),
                                       mse_difference=dsq.mean(), mse_mcse=dsq.std(ddof=1) / np.sqrt(REPS)))
        print(f"finished {level} n={n}", flush=True)
    return perf, paired


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    perf, paired = simulate()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    save(out / "mean-simulation-performance.csv", perf)
    save(out / "mean-simulation-paired.csv", paired)
    for row in perf:
        if row["cells_per_visit"] == 1600 and row["scenario"] in ("clean", "offsets 0.5", "centre misspecified"):
            print(f"{row['mean_level']:13s} {row['scenario']:19s} {row['design']:18s} {row['estimator']:24s} "
                  f"large {100*row['large_error_rate']:6.2f}%  MSE {row['mse']:7.3f}")
