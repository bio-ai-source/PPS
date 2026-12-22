"""Rotation-rate inference on a two-dimensional plane learned from high-dimensional cells.

Cells are y = U x + V f + e in p dimensions: U (p x 2, random orthonormal) carries the planar
rotating covariance x ~ N(0, a I + r_k Q(phi + w t_k)); f are three optional static nuisance
factors (variance tau^2 = 2, orthogonal to U); e ~ N(0, sigma_e^2 I_p) with sigma_e^2 = 0.25.
Configurations: 'A' (four-visit OU: r_k = 0.18 e^{-1.8 t_k}) and 'R' (RPE1-calibrated: r/a = 0.5,
no decay). Visits follow the four-visit designs; rates are uniform on [-2 pi, 2 pi].

The plane is learned without using the rate from the per-visit centred covariances:
    PCA      top two eigenvectors of the pooled within-visit covariance;
    dynamic  top two eigenvectors of sum_k (S_k - S_bar)^2, which removes static structure
             in expectation of S_k but is biased upwards by sampling noise, most in
             high-variance (nuisance) directions;
    cross-fitted dynamic  top two eigenvectors of the symmetrized
             sum_k (S1_k - S1_bar)(S2_k - S2_bar) from two disjoint halves of each visit,
             whose sampling-noise term has mean zero;
    split-sample dynamic  the cross-fitted plane learned from two quarters of each visit,
             with inference on the other half only, so that the plane is independent of the
             cells used for the rate (reference: the oracle plane with that half).
The first four methods project all cells, so a plane chosen for its apparent time variation
is not independent of the moments used for inference.
Orientation: a learned basis is defined only up to rotation and reflection, and a reflection
reverses the sign of the rate. We fix the handedness with two 'marker' features (the
coordinates with the largest loadings on U), as one would orient a cell-cycle plane by
named reporter genes; the true rate is defined in the same convention.

Per trial we record the rate estimate (fixed-envelope working likelihood on the projected
centred moments, 1,025-point grid), the projected branch-complete Gaussian set (ordered,
estimated means, nominal 95%), the largest principal angle to span(U) and reflections.

    python highdim_simulation.py [--trials 1000] [--workers 4]
"""
import argparse
import csv
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(HERE))
import pps  # noqa: E402
from mean_theory import DESIGNS  # noqa: E402

SEED = 551207
SIGMA_E2 = .25
TAU2 = 2.0
LIMIT = 2 * np.pi
GRID = np.linspace(-LIMIT, LIMIT, 1025)
CONFIGS = {"A": dict(budgets=(400, 1600)), "R": dict(budgets=(50, 200))}
DIMS = (20, 50, 200)
METHODS = ("oracle plane", "PCA plane", "dynamic plane", "cross-fitted dynamic plane",
           "split-sample dynamic plane", "oracle plane, half the cells")


def radii(config, times):
    if config == "A":
        return .18 * np.exp(-1.8 * times)
    return np.full(len(times), .5)


def basis(p, seed=1234):
    rng = np.random.default_rng([seed, p])
    G, _ = np.linalg.qr(rng.standard_normal((p, p)))
    U = G[:, :2].copy()
    markers = np.argsort(-np.linalg.norm(U, axis=1))[:2]
    if np.linalg.det(U[markers]) < 0:
        G[:, 1] *= -1
    return G, markers


def _transform(Gm, L2, sd):
    """L Gm L^T for L = blockdiag(L2, diag(sd[2:]))."""
    W = np.empty_like(Gm)
    W[2:, 2:] = Gm[2:, 2:] * np.outer(sd[2:], sd[2:])
    W[:2, 2:] = L2 @ (Gm[:2, 2:] * sd[None, 2:])
    W[2:, :2] = W[:2, 2:].T
    W[:2, :2] = L2 @ Gm[:2, :2] @ L2.T
    return W


def _wishart_standard(rng, p, df):
    """A A^T with A the Bartlett factor of a standard Wishart(I_p, df), df >= p."""
    A = np.tril(rng.standard_normal((p, p)), -1)
    A[np.diag_indices(p)] = np.sqrt(rng.chisquare(df - np.arange(p)))
    return A @ A.T


def scatter(rng, p, n, theta, a, r, nuisance):
    """Centred sample covariances (aligned basis) of n cells, of its two halves and of two quarters.

    Plane coordinates are 0 and 1, nuisance coordinates 2-4. Cells are split into a first
    half (itself two quarters Q1, Q2) and a second half H2. Scatters combine as
    W_H1 = W_Q1 + W_Q2 + u u^T and W = W_H1 + W_H2 + v v^T with independent Wishart pieces and
    u, v ~ N(0, Sigma), which reproduces the joint law of the centred scatters exactly.
    Returns S, S_H1, S_H2, S_Q1, S_Q2 (each scatter divided by its degrees of freedom).
    """
    var = np.full(p, SIGMA_E2)
    if nuisance:
        var[2:5] += TAU2
    plane = (a + SIGMA_E2) * np.eye(2) + r * np.array([[np.cos(2 * theta), np.sin(2 * theta)],
                                                       [np.sin(2 * theta), -np.cos(2 * theta)]])
    L2 = np.linalg.cholesky(plane)
    sd = np.sqrt(var)
    n1 = n // 2
    n2 = n - n1
    m1 = n1 // 2
    m2 = n1 - m1

    def gauss_vector():
        z = rng.standard_normal(p)
        v = z * sd
        v[:2] = L2 @ z[:2]
        return v

    if m1 - 1 >= p:
        Wq1 = _transform(_wishart_standard(rng, p, m1 - 1), L2, sd)
        Wq2 = _transform(_wishart_standard(rng, p, m2 - 1), L2, sd)
        u = gauss_vector()
        W1 = Wq1 + Wq2 + np.outer(u, u)
        W2 = _transform(_wishart_standard(rng, p, n2 - 1), L2, sd)
        v = gauss_vector()
        W = W1 + W2 + np.outer(v, v)
    else:
        Z = rng.standard_normal((n, p))
        X = Z * sd[None, :]
        X[:, :2] = Z[:, :2] @ L2.T

        def cs(rows):
            Y = rows - rows.mean(0)
            return Y.T @ Y
        W, W1, W2, Wq1, Wq2 = cs(X), cs(X[:n1]), cs(X[n1:]), cs(X[:m1]), cs(X[m1:n1])
    return W / (n - 1), W1 / (n1 - 1), W2 / (n2 - 1), Wq1 / (m1 - 1), Wq2 / (m2 - 1)


def top2(M):
    vals, vecs = np.linalg.eigh(M)
    return vecs[:, -2:][:, ::-1]


def orient(B, G, markers):
    """Fix handedness by the two marker features; returns the oriented basis (aligned coordinates)."""
    loadings = G[markers] @ B
    if np.linalg.det(loadings) < 0:
        B = B.copy()
        B[:, 1] *= -1
    return B


def traceless(S2):
    return (S2[0, 0] - S2[1, 1]) / 2 + 1j * S2[0, 1]


def estimate(Zc, times, n, r, a):
    c = (n - 1) * r / (a**2 - r**2)
    scores = np.abs((Zc * c) @ np.exp(-2j * np.outer(times, GRID)))
    i = int(np.argmax(scores))
    est = GRID[i]
    if 0 < i < len(GRID) - 1:
        left, centre, right = scores[i - 1], scores[i], scores[i + 1]
        denom = left + right - 2 * centre
        if denom < 0:
            est += np.clip((left - right) / (2 * denom), -.5, .5) * (GRID[1] - GRID[0])
    return est


def run_setting(args):
    config, p, n, nuisance, trials = args
    G, markers = basis(p)
    a = 1.0
    out = []
    for design, times in DESIGNS.items():
        r = radii(config, times)
        rng = np.random.default_rng([SEED, ord(config), p, n, int(nuisance)])   # common draws across designs
        rec = {m: dict(err=[], cover=[], angle=[], flip=[], width=[]) for m in METHODS}
        for _ in range(trials):
            w = rng.uniform(-LIMIT, LIMIT)
            phi = rng.uniform(0, np.pi)
            draws = [scatter(rng, p, n, phi + w * t, a, rk, nuisance) for t, rk in zip(times, r)]
            S, H1, H2, Q1, Q2 = ([d[j] for d in draws] for j in range(5))
            n_half = n - n // 2

            def cross_fit(A, B_):
                Abar, Bbar = sum(A) / len(A), sum(B_) / len(B_)
                c = sum((x - Abar) @ (y - Bbar) for x, y in zip(A, B_))
                return (c + c.T) / 2
            Sbar = sum(S) / len(S)
            # (basis, covariances used for inference, cells per visit used for inference)
            bases = {"oracle plane": (np.eye(p)[:, :2], S, n),
                     "PCA plane": (orient(top2(Sbar), G, markers), S, n),
                     "dynamic plane": (orient(top2(sum((Sk - Sbar) @ (Sk - Sbar) for Sk in S)), G, markers), S, n),
                     "cross-fitted dynamic plane": (orient(top2(cross_fit(H1, H2)), G, markers), S, n),
                     "split-sample dynamic plane": (orient(top2(cross_fit(Q1, Q2)), G, markers), H2, n_half),
                     "oracle plane, half the cells": (np.eye(p)[:, :2], H2, n_half)}
            for m, (B, covs, cells) in bases.items():
                proj = np.array([B.T @ Sk @ B for Sk in covs])
                Zc = np.array([traceless(P) for P in proj])
                est = estimate(Zc, times, cells, r, a + SIGMA_E2)
                sets = pps.gaussian_rate_set(times, np.full(4, cells), proj, (-LIMIT, LIMIT),
                                             estimated_means=True, ordered=True)
                rec[m]["err"].append(est - w)
                rec[m]["cover"].append(any(lo <= w <= hi for lo, hi in sets))
                rec[m]["width"].append(sum(hi - lo for lo, hi in sets))
                sv = np.linalg.svd(B[:2, :], compute_uv=False)
                rec[m]["angle"].append(np.degrees(np.arccos(np.clip(sv.min(), 0, 1))))
                rec[m]["flip"].append(np.linalg.det(B[:2, :]) < 0)
        for m in METHODS:
            err = np.array(rec[m]["err"])
            big = np.abs(err) >= np.pi / 2
            cov = np.array(rec[m]["cover"])
            out.append(dict(config=config, dimension=p, cells_per_visit=n, nuisance=nuisance, design=design,
                            method=m, trials=trials, large_errors=int(big.sum()), large_error_rate=big.mean(),
                            mse=float(np.mean(err**2)), mse_mcse=float(np.std(err**2, ddof=1) / np.sqrt(trials)),
                            median_abs_error=float(np.median(np.abs(err))),
                            coverage=cov.mean(), coverage_mcse=float(np.sqrt(cov.mean() * (1 - cov.mean()) / trials)),
                            median_set_length=float(np.median(rec[m]["width"])),
                            median_principal_angle_deg=float(np.median(rec[m]["angle"])),
                            q90_principal_angle_deg=float(np.quantile(rec[m]["angle"], .9)),
                            reflection_rate=float(np.mean(rec[m]["flip"]))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    settings = [(c, p, n, nu, args.trials) for c in CONFIGS for p in DIMS for n in CONFIGS[c]["budgets"]
                for nu in (False, True)]
    settings.sort(key=lambda s: -s[1])                      # heaviest first
    with Pool(args.workers) as pool:
        results = pool.map(run_setting, settings, chunksize=1)
    rows = [row for block in results for row in block]
    rows.sort(key=lambda r: (r["config"], r["dimension"], r["cells_per_visit"], r["nuisance"], r["design"], r["method"]))
    with (HERE / "results" / "highdim-performance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["design"] == "Targeted PPS":
            print(f"{r['config']} p={r['dimension']:3d} n={r['cells_per_visit']:4d} nuis={int(r['nuisance'])} "
                  f"{r['method']:13s} large {100*r['large_error_rate']:5.1f}% MSE {r['mse']:6.3f} "
                  f"cov {100*r['coverage']:5.1f}% angle {r['median_principal_angle_deg']:5.1f} refl {r['reflection_rate']:.3f}")


if __name__ == "__main__":
    main()
