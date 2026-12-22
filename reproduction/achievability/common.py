"""Shared model, data generation and statistics for the achievability analyses.

Setting (main-text Fig. 3): planar Gaussian snapshots with isotropic variance a = 1
(sigma^2 = 0), anisotropy r_k = epsilon exp(-2 lambda t_k) with epsilon = 0.20 and
lambda = 1, n_k cells per visit, rate domain Omega = [-pi, pi] (half-width W = pi),
truth 3 pi / 4 and rival -pi / 4 (difference h = pi).

For a visit with ordered covariance eigenvalues a +- r and major axis theta, the
complex traceless second moment Z = (2n)^{-1} sum_i (y_i1 + i y_i2)^2 equals
Ztilde exp(2 i theta), where Ztilde is the same statistic computed in the eigenbasis.
Ztilde is drawn exactly through the Bartlett decomposition of the 2 x 2 Wishart
scatter. With known radial parameters, the angle-dependent part of the log
likelihood is

    l(w, phi) = Re[exp(-2 i phi) X(w)],   X(u) = sum_k c_k Z_k exp(-2 i u t_k),
    c_k = n_k r_k / (a^2 - r_k^2),

so the phase-maximized (profile) log likelihood is |X(u)| and the phase-integrated
likelihood is proportional to I0(|X(u)|).
"""
import csv
import os
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np
from scipy.special import i0e
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RESULTS = HERE / "results"

A = 1.0
EPSILON, DAMPING = 0.20, 1.0
N_CELLS = 8000
W = np.pi                          # half-width of Omega = [-pi, pi]
DOMAIN = (-np.pi, np.pi)
TRUTH, RIVAL = 0.75 * np.pi, -0.25 * np.pi
H = TRUTH - RIVAL                  # = pi
PHASE = 0.23
ALPHA = 0.05
NAMED = {"Regular": (0.0, 0.50, 1.00), "Near alias": (0.0, 1.00, 1.01),
         "Nonuniform": (0.0, 0.29, 0.73)}

# d-lattice for the profile-likelihood statistic: |d| <= 2W with spacing 2W/2048,
# symmetric and containing d = 0. The same lattice and the same refinement are used
# in calibration and in application.
LATTICE_HALF_POINTS = 2048
D_LATTICE = np.linspace(-2 * W, 2 * W, 2 * LATTICE_HALF_POINTS + 1)
TOP_CANDIDATES = 4


def radii(times, epsilon=EPSILON, damping=DAMPING):
    return epsilon * np.exp(-2 * damping * np.asarray(times, dtype=float))


def weights(times, counts, a=A, epsilon=EPSILON, damping=DAMPING):
    """Likelihood weights c_k = n_k r_k / (a^2 - r_k^2) for known radial parameters."""
    r = radii(times, epsilon, damping)
    return np.asarray(counts, dtype=float) * r / (a * a - r * r)


def angular_information(times, counts, a=A, epsilon=EPSILON, damping=DAMPING):
    r = radii(times, epsilon, damping)
    return 4 * np.asarray(counts, dtype=float) * r**2 / (a * a - r * r)


def psi(h, times, counts, **kwargs):
    """Phase-profiled separation Psi(h) (twice the closest-law KL divergence)."""
    t = np.asarray(times, dtype=float)
    q = angular_information(t, counts, **kwargs)
    h = np.atleast_1d(np.asarray(h, dtype=float))
    numerator = np.zeros_like(h)
    for k in range(len(t)):
        for l in range(k):
            numerator += 2 * q[k] * q[l] * np.sin(h * (t[k] - t[l]))**2
    modulus = np.abs(np.exp(2j * h[:, None] * t[None, :]) @ q)
    return numerator / (q.sum() + modulus)


def tv_cap(psi_value, alpha=ALPHA):
    """Theorem 2 cap alpha + d(h) on the exclusion probability of any honest set."""
    return np.minimum(1.0, alpha + np.sqrt(-np.expm1(-np.asarray(psi_value) / 4)))


def load_schedules():
    """The 88 simulated schedules of main-text Fig. 3, in their archived order."""
    with (PAPER / "source-data" / "validation-exclusion.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [(r["schedule"], tuple(float(r[f"time_{k}"]) for k in (1, 2, 3)), r) for r in rows]


def reconstruct_schedules(seed=20261125, n_certificate=500, n_simulated=72):
    """Regenerate the simulated schedules exactly as validate_pps.py does (for checking)."""
    root = np.random.SeedSequence(seed)
    design_stream, *_ = root.spawn(1 + 2 * (n_simulated + 13 + 3))
    rng = np.random.default_rng(design_stream)
    drawn = []
    while len(drawn) < n_certificate:
        u = np.sort(rng.uniform(0.02, 1.5, 2))
        if u[1] - u[0] >= 0.005:
            drawn.append((0.0, float(u[0]), float(u[1])))
    path = [(0.0, 1.0 - x * 0.71, 1.01 - x * 0.28) for x in np.linspace(0, 1, 15)[1:-1]]
    return ([("random", s) for s in drawn[:n_simulated]] + [("path", s) for s in path]
            + list(NAMED.items()))


def eigenbasis_moments(radii_k, counts, rng, reps, a=A):
    """Exact draws of Ztilde (complex traceless moment in the eigenbasis) and the trace/2.

    Returns arrays of shape (reps, K): Ztilde and ahat = trace(M)/2, where M is the
    second-moment matrix (scatter / n) of n zero-mean Gaussian cells with covariance
    diag(a + r, a - r).
    """
    r = np.asarray(radii_k, dtype=float)
    n = np.asarray(counts, dtype=float)
    K = len(r)
    u2 = rng.chisquare(n, size=(reps, K))
    v = rng.standard_normal((reps, K))
    w = rng.chisquare(n - 1, size=(reps, K))
    return _moments(r, n, u2, v, w, a)


def eigenbasis_moments_coupled(radii_k, counts, uniforms, normals, a=A):
    """As eigenbasis_moments, but from fixed uniforms/normals (common random numbers).

    uniforms: (reps, K, 2) in (0, 1); normals: (reps, K). The chi-square variates are
    obtained by inversion, so each draw is exact for every n and draws are coupled
    monotonically across n.
    """
    r = np.asarray(radii_k, dtype=float)
    n = np.asarray(counts, dtype=float)
    u2 = chi2.ppf(uniforms[..., 0], n)
    w = chi2.ppf(uniforms[..., 1], n - 1)
    return _moments(r, n, u2, normals, w, a)


def _moments(r, n, u2, v, w, a):
    big, small = a + r, a - r
    m11 = big * u2 / n
    m22 = small * (v * v + w) / n
    m12 = np.sqrt(big * small) * np.sqrt(u2) * v / n
    z = (m11 - m22) / 2 + 1j * m12
    return z, (m11 + m22) / 2


def rotate(z_tilde, times, rate, phase):
    """Moments at true rate and phase: Z_k = Ztilde_k exp(2 i (phase + rate t_k))."""
    return z_tilde * np.exp(2j * (phase + rate * np.asarray(times))[None, :])


def profile_max(wk, times, lattice=D_LATTICE, top=TOP_CANDIDATES, chunk=1000):
    """max over the lattice (with local refinement) of |sum_k wk exp(-2 i d t_k)|.

    wk: (m, K) complex. The candidate set is the lattice itself plus, at each of the
    `top` largest interior local maxima, one exactly evaluated parabolic vertex. The
    result is a deterministic function of wk, so any invariance of wk is inherited.
    """
    t = np.asarray(times, dtype=float)
    E = np.exp(-2j * np.outer(t, lattice))
    step = lattice[1] - lattice[0]
    out = np.empty(len(wk))
    for start in range(0, len(wk), chunk):
        block = wk[start:start + chunk]
        F = np.abs(block @ E)
        best = F.max(axis=1)
        inner = F[:, 1:-1]
        peak = (inner >= F[:, :-2]) & (inner >= F[:, 2:])
        scores = np.where(peak, inner, -np.inf)
        k = min(top, scores.shape[1])
        index = np.argpartition(scores, -k, axis=1)[:, -k:] + 1
        rows = np.arange(len(block))[:, None]
        y0, y1, y2 = F[rows, index - 1], F[rows, index], F[rows, index + 1]
        curvature = y0 - 2 * y1 + y2
        with np.errstate(invalid="ignore", divide="ignore"):
            offset = np.where(curvature < 0, 0.5 * (y0 - y2) / curvature, 0.0)
        offset = np.clip(np.nan_to_num(offset), -0.5, 0.5)
        vertex = lattice[index] + offset * step
        exact = np.abs(np.einsum("mk,mck->mc", block, np.exp(-2j * vertex[:, :, None] * t[None, None, :])))
        valid = np.isfinite(y1)
        refined = np.where(valid, exact, -np.inf)
        out[start:start + chunk] = np.maximum(best, refined.max(axis=1))
    return out


def plr_statistic(z, times, coefficients, rate):
    """T(v) = 2 [max_{|d|<=2W} |X(v + d)| - |X(v)|] for each row of z (shape (m, K)).

    coefficients: (K,) known weights, or (m, K) plug-in weights.
    """
    t = np.asarray(times, dtype=float)
    wk = coefficients * z * np.exp(-2j * rate * t)[None, :]
    centre = np.abs(wk.sum(axis=1))
    return 2 * (profile_max(wk, t) - centre)


def log_i0(x):
    x = np.asarray(x, dtype=float)
    return x + np.log(i0e(x))


def invariant_log_ratio(z, times, coefficients, null_rate, alternative_rate):
    """log of I0(|X(alternative)|) / I0(|X(null)|), the maximal-invariant likelihood ratio."""
    t = np.asarray(times, dtype=float)
    x1 = np.abs((coefficients * z * np.exp(-2j * alternative_rate * t)[None, :]).sum(axis=1))
    x0 = np.abs((coefficients * z * np.exp(-2j * null_rate * t)[None, :]).sum(axis=1))
    return log_i0(x1) - log_i0(x0)


def upper_quantile(values, alpha=ALPHA):
    """Conservative Monte Carlo (1 - alpha) critical value: the ceil((1-alpha)(B+1))-th order statistic."""
    values = np.sort(np.asarray(values))
    rank = int(np.ceil((1 - alpha) * (len(values) + 1)))
    return float(values[min(rank, len(values)) - 1])


def wilson(hits, draws, z=1.959963984540054):
    p = hits / draws
    denominator = 1 + z * z / draws
    centre = (p + z * z / (2 * draws)) / denominator
    radius = z / denominator * np.sqrt(p * (1 - p) / draws + z * z / (4 * draws * draws))
    return centre - radius, centre + radius


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
