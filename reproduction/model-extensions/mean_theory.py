"""Phase-profiled separation when the population mean also rotates.

Model at visit k (n_k independent cells):
    y ~ N(m_k, S_k),  m_k = c + mu_k u(psi + w t_k),  S_k = a_k I + r_k Q(phi + w t_k),
with u(x) = (cos x, sin x) and Q(x) = R(x) diag(1,-1) R(x)^T. The mean direction has
period 2 pi, the covariance axis period pi. All separations Psi are twice a minimum
Kullback-Leibler divergence, as in the main text.

Closed forms implemented here
    psi_cov(h)       min_b sum_k q_k sin^2(b + h t_k),          q_k = 4 n_k r_k^2/(a_k^2 - r_k^2)
    psi_mean(h, p)   min_b sum_k p_k sin^2((b + h t_k)/2),      p_k = 4 n_k mu_k^2 / a_k (isotropic form)
                     = (p_+ - |sum_k p_k e^{i h t_k}|)/2
    bounds for the exact anisotropic mean term with p_k^{+-} = 4 n_k mu_k^2 /(a_k -+ r_k)
    psi_tied(h)      min_b sum_k [q_k sin^2(b + h t_k) + p_k sin^2((b + h t_k)/2)]

Running this file verifies every formula against the full Gaussian matrix KL,
the Bhattacharyya bound used by Theorem 2, the local informations, the alias sets,
the identifiability statements for an unknown rotation centre and the invariance
statements for per-visit offsets, scalings and channel gains. It writes
results/theory-checks.csv and results/alias-curves.csv.
"""
from pathlib import Path
import csv

import numpy as np
from scipy.optimize import minimize, minimize_scalar, least_squares

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


# ----------------------------------------------------------------------------- geometry
def u(x):
    return np.array([np.cos(x), np.sin(x)])


def Q(x):
    c, s = np.cos(2 * x), np.sin(2 * x)
    return np.array([[c, s], [s, -c]])


def gauss_kl(m1, S1, m2, S2):
    """KL(N(m1,S1) || N(m2,S2)) in two dimensions (per cell)."""
    S2i = np.linalg.inv(S2)
    d = m2 - m1
    return .5 * (np.trace(S2i @ S1) - 2 + d @ S2i @ d + np.log(np.linalg.det(S2) / np.linalg.det(S1)))


def gauss_bhattacharyya(m1, S1, m2, S2):
    S = (S1 + S2) / 2
    d = m2 - m1
    return d @ np.linalg.solve(S, d) / 8 + .5 * np.log(np.linalg.det(S) / np.sqrt(np.linalg.det(S1) * np.linalg.det(S2)))


# ----------------------------------------------------------------------------- weights
def cov_weights(n, a, r):
    n, a, r = map(np.asarray, (n, a, r))
    return 4 * n * r**2 / ((a - r) * (a + r))


def mean_weights(n, a, mu, r=None, side=0):
    """p_k = 4 n mu^2 / a (side 0), / (a + r) (side +1, lower bound), / (a - r) (side -1, upper bound)."""
    n, a, mu = map(np.asarray, (n, a, mu))
    if side == 0:
        return 4 * n * mu**2 / a
    r = np.asarray(r)
    return 4 * n * mu**2 / (a + side * r)


# ----------------------------------------------------------------------------- separations
def _profile(weights, times, gaps, harmonic):
    """min_b sum_k w_k sin^2(harmonic (b + h t_k)/2) via the rationalized pairwise form.

    harmonic = 2 gives the axial (covariance) form, harmonic = 1 the directional (mean) form.
    """
    gaps = np.atleast_1d(np.asarray(gaps, dtype=float))
    w = np.asarray(weights, float)
    t = np.asarray(times, float) - times[0]
    total = w.sum()
    if total == 0:
        return np.zeros_like(gaps)
    phasor = np.abs(np.exp(1j * harmonic * gaps[:, None] * t) @ w)
    num = np.zeros_like(gaps)
    for k in range(len(t)):
        for l in range(k):
            num += 2 * w[k] * w[l] * np.sin(harmonic * gaps * (t[k] - t[l]) / 2)**2
    return num / (total + phasor)


def psi_cov(gaps, times, q):
    return _profile(q, times, gaps, 2)


def psi_mean(gaps, times, p):
    return _profile(p, times, gaps, 1)


def psi_mean_direct(gaps, times, p):
    gaps = np.atleast_1d(gaps)
    return (np.sum(p) - np.abs(np.exp(1j * gaps[:, None] * np.asarray(times)) @ p)) / 2


def psi_tied(gaps, times, q, p, grid=4096):
    """min over a common phase b of sum_k [q_k sin^2(b+h t_k) + p_k sin^2((b+h t_k)/2)]."""
    gaps = np.atleast_1d(np.asarray(gaps, float))
    t = np.asarray(times, float)
    b = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    out = np.empty_like(gaps)
    for i, h in enumerate(gaps):
        x = b[:, None] + h * t[None, :]
        f = (np.sin(x)**2) @ q + (np.sin(x / 2)**2) @ p
        j = int(np.argmin(f))
        res = minimize_scalar(lambda bb: float(np.sum(q * np.sin(bb + h * t)**2) + np.sum(p * np.sin((bb + h * t) / 2)**2)),
                              bounds=(b[j] - 2 * np.pi / grid, b[j] + 2 * np.pi / grid), method="bounded",
                              options={"xatol": 1e-12})
        out[i] = min(res.fun, f[j])
    return out


def local_information(times, w, harmonic):
    """Coefficient of h^2 in the profiled separation: axial (2) -> sum q (t - tbar)^2, directional (1) -> sum (p/4)(t - tbar)^2."""
    t = np.asarray(times, float)
    w = np.asarray(w, float)
    scale = 1.0 if harmonic == 2 else .25
    tbar = np.average(t, weights=w)
    return scale * float(np.dot(w, (t - tbar)**2))


def tied_information(times, q, p):
    w = np.asarray(q) + np.asarray(p) / 4
    t = np.asarray(times, float)
    tbar = np.average(t, weights=w)
    return float(np.dot(w, (t - tbar)**2))


# ----------------------------------------------------------------------------- exact KL (numerical)
def exact_profiled_kl(h, times, n, a, r, mu, *, tied=False, phases=(0.37, 1.1), w0=0.4):
    """2 x min over rival phases of the full Gaussian KL from the true law to the rival law."""
    t = np.asarray(times, float)
    psi0, phi0 = phases

    def total(bm, bc):
        s = 0.
        for k in range(len(t)):
            m1 = mu[k] * u(psi0 + w0 * t[k])
            S1 = a[k] * np.eye(2) + r[k] * Q(phi0 + w0 * t[k])
            m2 = mu[k] * u(psi0 + bm + (w0 + h) * t[k])
            S2 = a[k] * np.eye(2) + r[k] * Q(phi0 + bc + (w0 + h) * t[k])
            s += n[k] * gauss_kl(m1, S1, m2, S2)
        return s

    if tied:
        grid = np.linspace(0, 2 * np.pi, 721, endpoint=False)
        vals = [total(b, b) for b in grid]
        j = int(np.argmin(vals))
        res = minimize_scalar(lambda b: total(b, b), bounds=(grid[j] - .01, grid[j] + .01), method="bounded",
                              options={"xatol": 1e-11})
        return 2 * min(res.fun, vals[j])
    gm = np.linspace(0, 2 * np.pi, 145, endpoint=False)
    gc = np.linspace(0, np.pi, 73, endpoint=False)
    vals = np.array([[total(bm, bc) for bc in gc] for bm in gm])
    i, j = np.unravel_index(np.argmin(vals), vals.shape)
    res = minimize(lambda z: total(z[0], z[1]), x0=[gm[i], gc[j]], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
    return 2 * min(res.fun, vals[i, j])


def exact_bhattacharyya_bound_check(h, times, n, a, r, mu, phases=(0.37, 1.1), w0=0.4, tied=False):
    """At the phases that minimize the upper-bound expression, exact B <= bound/8.

    Unrelated phases: bound = Psi_cov + Psi_mean(p^-). Tied phases: bound = min_b sum [q sin^2 + p^- sin^2(/2)].
    """
    t = np.asarray(times, float)
    q = cov_weights(n, a, r)
    pminus = mean_weights(n, a, mu, r, side=-1)
    if tied:
        grid = np.linspace(0, 2 * np.pi, 20001)
        vals = (np.sin(grid[:, None] + h * t)**2) @ q + (np.sin((grid[:, None] + h * t) / 2)**2) @ pminus
        bm = bc = grid[int(np.argmin(vals))]
        bound_value = float(np.sum(q * np.sin(bc + h * t)**2) + np.sum(pminus * np.sin((bm + h * t) / 2)**2))
    else:
        zc = np.sum(q * np.exp(2j * h * t))
        zm = np.sum(pminus * np.exp(1j * h * t))
        bc = -np.angle(zc) / 2
        bm = -np.angle(zm)
        bound_value = psi_cov(h, times, q)[0] + psi_mean(h, times, pminus)[0]
    psi0, phi0 = phases
    B = 0.
    for k in range(len(t)):
        m1 = mu[k] * u(psi0 + w0 * t[k])
        S1 = a[k] * np.eye(2) + r[k] * Q(phi0 + w0 * t[k])
        m2 = mu[k] * u(psi0 + bm + (w0 + h) * t[k])
        S2 = a[k] * np.eye(2) + r[k] * Q(phi0 + bc + (w0 + h) * t[k])
        B += n[k] * gauss_bhattacharyya(m1, S1, m2, S2)
    return B, bound_value / 8


# ----------------------------------------------------------------------------- identifiability with an unknown centre
def centre_two_visits(m1, m2, delta):
    """Centre and radius of a circle through m1, m2 subtending the angle delta in (0, 2 pi) (counterclockwise)."""
    mid = (m1 + m2) / 2
    chord = m2 - m1
    L = np.linalg.norm(chord)
    radius = L / (2 * abs(np.sin(delta / 2)))
    normal = np.array([-chord[1], chord[0]]) / L
    dist = (L / 2) / np.tan(delta / 2)
    c = mid + normal * dist
    return c, radius


def free_radius_fit(means, times, w):
    """Smallest residual of m_k = c + mu_k u(psi + w t_k) over c, psi and mu_k >= 0 (noise-free means)."""
    best = np.inf
    K = len(times)
    for psi0 in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        x0 = np.r_[means.mean(axis=0), psi0, np.full(K, 1.0)]

        def resid(z):
            c, psi, mu = z[:2], z[2], z[3:]
            return np.concatenate([means[k] - c - mu[k] * u(psi + w * times[k]) for k in range(K)])
        lb = np.r_[-np.inf, -np.inf, -np.inf, np.zeros(K)]
        ub = np.r_[np.inf, np.inf, np.inf, np.full(K, np.inf)]
        res = least_squares(resid, x0, bounds=(lb, ub), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
        best = min(best, float(np.sqrt(np.sum(res.fun**2))))
    return best


def circle_through(points):
    """Centre and radius of the circle through three non-collinear points."""
    (x1, y1), (x2, y2), (x3, y3) = points
    A = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]])
    b = .5 * np.array([x2**2 - x1**2 + y2**2 - y1**2, x3**2 - x1**2 + y3**2 - y1**2])
    c = np.linalg.solve(A, b)
    return c, float(np.linalg.norm(points[0] - c))


# ----------------------------------------------------------------------------- invariances
def axis_angle(S):
    return .5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])


def gain_axis_error(a, r, theta, eps):
    """Exact axis error from channel gains D = diag(e^{eps/2}, e^{-eps/2}) (common gain cancels)."""
    T = a * np.sinh(eps) + r * (np.cosh(eps) * np.cos(2 * theta) + 1j * np.sin(2 * theta))
    d = (np.angle(T) - 2 * theta + np.pi) % (2 * np.pi) - np.pi
    return d / 2


def gain_axis_bound(a, r, eps):
    delta = a * abs(np.sinh(eps)) + r * (np.cosh(eps) - 1)
    return .5 * np.arcsin(min(1., delta / r)) if delta < r else np.pi / 2


# ----------------------------------------------------------------------------- Config A helpers
CONFIG_A = dict(epsilon=.18, damping=.9, a=1.0, width=4 * np.pi)
DESIGNS = {"Equal": np.array([0, 1 / 3, 2 / 3, 1]),
           "Targeted PPS": np.array([0, 1 / 3, 1 / 2, 1]),
           "Classical earlier": np.array([0, 1 / 6, 2 / 3, 1])}


def config_a_weights(times, n, mu0, damping=.9, epsilon=.18):
    r = epsilon * np.exp(-2 * damping * times)
    mu = mu0 * np.exp(-damping * times)
    q = cov_weights(np.full(len(times), n), 1.0, r)
    p = mean_weights(np.full(len(times), n), 1.0, mu)
    pplus = mean_weights(np.full(len(times), n), 1.0, mu, r, +1)
    pminus = mean_weights(np.full(len(times), n), 1.0, mu, r, -1)
    return r, mu, q, p, pplus, pminus


def matched_mean_level(times=DESIGNS["Targeted PPS"], n=1600, ratio=1.0):
    """mu0 at which the mean-direction local information equals ratio x the covariance-axis one."""
    _, _, q, _, _, _ = config_a_weights(times, n, 1.0)
    ie_cov = local_information(times, q, 2)
    _, _, _, p1, _, _ = config_a_weights(times, n, 1.0)
    ie_mean_unit = local_information(times, p1, 1)
    return float(np.sqrt(ratio * ie_cov / ie_mean_unit))


# ----------------------------------------------------------------------------- checks
def run_checks():
    rows = []

    def record(check, value, reference, tol, note="", kind="eq"):
        """kind 'eq': |value - reference| <= tol; 'le': value <= reference + tol; 'ge': value >= reference - tol."""
        if kind == "eq":
            ok = abs(value - reference) <= tol
        elif kind == "le":
            ok = value <= reference + tol
        else:
            ok = value >= reference - tol
        rows.append(dict(check=check, kind=kind, value=f"{value:.12g}", reference=f"{reference:.12g}",
                         tolerance=f"{tol:g}", passed=bool(ok), note=note))
        if not ok:
            raise AssertionError(f"{check}: {value} vs {reference} (tol {tol}, {kind}) {note}")

    rng = np.random.default_rng(20261129)
    # 1. mean-only separation: closed form vs pairwise form vs exact Gaussian KL (isotropic covariance)
    for trial in range(6):
        K = int(rng.integers(2, 6))
        t = np.sort(rng.uniform(0, 2, K))
        n = rng.integers(20, 400, K).astype(float)
        a = rng.uniform(.5, 2, K)
        mu = rng.uniform(.05, .6, K)
        r = np.zeros(K)
        p = mean_weights(n, a, mu)
        for h in rng.uniform(.1, 12, 3):
            direct = psi_mean_direct(h, t, p)[0]
            pair = psi_mean(h, t, p)[0]
            exact = exact_profiled_kl(h, t, n, a, r, mu, tied=True)   # covariances isotropic: only the mean phase matters
            record("psi_mean closed vs pairwise", direct, pair, 1e-9 * max(1, pair))
            record("psi_mean vs exact KL (isotropic)", exact, pair, 1e-6 * max(1, pair))
    # 2. anisotropic covariances: independent phases, two-sided bounds; tied phases bounds
    for trial in range(5):
        K = int(rng.integers(3, 5))
        t = np.sort(rng.uniform(0, 1.5, K))
        n = rng.integers(50, 300, K).astype(float)
        a = rng.uniform(.8, 1.5, K)
        r = a * rng.uniform(.1, .7, K)
        mu = rng.uniform(.1, .5, K)
        q = cov_weights(n, a, r)
        pplus, pminus = mean_weights(n, a, mu, r, +1), mean_weights(n, a, mu, r, -1)
        for h in rng.uniform(.2, 10, 2):
            exact = exact_profiled_kl(h, t, n, a, r, mu, tied=False)
            lo = psi_cov(h, t, q)[0] + psi_mean(h, t, pplus)[0]
            hi = psi_cov(h, t, q)[0] + psi_mean(h, t, pminus)[0]
            record("independent phases: lower bound <= exact", lo, exact, 1e-6 * max(1, exact), kind="le")
            record("independent phases: exact <= upper bound", exact, hi, 1e-6 * max(1, exact), kind="le")
            exact_t = exact_profiled_kl(h, t, n, a, r, mu, tied=True)
            lo_t = psi_tied(h, t, q, pplus)[0]
            hi_t = psi_tied(h, t, q, pminus)[0]
            record("tied phases: lower bound <= exact", lo_t, exact_t, 1e-6 * max(1, exact_t), kind="le")
            record("tied phases: exact <= upper bound", exact_t, hi_t, 1e-6 * max(1, exact_t), kind="le")
            record("tied >= independent", exact_t, exact, 1e-6 * max(1, exact_t), kind="ge")
            B, bound = exact_bhattacharyya_bound_check(h, t, n, a, r, mu)
            record("Bhattacharyya <= (Psi_cov + Psi_mean(p-))/8", B, bound, 1e-9 * max(1, bound), kind="le")
            B, bound = exact_bhattacharyya_bound_check(h, t, n, a, r, mu, tied=True)
            record("Bhattacharyya <= tied upper expression/8", B, bound, 1e-9 * max(1, bound), kind="le")
    # 3. exact covariance-only separation with r>0 and mu=0 matches pps / main-text formula
    t = np.array([0, .29, .73]); n = np.full(3, 8000.); a = np.ones(3); r = .2 * np.exp(-2 * t)
    q = cov_weights(n, a, r)
    exact = exact_profiled_kl(np.pi, t, n, a, r, np.zeros(3), tied=False)
    record("psi_cov vs exact KL (Fig. 2 nonuniform, h=pi)", exact, psi_cov(np.pi, t, q)[0], 1e-6 * exact)
    record("Fig. 2 nonuniform KL at h=pi equals 135.71 nats", psi_cov(np.pi, t, q)[0] / 2, 135.714, 1e-3)
    # 4. alias sets for equal spacing (Config A): covariance alias at 3 pi, mean alias at 6 pi
    times = DESIGNS["Equal"]
    mu0 = matched_mean_level()
    _, mu, q, p, _, _ = config_a_weights(times, 1600, mu0)
    record("equal spacing: covariance alias at 3 pi", psi_cov(3 * np.pi, times, q)[0], 0, 1e-9)
    record("equal spacing: mean separation at 3 pi > 0", psi_mean(3 * np.pi, times, p)[0], 1e-3, 0,
           "mean breaks the half-turn alias", kind="ge")
    record("equal spacing: mean alias at 6 pi", psi_mean(6 * np.pi, times, p)[0], 0, 1e-9)
    # 5. local informations by finite differences
    for hgap in (1e-3,):
        for times in DESIGNS.values():
            _, mu, q, p, _, _ = config_a_weights(times, 1600, mu0)
            record("I_e cov (finite difference)", psi_cov(hgap, times, q)[0] / hgap**2, local_information(times, q, 2), 1e-4 * local_information(times, q, 2))
            record("I_e mean (finite difference)", psi_mean(hgap, times, p)[0] / hgap**2, local_information(times, p, 1), 1e-4 * local_information(times, p, 1))
            record("I_e tied (finite difference)", psi_tied(hgap, times, q, p, grid=20000)[0] / hgap**2, tied_information(times, q, p),
                   2e-3 * tied_information(times, q, p))
            gain = tied_information(times, q, p) - local_information(times, q, 2) - local_information(times, p, 1)
            tq, tp = np.average(times, weights=q), np.average(times, weights=p)
            closed = (q.sum() * p.sum() / 4) / (q.sum() + p.sum() / 4) * (tq - tp)**2
            record("tied information gain formula", gain, closed, 1e-9 * max(1, closed))
    # 6. identifiability with an unknown centre
    m1, m2 = np.array([.3, .1]), np.array([-.2, .5])
    for delta in (.3, 1.2, 2.5, 4.0):
        c, rad = centre_two_visits(m1, m2, delta)
        a1 = np.arctan2(*(m1 - c)[::-1]); a2 = np.arctan2(*(m2 - c)[::-1])
        got = (a2 - a1) % (2 * np.pi)
        record("two visits: every angle difference realizable", got, delta % (2 * np.pi), 1e-10,
               f"centre {c.round(3)}, radius {rad:.3f}")
    times3 = np.array([0., .4, 1.]); w_true = 2.0
    c_true, mu_true, psi_true = np.array([.4, -.2]), .7, .3
    pts = np.array([c_true + mu_true * u(psi_true + w_true * tt) for tt in times3])
    c_hat, rad = circle_through(pts)
    record("three visits, constant radius: centre recovered", float(np.linalg.norm(c_hat - c_true)), 0, 1e-10)
    record("three visits, constant radius: radius recovered", rad, mu_true, 1e-10)
    # free radii and free centre with three visits: zero residual for every rate on a grid (not identified)
    mu_free = np.array([.7, .45, .9])
    pts = np.array([c_true + mu_free[k] * u(psi_true + w_true * times3[k]) for k in range(3)])
    zero_fit = []
    for w in np.linspace(-6, 6, 25):
        res = free_radius_fit(pts, times3, w)
        zero_fit.append(res < 1e-7)
    record("three visits, free radii: fraction of 25 rates fitted exactly", float(np.mean(zero_fit)), .2, 0,
           "rates in [-6,6]; nonnegative radii; a set of positive measure means the rate is not identified", kind="ge")
    times4 = np.array([0., .3, .55, 1.])
    mu4 = np.array([.7, .45, .9, .6])
    pts4 = np.array([c_true + mu4[k] * u(psi_true + w_true * times4[k]) for k in range(4)])
    grid4 = np.linspace(-6, 6, 49)
    fits4 = np.array([free_radius_fit(pts4, times4, w) for w in grid4])
    record("four visits, free radii: exact fits are isolated", float(np.mean(fits4 < 1e-7)), .1, 0,
           f"grid rates fitted exactly: {grid4[fits4 < 1e-7].round(3).tolist()}", kind="le")
    record("four visits, free radii: true rate fitted", float(fits4[np.argmin(abs(grid4 - w_true))]), 0, 1e-7)
    # 7. invariances of the covariance axis
    S = np.array([[1.3, .4], [.4, .7]])
    for s, beta in ((2.5, np.array([3., -1.])), (.3, np.array([-.2, .9]))):
        X = rng.multivariate_normal([0, 0], S, size=500)
        Y = s * X + beta
        Cx = np.cov(X.T); Cy = np.cov(Y.T)
        record("axis invariant to per-visit offset and isotropic scale", abs(axis_angle(Cx) - axis_angle(Cy)), 0, 1e-12)
    for a_, r_ in ((1., .5), (1., .18)):
        for eps in (.05, .1, .2):
            errs = []
            for theta in np.linspace(0, np.pi, 181):
                D = np.diag([np.exp(eps / 2), np.exp(-eps / 2)]) * 1.7
                Sg = D @ (a_ * np.eye(2) + r_ * Q(theta)) @ D
                num = (axis_angle(Sg) - theta + np.pi / 2) % np.pi - np.pi / 2
                errs.append(num)
                record("gain axis error formula", num, gain_axis_error(a_, r_, theta, eps), 1e-10)
            worst = float(np.max(np.abs(errs)))
            bound = gain_axis_bound(a_, r_, eps)
            record(f"gain axis error <= bound (r/a={r_/a_:.2f}, eps={eps})", worst, bound, 1e-12,
                   f"worst {np.degrees(worst):.2f} deg, bound {np.degrees(bound):.2f} deg", kind="le")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "theory-checks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    return rows


def gain_table():
    rows = []
    for ra in (.18, .3, .5, .7):
        for eps in (.01, .02, .03, .05, .075, .1, .15, .2):
            worst = max(abs(gain_axis_error(1., ra, th, eps)) for th in np.linspace(0, np.pi, 721))
            rows.append(dict(r_over_a=ra, log_gain_ratio=eps, gain_ratio=np.exp(eps),
                             worst_axis_error_deg=np.degrees(worst),
                             bound_deg=np.degrees(gain_axis_bound(1., ra, eps)),
                             small_eps_approx_deg=np.degrees(eps / (2 * ra))))
    with (RESULTS / "channel-gain-axis-error.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    return rows


def alias_curves():
    """Separation curves for the three designs at 1,600 cells per visit (Config A), two mean levels."""
    gaps = np.linspace(0, 4 * np.pi, 4097)
    rows = []
    levels = {"matched": matched_mean_level(ratio=1.0), "mean-dominant": matched_mean_level(ratio=10.0)}
    for design, times in DESIGNS.items():
        for level, mu0 in levels.items():
            r, mu, q, p, pplus, pminus = config_a_weights(times, 1600, mu0)
            pc = psi_cov(gaps, times, q)
            pm = psi_mean(gaps, times, p)
            pmp = psi_mean(gaps, times, pplus)
            pmm = psi_mean(gaps, times, pminus)
            pt = psi_tied(gaps[::8], times, q, p)
            for i, h in enumerate(gaps):
                rows.append(dict(design=design, mean_level=level, mu0=mu0, gap=h,
                                 kl_covariance=pc[i] / 2, kl_mean_isotropic=pm[i] / 2,
                                 kl_independent_lower=(pc[i] + pmp[i]) / 2, kl_independent_upper=(pc[i] + pmm[i]) / 2,
                                 kl_independent_isotropic=(pc[i] + pm[i]) / 2,
                                 kl_tied_isotropic=pt[i // 8] / 2 if i % 8 == 0 else np.nan))
    with (RESULTS / "alias-curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    summary = []
    for design, times in DESIGNS.items():
        for level, mu0 in levels.items():
            r, mu, q, p, pplus, pminus = config_a_weights(times, 1600, mu0)
            band = gaps[gaps >= np.pi / 2]
            summary.append(dict(design=design, mean_level=level, mu0=round(mu0, 6),
                                Ie_cov=local_information(times, q, 2), Ie_mean=local_information(times, p, 1),
                                Ie_tied=tied_information(times, q, p),
                                min_remote_kl_cov=float(np.min(psi_cov(band, times, q)) / 2),
                                min_remote_kl_mean=float(np.min(psi_mean(band, times, p)) / 2),
                                min_remote_kl_independent=float(np.min(psi_cov(band, times, q) + psi_mean(band, times, pplus)) / 2),
                                kl_cov_at_3pi=float(psi_cov(3 * np.pi, times, q)[0] / 2),
                                kl_mean_at_3pi=float(psi_mean(3 * np.pi, times, p)[0] / 2)))
    with (RESULTS / "alias-summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader(); w.writerows(summary)
    return summary


if __name__ == "__main__":
    rows = run_checks()
    print(f"{len(rows)} theory checks passed.")
    for row in gain_table():
        if row["r_over_a"] in (.18, .5) and row["log_gain_ratio"] in (.05, .1):
            print("channel gain", row)
    for row in alias_curves():
        print(row)
