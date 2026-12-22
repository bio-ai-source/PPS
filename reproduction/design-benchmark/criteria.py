"""Schedule-design criteria for the fair design benchmark (Supplementary Note 5).

Every criterion is a function of the visit times t_k and, where it uses the
covariance experiment, of the per-visit angular Fisher information

    q_k = 4 n_k r_k^2 / (a^2 - r_k^2),        a = 1 throughout,

where n_k cells are measured at visit k and a +- r_k are the covariance
eigenvalues. Rates are in radians per model time unit and the rate domain is
[omega_c - W, omega_c + W], so rival rate differences h lie in (0, 2W].

Criteria
    psi_curves            phase-profiled separation Psi(h) (PPS) for one or many designs
    information           effective Fisher information I_e after profiling the phase
    kappa                 global separation constant min_{0<h<=2W} Psi(h)/h^2 (grid + refinement)
    remote_min_psi        targeted PPS: min Psi(h) over a remote band [h_lo, 2W]
    unweighted_peak       classical (Deeming) spectral window peak max |sum_k e^{2iht_k}|/K on the band
    powerchord_score      PowerCHORD worst-case cosinor power criterion (Silverthorne et al. 2025):
                          min over the band of lambda_min of the column-centred 2x2 cosinor matrix
    saunders_times        geometric sampling of Saunders, Naylor & Allan (2006)
    risk_proxy            PPS-risk: predictions of the mean squared error (R, interval errors)
                          and of the large-error rate (P_LE, valley-filled Ziv-Zakai form)
    zz_large_error        Ziv-Zakai large-error risk; rigorous=True gives a Bayes lower bound
    zz_mse_bound          rigorous Ziv-Zakai lower bound on the Bayes mean squared error

PPS-risk (MSE). Let h_j be the local minima of Psi on (0, 2W] (the right end point
is included when Psi decreases there). Phi(-sqrt(Psi(h_j))/2) is the error
probability of the most powerful test between the two closest laws when the log
likelihood ratio is approximated by a normal law with mean +-Psi/2 and variance
Psi. For rates uniform on the domain, the fraction of true rates for which a rival
at distance h_j lies inside the domain, summed over both directions, is
(2W - h_j)/W. The method of interval errors then predicts

    R = 1/I_e + sum_j (2W - h_j)/W * h_j^2 * Phi(-sqrt(Psi(h_j))/2).

PPS-risk (LE). Summing the same terms over minima beyond the large-error threshold
Delta (P_LE_interior below) is degenerate: a schedule whose Psi rises slowly beyond
Delta without a local minimum is predicted to make no large errors at all. We
therefore use the valley-filled Ziv-Zakai form. With T = 2W,
f(h) = (T - h) Phi(-sqrt(Psi(h))/2) and V(h) = max_{u >= h} f(u),

    P_LE = (2/T) V(2 Delta).

An exact alias at h_j contributes (T - h_j)/(2T) * 2 = (2W - h_j)/(2W): the classical
floor, 25% for four equally spaced visits. Replacing Phi(-sqrt(Psi)/2) by
(1 - d(h))/2, d(h) = sqrt(1 - exp(-Psi(h)/4)), gives Bayes lower bounds that hold
for every estimator when rates and phases are uniform: P(|error| >= Delta) >=
(2/T) V(2 Delta) and MSE >= (1/T) int_0^T h V(h) dh.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, logsumexp

# ----------------------------------------------------------------------------
# Information weights


def ou_radii(times, epsilon, damping):
    """Anisotropy r_k = epsilon exp(-2 damping t_k) of the rotating OU benchmark."""
    return epsilon * np.exp(-2 * damping * np.asarray(times, float))


def info_weights(counts, radii):
    """q_k = 4 n_k r_k^2 / (1 - r_k^2) for a = 1 (broadcasts)."""
    counts = np.asarray(counts, float)
    radii = np.asarray(radii, float)
    return 4 * counts * radii**2 / ((1 - radii) * (1 + radii))


# ----------------------------------------------------------------------------
# Phase-profiled separation


def _pairs(K):
    return [(k, l) for l in range(K) for k in range(l)]


def psi_curves(h, times, q):
    """Psi(h) = 2 sum_{k<l} q_k q_l sin^2(h g_kl) / (q_+ + |sum_k q_k e^{2iht_k}|).

    times and q have shape (..., K); h has shape (H,). Returns shape (..., H).
    The rationalized pairwise form avoids cancellation near h = 0.
    """
    times = np.asarray(times, float)
    q = np.asarray(q, float)
    h = np.asarray(h, float)
    t0 = times - times[..., :1]
    phase = np.exp(2j * h[:, None] * t0[..., None, :])           # (..., H, K)
    modulus = np.abs(np.einsum("...hk,...k->...h", phase, q))
    numerator = np.zeros(modulus.shape)
    for k, l in _pairs(times.shape[-1]):
        gap = (times[..., l] - times[..., k])[..., None]
        numerator += 2 * (q[..., k] * q[..., l])[..., None] * np.sin(h * gap)**2
    total = q.sum(-1)[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = numerator / (total + modulus)
    return np.where(total > 0, out, 0.0)


def information(times, q):
    """Effective information I_e = sum_k q_k (t_k - tbar_q)^2."""
    times = np.asarray(times, float)
    q = np.asarray(q, float)
    total = q.sum(-1, keepdims=True)
    mean = (q * times).sum(-1, keepdims=True) / total
    return (q * (times - mean)**2).sum(-1)


def _refine_min(fun, lo, hi):
    res = minimize_scalar(fun, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return float(res.x), float(res.fun)


def local_minima(times, q, width, grid_size=8193, refine="parabolic"):
    """Local minima (h_j, Psi_j) of Psi on (0, width] for ONE design.

    The grid excludes h = 0 (the truth). The right end point is a minimum when Psi
    decreases there. refine='parabolic' (fast, vectorized) or 'exact' (bounded
    scalar minimization in each grid bracket).
    """
    h = np.linspace(0, width, grid_size)[1:]
    v = psi_curves(h, times, q)
    interior = np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:])) + 1
    hs, vs = [], []
    step = h[1] - h[0]
    for i in interior:
        if refine == "exact":
            x, f = _refine_min(lambda x: float(psi_curves(np.array([x]), times, q)[0]),
                               h[i - 1], h[i + 1])
            if f > v[i]:
                x, f = h[i], v[i]
        else:
            denom = v[i + 1] - 2 * v[i] + v[i - 1]
            x = h[i] if denom <= 0 else h[i] - 0.5 * step * (v[i + 1] - v[i - 1]) / denom
            x = float(np.clip(x, h[i - 1], h[i + 1]))
            f = float(psi_curves(np.array([x]), times, q)[0])
            if f > v[i]:
                x, f = float(h[i]), float(v[i])
        hs.append(x)
        vs.append(max(f, 0.0))
    if v[-1] < v[-2]:
        hs.append(float(h[-1]))
        vs.append(float(v[-1]))
    return np.array(hs), np.array(vs)


def risk_from_minima(hs, vs, info_e, width, remote, scale=1.0):
    """PPS-risk predictions from local minima at a common count multiplier `scale`.

    Psi scales linearly with a common multiplier of every visit count, so minima
    found at one budget give the risk at any other budget without recomputation.
    Returns (P_LE, log P_LE, R). Large separations are handled in log space.
    """
    W2 = width                     # 2W
    W = width / 2
    psi = np.asarray(vs) * scale
    logphi = log_ndtr(-np.sqrt(psi) / 2)
    weight = (W2 - np.asarray(hs)) / W
    keep = (np.asarray(hs) >= remote) & (weight > 0)
    if keep.any():
        log_ple = float(logsumexp(logphi[keep] + np.log(weight[keep])))
    else:
        log_ple = -np.inf
    ple = float(min(1.0, np.exp(log_ple)))
    pos = weight > 0
    alias = float(np.sum(weight[pos] * np.asarray(hs)[pos]**2 * np.exp(logphi[pos])))
    return ple, log_ple, 1.0 / (info_e * scale) + alias


def risk_proxy(times, q, width, remote, grid_size=8193, refine="parabolic"):
    """PPS-risk predictions for one design with information weights q.

    R predicts the mean squared error (interval errors). P_LE is the valley-filled
    Ziv-Zakai large-error risk used to select schedules; P_LE_interior is the
    interval-error sum over minima beyond `remote` (degenerate, kept for reference).
    LB_P_LE and LB_MSE are the rigorous Bayes lower bounds for every estimator.
    """
    hs, vs = local_minima(times, q, width, grid_size, refine)
    ple_int, log_int, risk = risk_from_minima(hs, vs, information(times, q), width, remote)
    ple, log_ple = zz_large_error(times, q, width, remote, 1.0, grid_size)
    lb_le, _ = zz_large_error(times, q, width, remote, 1.0, grid_size, rigorous=True)
    return dict(P_LE=ple, log_P_LE=log_ple, P_LE_interior=ple_int, log_P_LE_interior=log_int,
                R=risk, LB_P_LE=lb_le, LB_MSE=zz_mse_bound(times, q, width, 1.0, grid_size),
                minima_h=hs, minima_psi=vs)


def _log_one_minus_d_half(psi):
    """log((1 - d)/2) with d = sqrt(1 - exp(-Psi/4)), computed stably for large Psi."""
    psi = np.asarray(psi, float)
    d = np.sqrt(-np.expm1(-psi / 4))
    return -psi / 4 - np.log(2 * (1 + d))


def zz_curves(times, q, width, scale=1.0, grid_size=8193, rigorous=False):
    """Valley-filled Ziv-Zakai function on h in [0, width].

    f(h) = (T - h) P(h) with T = width = 2W and P(h) the binary error probability of
    deciding between rates h apart: Phi(-sqrt(Psi)/2) (Gaussian approximation of the
    most powerful test between the two closest laws) or, with rigorous=True, the lower
    bound (1 - d(h))/2 obtained by pairing each phase with its KL-minimizing shift.
    V(h) = max_{u >= h} f(u). Returns h, log f and log V (log space avoids underflow).
    """
    h = np.linspace(0, width, grid_size)
    psi = np.maximum(psi_curves(h, times, q) * scale, 0.0)
    logp = _log_one_minus_d_half(psi) if rigorous else log_ndtr(-np.sqrt(psi) / 2)
    with np.errstate(divide="ignore"):
        logf = np.log(width - h) + logp
    logv = np.maximum.accumulate(logf[::-1])[::-1]
    return h, logf, logv


def zz_large_error(times, q, width, delta, scale=1.0, grid_size=8193, rigorous=False):
    """Ziv-Zakai large-error risk P(|error| >= delta) = (2/T) V(2 delta) (returns P, log P).

    With rigorous=False this is the planning prediction (valley-filled interval-error
    risk); with rigorous=True it is a Bayes lower bound for every estimator under rates
    uniform on the domain and uniform phases. The grid contains 2 delta exactly when
    width/(grid_size - 1) divides it; otherwise the next grid point above is used, which
    can only lower V and keeps the bound valid.
    """
    h, _, logv = zz_curves(times, q, width, scale, grid_size, rigorous)
    i = int(np.searchsorted(h, 2 * delta - 1e-12))
    log_p = float(np.log(2 / width) + logv[i])
    return float(min(1.0, np.exp(log_p))), log_p


def zz_large_error_scales(times, q, width, delta, scales, grid_size=8193, rigorous=False):
    """log P_LE of zz_large_error at several common count multipliers (one Psi curve)."""
    h = np.linspace(0, width, grid_size)
    base = np.maximum(psi_curves(h, times, q), 0.0)
    i = int(np.searchsorted(h, 2 * delta - 1e-12))
    out = []
    with np.errstate(divide="ignore"):
        log_tail = np.log(width - h[i:])
    for s in scales:
        psi = base[i:] * s
        logp = _log_one_minus_d_half(psi) if rigorous else log_ndtr(-np.sqrt(psi) / 2)
        out.append(float(np.log(2 / width) + np.max(log_tail + logp)))
    return out


def zz_mse_scales(times, q, width, scales, grid_size=8193, rigorous=False):
    """Valley-filled Ziv-Zakai MSE (1/T) int_0^T h V(h) dh at several count multipliers.

    rigorous=False uses Phi(-sqrt(Psi)/2) (planning approximation, which captures aliases
    at the edge of the rate domain that the interval-error sum weights by zero);
    rigorous=True gives the every-estimator Bayes lower bound.
    """
    h = np.linspace(0, width, grid_size)
    base = np.maximum(psi_curves(h, times, q), 0.0)
    dh = np.diff(h)
    out = []
    with np.errstate(divide="ignore"):
        log_w = np.log(width - h)
    for s in scales:
        psi = base * s
        logp = _log_one_minus_d_half(psi) if rigorous else log_ndtr(-np.sqrt(psi) / 2)
        v = np.exp(np.maximum.accumulate((log_w + logp)[::-1])[::-1])
        integrand = h * v
        out.append(float(np.sum((integrand[1:] + integrand[:-1]) / 2 * dh) / width))
    return out


def zz_mse_bound(times, q, width, scale=1.0, grid_size=8193):
    """Rigorous Ziv-Zakai lower bound on the Bayes MSE: (1/T) int_0^T h V(h) dh, d-based."""
    h, _, logv = zz_curves(times, q, width, scale, grid_size, rigorous=True)
    integrand = h * np.exp(logv)
    return float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(h)) / width)


def remote_min_psi(times, q, lo, hi, grid_size=4097):
    """Targeted PPS score: min Psi(h) over [lo, hi], grid then bounded refinement."""
    h = np.linspace(lo, hi, grid_size)
    v = psi_curves(h, times, q)
    candidates = [(float(v[0]), float(h[0])), (float(v[-1]), float(h[-1]))]
    interior = np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:])) + 1
    for i in interior:
        x, f = _refine_min(lambda x: float(psi_curves(np.array([x]), times, q)[0]), h[i - 1], h[i + 1])
        candidates.append((min(f, float(v[i])), x if f <= v[i] else float(h[i])))
    return min(candidates)


def kappa(times, q, width, grid_size=4097):
    """kappa = min over (0, width] of Psi(h)/h^2 (with the limit I_e at h -> 0)."""
    h = np.linspace(0, width, grid_size)[1:]
    v = psi_curves(h, times, q) / h**2
    best = min(float(information(times, q)), float(v.min()), float(v[-1]))
    interior = np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:])) + 1
    for i in interior:
        _, f = _refine_min(lambda x: float(psi_curves(np.array([x]), times, q)[0]) / x**2,
                           h[i - 1], h[i + 1])
        best = min(best, f)
    return best


# ----------------------------------------------------------------------------
# Classical and published comparator criteria


def unweighted_peak(times, lo, hi, grid_size=4097, weights=None):
    """Peak of the normalized spectral window |sum_k w_k e^{2iht_k}|/sum_k w_k on [lo, hi].

    With unit weights this is the classical window of irregular sampling (Deeming 1975).
    """
    times = np.asarray(times, float)
    w = np.ones_like(times) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    h = np.linspace(lo, hi, grid_size)
    a = np.abs(np.exp(2j * h[:, None] * times) @ w)
    best = max(float(a[0]), float(a[-1]))
    interior = np.flatnonzero((a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:])) + 1
    for i in interior:
        _, f = _refine_min(lambda x: -abs(np.exp(2j * x * times) @ w), h[i - 1], h[i + 1])
        best = max(best, -f, float(a[i]))
    return best


def cosinor_lambda_min(times, freqs):
    """Smallest eigenvalue of the column-centred cosinor information matrix M_f.

    Rows of X are (cos 2 pi f t_j, sin 2 pi f t_j); centring removes the MESOR. The
    worst-case power over acrophase of the fixed-period F-test is increasing in
    A^2 lambda_min(M_f)/sigma^2 (Silverthorne et al. 2025, Theorem 3.2).
    """
    times = np.asarray(times, float)
    freqs = np.asarray(freqs, float)
    arg = 2 * np.pi * freqs[:, None] * times[None, :]
    x = np.cos(arg)
    y = np.sin(arg)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    a = (x * x).sum(1)
    c = (y * y).sum(1)
    b = (x * y).sum(1)
    return (a + c) / 2 - np.sqrt(((a - c) / 2)**2 + b**2)


def powerchord_score(times, f_lo, f_hi, grid_size=8001):
    """min over f in [f_lo, f_hi] of lambda_min(M_f) (to be maximized over designs)."""
    f = np.linspace(f_lo, f_hi, grid_size)
    v = cosinor_lambda_min(times, f)
    best = min(float(v[0]), float(v[-1]))
    interior = np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:])) + 1
    for i in interior:
        _, fv = _refine_min(lambda x: float(cosinor_lambda_min(times, np.array([x]))[0]), f[i - 1], f[i + 1])
        best = min(best, fv, float(v[i]))
    return max(best, 0.0)


def complex_window_score(times, f_lo, f_hi, grid_size=8001):
    """Complex-quadrature analogue of the PowerCHORD criterion.

    For complex observations Z_j = c + beta e^{2 pi i f t_j} + noise, the centred
    information for beta is sum_j |e_j - ebar|^2 = N (1 - |W(f)|^2), with W the
    normalized unweighted spectral window, and it does not depend on the acrophase.
    Its minimum over the band is therefore a decreasing function of the window peak.
    """
    times = np.asarray(times, float)
    f = np.linspace(f_lo, f_hi, grid_size)
    win = np.abs(np.exp(2j * np.pi * f[:, None] * times).mean(axis=1))
    return float(len(times) * (1 - win.max()**2))


def saunders_rms(x, n_points, nu_lo, nu_hi, grid_size=4001):
    """RMS of A(nu) = |sum_k exp(2 pi i nu t_k)|^2 / N^2 over [nu_lo, nu_hi] for base x."""
    t = saunders_times(x, n_points)
    nu = np.linspace(nu_lo, nu_hi, grid_size)
    amp = np.abs(np.exp(2j * np.pi * nu[:, None] * t).sum(axis=1))**2 / n_points**2
    return float(np.sqrt(np.mean(amp**2)))


def saunders_times(x, n_points):
    """t_k = (x^k - 1)/(x^(N-1) - 1), k = 0..N-1, on [0, 1] (Saunders et al. 2006, Eq. 5)."""
    k = np.arange(n_points)
    if abs(x - 1) < 1e-12:
        return k / (n_points - 1)
    return np.expm1(k * np.log(x)) / np.expm1((n_points - 1) * np.log(x))


def saunders_optimal_base(n_points, nu_lo, nu_hi, x_max=60.0):
    """Base x > 1 minimizing the RMS window amplitude (grid scan, then refinement)."""
    grid = np.exp(np.linspace(np.log(1 + 1e-4), np.log(x_max), 6000))
    values = np.array([saunders_rms(x, n_points, nu_lo, nu_hi, 1601) for x in grid])
    i = int(np.argmin(values))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda x: saunders_rms(x, n_points, nu_lo, nu_hi),
                          bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(res.x), float(res.fun), grid, values
