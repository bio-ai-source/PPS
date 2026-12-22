"""Phase-profiled separation (PPS) for destructive snapshots of a rotating population.

Conventions
-----------
times
    Visit (collection) times, in any time unit.
counts
    Cells measured at each visit; every cell is measured once.
anisotropy
    r_k / a_k at each visit: (largest - smallest) / (largest + smallest) eigenvalue of
    the population covariance in the two measured coordinates. 0 means isotropic.
gaps, rates
    Angular rates of the covariance axis in radians per time unit. The axis is a line,
    so its angle is defined modulo pi; use ``np.deg2rad`` for rates in degrees.

The separation Psi(h) is twice the smallest Kullback-Leibler divergence between the
snapshot laws of two rates that differ by h, minimized over the unknown initial
orientation in the matching-spectrum Gaussian model. Before common-phase minimization,
visit contributions are additive. PPS is homogeneous in the full vector of counts.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

__all__ = [
    "angular_information", "directed_information", "separation", "effective_information",
    "closest_kl", "local_minima", "exact_aliases", "unambiguous_pairs", "pair_certificate",
    "tv_bound", "exclusion_cap", "np_power", "psi_needed", "cells_needed",
    "RiskProxy", "risk_proxy", "ZivZakai", "ziv_zakai",
]


def _readout_params(readout):
    """Return (harmonic, period, local_scale) for 'axial' (180 deg) or 'directed' (360 deg)."""
    if readout == "axial":
        return 2, np.pi, 1.0
    if readout == "directed":
        return 1, 2 * np.pi, 0.25
    raise ValueError("readout must be 'axial' or 'directed'.")


def _as_float(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a non-empty finite one-dimensional array.")
    return array


def angular_information(counts, anisotropy):
    """Angular Fisher information q_k = 4 n_k rho_k^2 / (1 - rho_k^2) of each visit."""
    counts = _as_float(counts, "counts")
    rho = _as_float(anisotropy, "anisotropy")
    if counts.shape != rho.shape:
        raise ValueError("Supply one count and one anisotropy per visit.")
    if np.any(counts < 0) or np.any((rho < 0) | (rho >= 1)):
        raise ValueError("Counts must be nonnegative and anisotropy must lie in [0, 1).")
    return 4 * counts * rho**2 / (1 - rho**2)


def directed_information(counts, snr):
    """Directional Fisher weight w_k = 4 n_k snr_k^2 for a rotating Gaussian mean.

    Here ``snr`` is the mean-radius to per-coordinate standard deviation ratio
    ``mu_k / sqrt(a_k)`` at each visit (Methods and Supplementary Note 9).
    """
    counts = _as_float(counts, "counts")
    snr = _as_float(snr, "snr")
    if counts.shape != snr.shape:
        raise ValueError("Supply one count and one SNR value per visit.")
    if np.any(counts < 0) or np.any(snr < 0):
        raise ValueError("Counts and SNR values must be nonnegative.")
    return 4 * counts * snr**2


def _times_weights(times, weights):
    times = _as_float(times, "times")
    weights = _as_float(weights, "weights")
    if times.shape != weights.shape or np.any(weights < 0):
        raise ValueError("Supply one nonnegative weight per visit.")
    return times - times[0], weights


def separation(gaps, times, weights, *, readout="axial"):
    """Phase-profiled separation Psi(h) at each rate difference in ``gaps``.

    Uses the rationalized form 2 sum_{k<l} w_k w_l sin^2(harmonic h g_kl / 2) / (w_+ + |z(h)|),
    which is accurate near h = 0. Use ``readout='axial'`` (180-degree periodicity, default)
    for covariance axes or ``readout='directed'`` (360-degree periodicity) for rotating means.
    """
    harmonic, _, _ = _readout_params(readout)
    times, weights = _times_weights(times, weights)
    gaps = np.asarray(gaps, dtype=float)
    total = weights.sum()
    if total == 0:
        return np.zeros_like(gaps)
    phasor = np.abs(np.exp(1j * harmonic * gaps[..., None] * times) @ weights)
    numerator = np.zeros_like(gaps)
    half_h = 0.5 * harmonic
    for k in range(1, len(times)):
        lags = times[k] - times[:k]
        numerator += 2 * weights[k] * (np.sin(half_h * gaps[..., None] * lags)**2 @ weights[:k])
    return numerator / (total + phasor)


def effective_information(times, weights, *, readout="axial"):
    """Fisher information for the rate after eliminating the unknown initial phase."""
    _, _, scale = _readout_params(readout)
    times, weights = _times_weights(times, weights)
    total = weights.sum()
    if total == 0:
        return 0.0
    centre = np.dot(weights, times) / total
    return scale * float(np.dot(weights, (times - centre)**2))


def closest_kl(gaps, times, weights, *, readout="axial"):
    """Smallest KL divergence (nats) between the snapshot laws of rates h apart."""
    return separation(gaps, times, weights, readout=readout) / 2


def local_minima(times, weights, h_max, *, h_min=0.0, resolution=64, readout="axial"):
    """Local minima of Psi on (h_min, h_max], refined numerically.

    Returns arrays (gaps, values). The right end point is included when Psi is
    decreasing there, so that a separation that is smallest at the edge of the rate
    domain is not missed.
    """
    _, period, _ = _readout_params(readout)
    t, w = _times_weights(times, weights)
    span = max(np.ptp(t), 1e-12)
    count = int(np.ceil(resolution * (h_max - h_min) * span / period)) + 3
    grid = np.linspace(h_min, h_max, max(count, 257))
    values = separation(grid, t, w, readout=readout)
    # Keep exact gaps on threshold boundaries and skip their refinement brackets.
    aliases = exact_aliases(t, w, h_max, readout=readout)
    aliases = aliases[aliases > h_min]
    found = [(float(h), 0.0) for h in aliases]
    near_alias = np.zeros(len(grid), dtype=bool)
    idx = np.searchsorted(grid, aliases)
    near_alias[idx] = near_alias[idx - 1] = True
    interior = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] < values[2:])) + 1
    for i in interior:
        if grid[i] <= h_min or near_alias[i]:
            continue
        result = minimize_scalar(
            lambda h: float(separation(np.array([h]), t, w, readout=readout)[0]),
            bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-10},
        )
        found.append((float(result.x), float(result.fun)))
    if not near_alias[-1] and values[-1] < values[-2]:
        found.append((float(grid[-1]), float(values[-1])))
    if not found:
        return np.zeros(0), np.zeros(0)
    gaps, psi = map(np.asarray, zip(*sorted(found)))
    return gaps, psi


def exact_aliases(times, weights, h_max, *, tolerance=None, readout="axial"):
    """Isolated alias gaps in (0, h_max], with optional tolerance in readout periods.

    Every alias aligns the earliest and latest informative visit, hence belongs
    to the lattice of that pair. The remaining visits test each lattice point.
    With fewer than two distinct informative times every gap aliases. The
    isolated-candidate array is then empty; the CLI also reports this continuum.
    """
    _, period_angle, _ = _readout_params(readout)
    t, w = _times_weights(times, weights)
    if (not np.isfinite(h_max) or h_max < 0 or
            (tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0))):
        raise ValueError("Rate bound and tolerance must be finite and nonnegative.")
    active = np.unique(t[w > 0])
    if len(active) < 2:
        return np.zeros(0)
    lags = active - active[0]
    period = period_angle / lags[-1]
    count = int(np.floor(np.nextafter(h_max/period, np.inf)))
    ratios = lags / lags[-1]
    aliases = []
    for j in range(1, count+1):
        turns = j*ratios
        nearest = np.rint(turns)
        allowed = 4 * np.finfo(float).eps * np.abs(nearest) if tolerance is None else tolerance
        if np.all(np.abs(turns - nearest) <= allowed):
            aliases.append(min(j*period, h_max))
    return np.asarray(aliases)


def unambiguous_pairs(times, weights, domain_width, *, readout="axial"):
    """Pairs of informative visits close enough that no two rates in the domain alias on them."""
    _, period, _ = _readout_params(readout)
    t = _as_float(times, "times")
    w = _as_float(weights, "weights")
    pairs = []
    for k in range(len(t)):
        for l in range(k):
            gap = abs(t[k] - t[l])
            if w[k] > 0 and w[l] > 0 and 0 < domain_width * gap < period:
                pairs.append((l, k, gap))
    return pairs


def pair_certificate(times, weights, domain_width, *, readout="axial"):
    """Closed-form lower bound I_W on inf_h Psi(h)/h^2 over the domain."""
    _, period, scale = _readout_params(readout)
    t = _as_float(times, "times")
    w = _as_float(weights, "weights")
    total = w.sum()
    if total == 0:
        return 0.0
    value = 0.0
    for l, k, gap in unambiguous_pairs(t, w, domain_width, readout=readout):
        value += scale * w[k] * w[l] * gap**2 * np.sinc(domain_width * gap / period)**2
    return float(value / total)


def tv_bound(psi):
    """Upper bound on the total variation between the closest laws, d = sqrt(1 - exp(-Psi/4))."""
    psi = np.asarray(psi, dtype=float)
    return np.sqrt(-np.expm1(-np.maximum(psi, 0) / 4))


def exclusion_cap(psi, alpha=0.05):
    """No honest (1 - alpha) confidence set can exclude the rival more often than this."""
    return np.minimum(1.0, alpha + tv_bound(psi))


def np_power(psi, alpha=0.05):
    """Gaussian approximation to the power of the most powerful test between the closest laws."""
    psi = np.asarray(psi, dtype=float)
    return norm.cdf(np.sqrt(np.maximum(psi, 0)) - norm.isf(alpha))


def psi_needed(power=0.8, alpha=0.05, method="np"):
    """Separation required for the requested exclusion probability.

    method='cap': total variation lower bound of Theorem 2 (valid for any honest set);
    method='reflection': sharper reflection lower bound of Theorem 2 under matched Gaussian spectra;
    method='np': most powerful test between the two closest laws (Gaussian approximation).
    """
    if not 0 < alpha < power < 1:
        raise ValueError("Use 0 < alpha < power < 1.")
    if method == "cap":
        d = power - alpha
        return float(-4 * np.log1p(-d * d))
    if method == "reflection":
        delta = np.sqrt(power) - np.sqrt(alpha)
        return float(-8 * np.log1p(-delta * delta))
    if method == "np":
        return float((norm.isf(alpha) + norm.ppf(power))**2)
    raise ValueError("method must be 'cap', 'reflection' or 'np'.")


def cells_needed(times, anisotropy, gap, *, power=0.8, alpha=0.05, method="np",
                 fractions=None, inflation=1.0, per_cell_weights=None, readout="axial"):
    """Total and per-visit cells needed to exclude a rival ``gap`` away.

    The separation is proportional to the number of cells, so the requirement scales
    linearly. ``fractions`` sets the allocation across visits (equal by default).
    ``inflation`` multiplies the required separation, e.g. by the empirical factor of a
    particular confidence-set procedure relative to the most powerful test.
    Supply either ``anisotropy`` (for axial covariance readouts) or
    ``per_cell_weights`` (per-cell angular or directional information at each visit,
    passing ``anisotropy=None``).
    Returns (total, per_visit) as integers, or (inf, inf) at an exact alias.
    """
    _, period, _ = _readout_params(readout)
    times = _as_float(times, "times")
    if fractions is None:
        fractions = np.ones(len(times))
    fractions = _as_float(fractions, "fractions")
    if (fractions.shape != times.shape or np.any(fractions < 0) or not np.any(fractions)
            or np.ndim(gap) != 0 or not np.isfinite(gap)
            or not np.isfinite(inflation) or inflation <= 0):
        raise ValueError("Supply nonnegative fractions with positive sum, a finite gap and positive inflation.")
    amounts = [Fraction(float(f)) for f in fractions]
    share_total = sum(amounts)
    shares = [f / share_total for f in amounts]
    share_array = np.array([float(f) for f in shares])
    if per_cell_weights is not None:
        unit_w = _as_float(per_cell_weights, "per_cell_weights")
        if unit_w.shape != times.shape or np.any(unit_w < 0):
            raise ValueError("Supply one nonnegative per-cell weight per visit.")
        weights = share_array * unit_w
    else:
        if anisotropy is None:
            raise ValueError("Supply either anisotropy or per_cell_weights.")
        rho = _as_float(anisotropy, "anisotropy")
        weights = angular_information(share_array, rho)
    informative = times[weights > 0]
    target = inflation * psi_needed(power, alpha, method)
    if len(informative) < 2:
        return np.inf, np.full(len(times), np.inf)
    # Test periodic geometry before evaluating the score. An absolute
    # threshold on PPS would call low weights or a small nonzero gap an alias.
    turns = float(gap) * (informative - informative[0]) / period
    nearest = np.rint(turns)
    tolerance = 4 * np.finfo(float).eps * np.abs(nearest)
    if np.all(np.abs(turns - nearest) <= tolerance):
        return np.inf, np.full(len(times), np.inf)
    scale = weights.max()
    unit = float(separation(gap, times, weights / scale, readout=readout)) * scale
    if not np.isfinite(unit) or unit <= 0:
        raise ArithmeticError("The positive separation is outside floating-point range.")
    # Python integers preserve finite budgets above int64 for weak signals.
    total = Fraction(float(target)) / Fraction(unit)
    counts = [ceil(total * share) for share in shares]
    dtype = np.int64 if max(counts) <= np.iinfo(np.int64).max else object
    return sum(counts), np.asarray(counts, dtype=dtype)


@dataclass
class ZivZakai:
    """Ziv-Zakai risk for rates uniform on the domain and uniform initial phase.

    ``mse`` and ``large_error`` use the binary error P(h) of the closest laws:
    rigorous=True uses P(h) >= (1 - d(h))/2, so both are lower bounds that hold for
    every estimator; rigorous=False uses the Gaussian approximation Phi(-sqrt(Psi)/2),
    which tracks the performance of efficient estimators and is used for planning.
    """
    mse: float
    large_error: float
    local_mse: float


def ziv_zakai(times, weights, domain_width, *, large_error=np.pi / 2, rigorous=False,
              resolution=64, readout="axial"):
    """Ziv-Zakai bound (rigorous) or planning risk (default) built from PPS.

    With T the width of the rate domain and f(h) = (T - h) P(h), valley-filled as
    V(h) = max_{u >= h} f(u):
        mean squared error   >= (1/T) int_0^T h V(h) dh,
        P(|error| >= Delta)  >= (2/T) V(2 Delta).
    For an exact alias P = 1/2, which reproduces the 25% floor of equal spacing.
    """
    _, period, _ = _readout_params(readout)
    t, w = _times_weights(times, weights)
    T = float(domain_width)
    span = max(np.ptp(t), 1e-12)
    info = effective_information(t, w, readout=readout)
    count = int(np.ceil(resolution * T * span / period)) + 1
    count = max(count, 4097)
    # Sample the threshold and exact aliases even when they fall between ticks.
    target = np.clip(2 * large_error, 0, T)
    aliases = exact_aliases(t, w, T, readout=readout)
    grid = np.union1d(np.linspace(0, T, count), np.append(aliases, target))
    psi = separation(grid, t, w, readout=readout)
    psi[np.searchsorted(grid, aliases)] = 0.0
    if rigorous:
        binary = (1 - tv_bound(psi)) / 2
    else:
        binary = norm.cdf(-np.sqrt(np.maximum(psi, 0)) / 2)
    f = (T - grid) * binary
    valley = np.maximum.accumulate(f[::-1])[::-1]
    if rigorous:
        # On [h_i,h_{i+1}] the continuous tail supremum is at least the
        # sampled tail starting at h_{i+1}. Integrate h times that lower step.
        mse = float(np.dot(np.diff(grid**2), valley[1:]) / (2*T))
        p_large = float(min(1.0, 2 / T * valley[np.searchsorted(grid, target)]))
    else:
        integrand = grid * valley
        mse = float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(grid)) / T)
        p_large = float(min(1.0, 2 / T * np.interp(target, grid, valley)))
    local = np.inf if info == 0 else 1 / info
    return ZivZakai(mse, p_large, float(local))


@dataclass
class RiskProxy:
    """Union-bound predictions of whole-domain performance built from PPS."""
    large_error: float
    mse: float
    local_mse: float
    minima: np.ndarray
    minima_psi: np.ndarray


def risk_proxy(times, weights, domain_width, *, large_error=np.pi / 2, readout="axial"):
    """Predicted large-error probability and mean squared error for rates uniform on the domain.

    Each local minimum h_j of Psi is a competing branch. A rate within the domain has
    an expected 2(1 - h_j/domain_width) competitors at distance h_j, and the
    most powerful test between the closest laws confuses them with probability
    Phi(-sqrt(Psi(h_j))/2). The MSE adds h_j^2 times these probabilities to the local
    term 1/I_e. For an exact alias the confusion probability is 1/2.
    """
    _readout_params(readout)
    t, w = _times_weights(times, weights)
    if len(np.unique(t[w > 0])) < 2:
        # With a uniform rate and a phase nuisance, the observations carry no
        # rate information. The domain midpoint minimizes both Bayes risks.
        width = float(domain_width)
        if width <= 0 or large_error < 0:
            raise ValueError("Use positive domain width and a nonnegative error threshold.")
        prob = max(0.0, 1.0 - 2 * large_error / width)
        return RiskProxy(prob, width**2 / 12, np.inf, np.zeros(0), np.zeros(0))
    gaps, psi = local_minima(t, w, domain_width, readout=readout)
    info = effective_information(t, w, readout=readout)
    local = 1 / info
    mass = np.clip((domain_width - gaps) / (domain_width / 2), 0, None)
    confusion = norm.cdf(-np.sqrt(np.maximum(psi, 0)) / 2)
    remote = gaps >= large_error
    p_large = float(min(1.0, np.sum(mass[remote] * confusion[remote])))
    mse = float(local + np.sum(mass * gaps**2 * confusion))
    return RiskProxy(p_large, mse, float(local), gaps, psi)
