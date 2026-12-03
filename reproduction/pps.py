"""Reference implementation of phase-profiled separation (PPS) for planar snapshots.

The model is the rotating Ornstein--Uhlenbeck covariance experiment of the
manuscript: independent cells observed at known times, each centred Gaussian
with covariance a I + r_k Q(phi + omega t_k). Angles and rates are in radians
and radians per unit time.

Design quantities
    separation            PPS curve Psi(h) and effective information I_e
    tv_bound              d(h) = sqrt(1 - exp(-Psi/4)), the total-variation bound
    risk_lower_bound      two-point minimax lower bound for squared rate error
    length_lower_bound    lower bound on the expected length of an honest set
    exclusion_cap         upper bound on the probability of excluding a rival
    pair_certificate      closed-form unambiguous-pair lower bound on kappa
    design_bounds         rigorous enclosure of kappa = inf Psi(h)/h^2
    paired_divergence     separation contributed by genuinely paired cells

Analysis of acquired snapshots
    sample_matrices       per-time second-moment matrices
    amplitude_fit         amplitude-profiled least squares (APLS) on a rate grid,
                          with exact phase maximization and an objective certificate
    gaussian_rate_set     branch-complete projected Gaussian confidence set

The amplitude fit assumes a known zero mean. The confidence-set function supports
known or per-time estimated means. Numerical work uses double precision; the
interval certificates are exact in real arithmetic and are evaluated without
directed rounding.
"""
from dataclasses import dataclass
from math import ceil, floor
from functools import lru_cache

import numpy as np
from scipy.stats import t as student_t


def _vectors(times, counts):
    times = np.asarray(times, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if times.ndim != 1 or not len(times) or counts.shape != times.shape:
        raise ValueError("Supply one time and observation count per snapshot group.")
    if not np.isfinite(times).all() or not np.isfinite(counts).all():
        raise ValueError("Times and counts must be finite.")
    if np.any(counts < 1) or np.any(counts != np.floor(counts)):
        raise ValueError("Observation counts must be positive integers.")
    return times, counts


def _domain(domain):
    lower, upper = map(float, domain)
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("Use a bounded rate interval of positive width.")
    return lower, upper


def _weights(times, counts, amplitudes, isotropic_variance):
    """Return times and per-time angular Fisher information q_k = 4 n_k r_k^2 / (a^2 - r_k^2)."""
    times, counts = _vectors(times, counts)
    a = float(isotropic_variance)
    radii = np.asarray(amplitudes, dtype=float)
    if not np.isfinite(a) or a <= 0 or radii.shape != times.shape or not np.isfinite(radii).all():
        raise ValueError("Supply finite amplitudes and positive isotropic variance.")
    if np.any((radii < 0) | (radii >= a)):
        raise ValueError("Amplitudes must lie in [0,a).")
    ratio = radii / a
    return times, 4 * counts * ratio**2 / (((a - radii) / a) * (1 + ratio))


def separation(gaps, times, counts, amplitudes, isotropic_variance):
    """Return Psi(h) (twice the phase-minimized KL divergence) and effective information.

    Uses the pairwise form Psi = 2 sum_{k<l} q_k q_l sin^2(h g_kl) / (q_+ + |z(h)|),
    which avoids cancellation near h = 0.
    """
    times, weights = _weights(times, counts, amplitudes, isotropic_variance)
    gaps = np.asarray(gaps, dtype=float)
    if not np.isfinite(gaps).all():
        raise ValueError("Rate differences must be finite.")
    total = weights.sum()
    if total == 0:
        return np.zeros_like(gaps), 0.0
    times = times - times[0]
    phasor = np.exp(2j * gaps[..., None] * times) @ weights
    numerator = np.zeros_like(gaps)
    for k, time in enumerate(times):
        differences = time - times[:k]
        numerator += 2 * weights[k] * (np.sin(gaps[..., None] * differences)**2 @ weights[:k])
    information = np.dot(weights, (times - np.average(times, weights=weights))**2)
    return numerator / (total + np.abs(phasor)), float(information)


def tv_bound(psi):
    """Total-variation bound d = sqrt(1 - exp(-Psi/4)) for the closest pair of laws.

    It follows from the exact Gaussian Hellinger affinity and is never larger than
    the Pinsker bound min(1, sqrt(Psi)/2).
    """
    psi = np.asarray(psi, dtype=float)
    if np.any(psi < 0):
        raise ValueError("Separation values must be nonnegative.")
    return np.sqrt(-np.expm1(-psi / 4))


def risk_lower_bound(times, counts, amplitudes, isotropic_variance, domain, *, grid_size=16385):
    """Two-point lower bound sup_h h^2 (1 - d(h)) / 4 on the minimax squared rate error.

    The supremum is evaluated on an equally spaced grid of differences in [0, |Omega|]
    that includes both ends; any grid gives a valid lower bound. Returns the bound and
    the maximizing difference.
    """
    lower, upper = _domain(domain)
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("Use at least two grid points.")
    gaps = np.linspace(0, upper - lower, grid_size)
    psi, _ = separation(gaps, times, counts, amplitudes, isotropic_variance)
    # Rationalize 1 - d: for large Psi the direct subtraction rounds to zero.
    overlap = np.exp(-psi / 4) / (1 + tv_bound(psi))
    values = gaps**2 * overlap / 4
    index = int(np.argmax(values))
    return float(values[index]), float(gaps[index])


def length_lower_bound(rate, times, counts, amplitudes, isotropic_variance, domain, *,
                       alpha=.05, grid_size=20001):
    """Lower bound on E|C| at a true rate for any set with coverage >= 1-alpha everywhere.

    Returns a conservative discretization of the integral of [1 - alpha - d]_+.
    Like the other certificates, this bound is conservative in real arithmetic.
    """
    lower, upper = _domain(domain)
    if not lower <= rate <= upper or not 0 < alpha < 1:
        raise ValueError("Use a rate inside the domain and 0 < alpha < 1.")
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("Use at least two grid points.")
    rivals = np.linspace(lower, upper, grid_size)
    psi, information = separation(rivals - rate, times, counts, amplitudes, isotropic_variance)
    if information == 0:
        return (1 - alpha) * (upper - lower)
    inclusion = np.maximum(0, 1 - alpha - tv_bound(psi))
    # sqrt(Psi) is the minimum over phase of a weighted norm of sines.
    # Centering time at its weighted mean makes each such norm sqrt(I_e)-Lipschitz.
    # The derivative of sqrt(1-exp(-x^2/4)) for x >= 0 is bounded by 1/2.
    slope = np.sqrt(information) / 2
    half_width = np.diff(rivals) / 2
    # On each half-cell, integrate the positive part of the straight line
    # descending from its nearest grid value at the maximum possible slope.
    area = 0.0
    for heights in (inclusion[:-1], inclusion[1:]):
        reach = np.minimum(half_width, heights / slope)
        area += np.sum(reach * (heights - slope * reach / 2))
    return float(area)


def exclusion_cap(psi, alpha=.05):
    """Upper bound on the probability that an honest 1-alpha set excludes a rival."""
    if not 0 < alpha < 1:
        raise ValueError("Use 0 < alpha < 1.")
    return np.minimum(1., alpha + tv_bound(psi))


def pair_certificate(times, counts, amplitudes, isotropic_variance, domain):
    """Closed-form unambiguous-pair lower bound on kappa.

    I_W = (1/q_+) sum_{k<l} q_k q_l g_kl^2 sinc^2(min(|Omega| |g_kl|, pi)),
    where g_kl is the time gap and |Omega| = 2W is the width of the rate domain.
    Pairs with |Omega| |g_kl| >= pi contribute zero. I_W <= kappa <= I_e.
    """
    times, weights = _weights(times, counts, amplitudes, isotropic_variance)
    lower, upper = _domain(domain)
    total = weights.sum()
    if total == 0:
        return 0.
    width = upper - lower
    certificate = 0.
    for k in range(len(times)):
        for l in range(k):
            gap = abs(times[k] - times[l])
            if width * gap < np.pi:
                certificate += weights[k] * weights[l] * gap**2 * np.sinc(width * gap / np.pi)**2
    return float(certificate / total)


def design_bounds(times, counts, amplitudes, isotropic_variance, domain, *, intervals=4096):
    """Bound kappa = inf Psi(h)/h^2 over 0 < h <= domain width, for the given design.

    The analytic interval bounds are conservative in real arithmetic. Ordinary
    floating-point evaluation is used, without directed interval rounding.
    The enclosure converges as the maximum interval width tends to zero. Absolute rate origin drops out.
    """
    times, weights = _weights(times, counts, amplitudes, isotropic_variance)
    lower, upper = _domain(domain)
    if not isinstance(intervals, (int, np.integer)) or intervals < 1:
        raise ValueError("Use a positive number of search intervals.")
    total = weights.sum()
    if total == 0:
        return 0., 0.
    times = times - np.average(times, weights=weights)
    information = np.dot(weights, times**2)
    width = (upper - lower) / intervals
    middle = (np.arange(intervals) + 0.5) * width
    # The common weight factor cancels from the rationalized expression.
    fractions = weights / total
    harmonic = np.abs(np.exp(2j * middle[:, None] * times) @ fractions)
    denom_upper = 1 + np.minimum(1., harmonic + width * np.dot(fractions, abs(times)))
    numerator_lower = np.zeros(intervals)
    numerator_middle = np.zeros(intervals)
    at_end = 0.
    for j, time in enumerate(times):
        for i in range(j):
            lag = time - times[i]
            factor = 2 * weights[j] * fractions[i] * lag**2
            midpoint_sinc = np.abs(np.sinc(middle * lag / np.pi))
            numerator_middle += factor * midpoint_sinc**2
            numerator_lower += factor * np.maximum(0., midpoint_sinc - abs(lag)*width/4)**2
            at_end += factor * np.sinc((upper-lower)*lag/np.pi)**2
    end_denom = 1 + abs(np.exp(2j * (upper-lower) * times) @ fractions)
    lower_bound = float(np.min(numerator_lower / denom_upper))
    upper_bound = float(min(information, np.min(numerator_middle / (1+harmonic)), at_end/end_denom))
    return lower_bound, upper_bound


def paired_divergence(gaps, lag, pairs, isotropic_variance, damping):
    """Separation supplied by genuinely paired cells in the stationary isotropic benchmark.

    For m independent pairs observed at lag tau with endpoint variance a and
    transition factor c = exp(-damping tau), returns (Psi_pair, bhattacharyya), where
    Psi_pair = 8 m c^2 sin^2(h tau/2) / (a^2 - c^2) is twice the KL divergence and
    bhattacharyya = m log(1 + c^2 sin^2(h tau/2) / (a^2 - c^2)). Both are free of the
    initial phase and vanish exactly when h tau is a multiple of 2 pi.
    """
    gaps = np.asarray(gaps, dtype=float)
    a, tau, m = float(isotropic_variance), float(lag), float(pairs)
    if (not np.isfinite(gaps).all() or not np.isfinite([a, tau, m, damping]).all()
            or a < 1 or tau <= 0 or m < 0 or not m.is_integer() or damping <= 0):
        raise ValueError("Use a >= 1, a positive lag and damping, and a nonnegative pair count.")
    c2 = np.exp(-2 * damping * tau)
    denominator = (a - 1) * (a + 1) - np.expm1(-2 * damping * tau)
    signal = c2 * np.sin(gaps * tau / 2)**2 / denominator
    return 8 * m * signal, m * np.log1p(signal)


def sample_matrices(groups, *, center=False):
    """Return group counts and (unbiased if centered) second-moment matrices."""
    counts, matrices = [], []
    for group in groups:
        cells = np.asarray(group, dtype=float)
        if cells.ndim != 2 or cells.shape[1] != 2 or len(cells) <= int(center):
            raise ValueError("Each group must be an n by 2 matrix with enough cells.")
        if not np.isfinite(cells).all():
            raise ValueError("Cell coordinates must be finite.")
        residual = cells - cells.mean(axis=0) if center else cells
        counts.append(len(cells))
        matrices.append(residual.T @ residual / (len(cells) - int(center)))
    return np.asarray(counts), np.asarray(matrices)


def _matrices(matrices, count):
    values = np.asarray(matrices, dtype=float)
    if values.shape != (count, 2, 2) or not np.isfinite(values).all():
        raise ValueError("Supply one finite 2 by 2 second-moment matrix per time.")
    if not np.allclose(values, values.transpose(0, 2, 1), rtol=1e-12, atol=1e-14):
        raise ValueError("Moment matrices must be symmetric.")
    return (values + values.transpose(0, 2, 1)) / 2


@dataclass
class AmplitudeFit:
    rate: float
    phase: float
    amplitudes: np.ndarray
    objective: float
    excess_bound: float


def _profile_scores(z, counts, centered_times, rates):
    """Exact phase maximization of the APLS score at each rate (vectorized).

    For each rate the positive parts of the projections change sign at most 2K
    times on [0, pi); between sign changes the score is a constant plus a fourth
    harmonic in the phase, so its maximum is at an interval end or a stationary point.
    """
    rotated = z[None, :] * np.exp(-2j * rates[:, None] * centered_times[None, :])
    phase = np.angle(rotated) / 2
    breaks = np.concatenate([np.zeros((len(rates), 1)), (phase - np.pi/4) % np.pi,
                             (phase + np.pi/4) % np.pi, np.full((len(rates), 1), np.pi)], axis=1)
    breaks.sort(axis=1)
    left, right = breaks[:, :-1], breaks[:, 1:]
    middle = (left + right) / 2
    active = np.real(np.exp(-2j * middle[:, :, None]) * rotated[:, None, :]) > 0
    harmonic = np.einsum('gmk,k,gk->gm', active, counts, rotated**2)
    period = np.pi / 2
    stationary = np.angle(harmonic) / 4
    stationary = stationary + np.ceil((left - stationary) / period) * period
    candidates = np.concatenate([left, np.where(stationary <= right, stationary, np.nan)], axis=1)
    rays = np.maximum(0, np.real(np.exp(-2j * candidates[:, :, None]) * rotated[:, None, :]))
    scores = np.where(np.isnan(candidates), -np.inf, np.einsum('gck,k->gc', rays**2, counts))
    winner = np.argmax(scores, axis=1)
    index = np.arange(len(rates))
    return scores[index, winner], candidates[index, winner], rays[index, winner]


def amplitude_fit(times, counts, raw_matrices, domain, *, grid_size=401):
    """APLS with exact phase maximization at each grid rate and a gap bound.

    raw_matrices are group means of YY^T under a known zero mean. The returned
    phase is at time zero modulo pi. excess_bound bounds the excess of the returned
    objective over its continuous minimum on the domain; it certifies the objective,
    not uniqueness of the rate. Ties are resolved in favour of the smallest grid rate.
    """
    times, counts = _vectors(times, counts)
    values = _matrices(raw_matrices, len(times))
    lower, upper = _domain(domain)
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("Use at least two rate grid points.")
    z = (values[:, 0, 0] - values[:, 1, 1]) / 2 + 1j * values[:, 0, 1]
    energy = counts * abs(z)**2
    origin = np.average(times, weights=energy) if energy.sum() else times[0]
    centered_times = times - origin
    rates = np.linspace(lower, upper, grid_size)
    scores, phases, rays = _profile_scores(z, counts, centered_times, rates)
    best_index = int(np.argmax(scores))
    rate = rates[best_index]
    step = (upper - lower) / (grid_size - 1)
    bound = step**2 * np.dot(energy, centered_times**2)
    phase = (phases[best_index] - rate * origin) % np.pi
    best_amplitudes = rays[best_index].copy()
    residual = z - best_amplitudes * np.exp(2j*(phase + rate*times))
    return AmplitudeFit(float(rate), float(phase), best_amplitudes,
                        float(np.dot(counts, abs(residual)**2)), float(bound))


@lru_cache(maxsize=256)
def _critical(df, tail):
    return student_t.isf(tail / 2, df)


@lru_cache(maxsize=256)
def _variance_cutoff(dimension, size):
    from scipy.stats import f as fisher_f
    return fisher_f.ppf(size, dimension, dimension)


_PAD = 64 * np.finfo(float).eps


def _time_arcs(matrix, df, alpha_k, ordered):
    """Accepted axis angles at one time as closed arcs (lower, upper).

    Returns None when every angle is accepted. Without ordering the arcs repeat
    every pi/2 (major and minor axes are both accepted); with ordering they
    repeat every pi.
    """
    eig = np.linalg.eigvalsh(matrix)
    gap = eig[1] - eig[0]
    axis = np.arctan2(2 * matrix[0, 1], matrix[0, 0] - matrix[1, 1]) / 2
    if not ordered:
        rhs = 2 * _critical(int(df), alpha_k) * np.sqrt(eig[0]) * np.sqrt(eig[1]) / np.sqrt(df)
        if rhs >= gap:
            return None
        half = np.arcsin(min(1., np.nextafter(rhs / gap, np.inf))) / 2 + _PAD
        return [(axis - half, axis + half)]
    # Sidak split between the correlation pivot (size gamma) and the variance gate (size eta).
    eta = 0.1 * alpha_k
    gamma = (alpha_k - eta) / (1 - eta)
    rhs = 2 * _critical(int(df), gamma) * np.sqrt(eig[0]) * np.sqrt(eig[1]) / np.sqrt(df)
    cutoff = _variance_cutoff(int(df) + 1, eta)
    mean = (eig[0] + eig[1]) / 2
    gate = np.inf if gap == 0 else 2 * (1 - cutoff) * mean / ((1 + cutoff) * gap)
    if rhs >= gap and gate >= 1:
        return None
    if gate >= 1:
        beta = np.arcsin(min(1., np.nextafter(rhs / gap, np.inf)))
        return [(axis - beta/2 - _PAD, axis + beta/2 + _PAD),
                (axis + (np.pi - beta)/2 - _PAD, axis + (np.pi + beta)/2 + _PAD)]
    reach = np.arccos(-gate)               # accepted |2(theta - axis)| <= reach, reach in [pi/2, pi)
    if rhs >= gap:
        return [(axis - reach/2 - _PAD, axis + reach/2 + _PAD)]
    beta = np.arcsin(min(1., np.nextafter(rhs / gap, np.inf)))
    arcs = [(axis - beta/2 - _PAD, axis + beta/2 + _PAD)]
    if reach + 2 * _PAD >= np.pi - beta:
        arcs += [(axis + (np.pi - beta)/2 - _PAD, axis + reach/2 + _PAD),
                 (axis + np.pi - reach/2 - _PAD, axis + (np.pi + beta)/2 + _PAD)]
    return arcs


def _project(constraints, domain, period):
    """Rates in the domain for which one common phase meets one lifted arc at every time.

    constraints: list of (time, arcs). By Helly's theorem on the line, pairwise
    compatibility of the phase intervals is sufficient. Every periodic lift that
    can meet the domain is enumerated, so no branch is discarded.
    """
    constraints = sorted(constraints, key=lambda item: item[0])
    first_time, first_arcs = constraints[0]
    states = [(domain, [(first_time, lo, hi)]) for lo, hi in first_arcs]
    for time, arcs in constraints[1:]:
        next_states = []
        for (low, high), placed in states:
            _, first_lo, first_hi = placed[0]
            elapsed = time - first_time
            for lo, hi in arcs:
                j_min = ceil((first_lo + low*elapsed - hi) / period - 1e-13)
                j_max = floor((first_hi + high*elapsed - lo) / period + 1e-13)
                for lift in range(j_min, j_max + 1):
                    lbound, ubound = lo + lift*period, hi + lift*period
                    new_low, new_high = low, high
                    for old_time, old_l, old_u in placed:
                        delay = time - old_time
                        if delay == 0:
                            if lbound > old_u or old_l > ubound:
                                new_low, new_high = 1., 0.
                                break
                        else:
                            new_low = max(new_low, (lbound-old_u)/delay)
                            new_high = min(new_high, (ubound-old_l)/delay)
                    if new_low <= new_high:
                        next_states.append(((new_low, new_high), [*placed, (time, lbound, ubound)]))
        states = next_states
    merged = []
    for lower, upper in sorted(interval for interval, _ in states):
        if merged and lower <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(upper, merged[-1][1]))
        else:
            merged.append((lower, upper))
    return merged


def gaussian_rate_set(times, counts, matrices, domain, *, alpha=.05,
                      estimated_means=False, phase=None, ordered=False):
    """Branch-complete projected Gaussian confidence set for the rate.

    ordered=False: unordered correlation pivot with Bonferroni allocation alpha/K;
        both the major and the minor axis are accepted (period pi/2).
    ordered=True: Sidak allocation 1-(1-alpha)^(1/K) per time, split between the
        correlation pivot and a variance-ratio gate that requires the candidate
        axis to be the major axis (period pi). Valid when the rotating axis is the
        major axis at every time.
    Raw moments are used with known zero means. Pass centered group covariances
    and estimated_means=True when centering the data. Independent Gaussian cells
    with a common (possibly unknown) phase trajectory are assumed. Returns a list
    of closed intervals, which can be empty, disjoint or the whole domain.
    """
    times, counts = _vectors(times, counts)
    values = _matrices(matrices, len(times))
    domain = _domain(domain)
    if not 0 < alpha < 1 or (phase is not None and not np.isfinite(phase)):
        raise ValueError("Check the test size and phase.")
    df = counts.astype(int) - 1 - int(estimated_means)
    if np.any(df < 1):
        raise ValueError("At least two uncentered or three centered cells are required.")
    scales = np.max(np.abs(values), axis=(1, 2))
    if np.any(scales == 0):
        raise ValueError("A zero sample matrix is outside the pivot implementation.")
    values = values / scales[:, None, None]
    if np.any(np.linalg.eigvalsh(values)[:, 0] <= 0):
        raise ValueError("Singular sample covariance is outside the pivot implementation.")
    period = np.pi if ordered else np.pi / 2
    alpha_k = -np.expm1(np.log1p(-alpha) / len(times)) if ordered else alpha / len(times)
    constraints = []
    if phase is not None:
        constraints.append((0.0, [(float(phase % period), float(phase % period))]))
    for time, matrix, df_k in zip(times, values, df):
        arcs = _time_arcs(matrix, df_k, alpha_k, ordered)
        if arcs is not None:
            constraints.append((float(time), arcs))
    if len(constraints) <= 1 and not (len(constraints) == 1 and len(constraints[0][1]) == 0):
        return [domain]
    return _project(constraints, domain, period)
