"""Finite-budget planning for three independent axial or directional snapshots.

Times use hours and rates use degrees/hour when period=180 or 360 degrees.
The complex pilot statistic is the centred second moment for an axis or the
mean relative to a fixed origin for a direction. Covariances are per cell.
"""
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
except ImportError:  # Optional acceleration for exhaustive design searches.
    def njit(**kwargs):
        return lambda function: function


@dataclass(frozen=True)
class PilotArcs:
    """Simulated arcs and per-cell phase information of the complex moment.

    Multiply ``information`` by four to obtain the per-cell weight for PPS.
    """
    counts: np.ndarray
    centres: np.ndarray
    radii: np.ndarray
    information: np.ndarray


def pilot_arc_draws(moment, covariance, counts, draws, seed, alpha=0.05, visits_per_design=3):
    """Simulate the projected moment ellipse; angles and radii are in turns."""
    m = np.asarray(moment, complex)
    v = np.asarray(covariance, float)
    counts = np.unique(counts)
    if (m.ndim != 1 or v.shape != (len(m), 2, 2) or not np.isfinite(m).all()
            or not np.isfinite(v).all() or not np.allclose(v, v.swapaxes(-1, -2))
            or len(counts) == 0 or np.any(counts < 2) or np.any(counts != counts.astype(int))
            or draws < 1 or visits_per_design < 2 or not 0 < alpha < 1):
        raise ValueError("Invalid pilot moments, covariance, counts, draws or level.")
    eigen, vec = np.linalg.eigh(v)
    if np.any(eigen < -1e-12 * np.maximum(1., abs(v).max(axis=(1, 2)))[:, None]):
        raise ValueError("Pilot covariance must be positive semidefinite.")
    root = vec * np.sqrt(np.maximum(eigen, 0))[:, None, :]
    standard = np.random.default_rng(seed).standard_normal((len(m), draws, 2))
    noise = np.einsum("tij,trj->tri", root, standard)
    centres = np.empty((len(counts), len(m), draws))
    radii = np.empty_like(centres)
    critical = -2 * np.log(alpha / visits_per_design)
    for k, count in enumerate(counts):
        x = m.real[:, None] + noise[:, :, 0] / np.sqrt(count)
        y = m.imag[:, None] + noise[:, :, 1] / np.sqrt(count)
        q = critical * v / count
        xx, yy = x*x - q[:, 0, 0, None], y*y - q[:, 1, 1, None]
        xy = x*y - q[:, 0, 1, None]
        spread = np.hypot(xx - yy, 2*xy)
        big, small = (xx + yy + spread)/2, (xx + yy - spread)/2
        direction = np.arctan2(2*xy, xx - yy)/2
        direction += np.where(x*np.cos(direction) + y*np.sin(direction) < 0, np.pi, 0)
        centres[k] = direction / (2*np.pi)
        half = np.arctan2(np.sqrt(np.maximum(-small, 0)), np.sqrt(np.maximum(big, 0)))
        radii[k] = np.where(big <= 0, 0.5, half / (2*np.pi))
    tangent = np.stack((-np.sin(np.angle(m)), np.cos(np.angle(m))), axis=1)
    var = np.einsum("ti,tij,tj->t", tangent, v, tangent)
    info = np.divide(abs(m)**2, var, out=np.zeros_like(var), where=var > 0)
    return PilotArcs(counts, centres, radii, info)


@njit(inline="always")
def _inside(distance, radius):
    return abs(distance - round(distance)) <= radius + 1e-13


@njit(inline="always")
def _fits(a, b, c, u, v, w):
    # Every nonempty intersection contains a lower endpoint, including full arcs.
    return ((_inside(a-u-b, v) and _inside(a-u-c, w))
            or (_inside(b-v-a, u) and _inside(b-v-c, w))
            or (_inside(c-w-a, u) and _inside(c-w-b, v)))


@njit(cache=True)
def _has_rate(a, b, c, u, v, w, t1, t2, lower, upper):
    # Lift arcs at visits 1 and 2 to the line relative to visit 0. Intersect
    # the three pairwise slope intervals, which is sufficient on the line.
    if upper < lower:
        return False
    d1, d2 = b-a, c-a
    for j in range(int(np.ceil(t1*lower-d1-u-v)), int(np.floor(t1*upper-d1+u+v))+1):
        l1 = max(lower, (d1+j-u-v)/t1)
        h1 = min(upper, (d1+j+u+v)/t1)
        for k in range(int(np.ceil(t2*l1-d2-u-w)), int(np.floor(t2*h1-d2+u+w))+1):
            l2 = max(l1, (d2+k-u-w)/t2, (c-b+k-j-v-w)/(t2-t1))
            h2 = min(h1, (d2+k+u+w)/t2, (c-b+k-j+v+w)/(t2-t1))
            if l2 <= h2:
                return True
    return False


@njit(cache=True)
def _hits(centres, radii, visits, sizes, tolerance, phases, references, times, limits):
    result = np.zeros(len(visits), dtype=np.int64)
    for j in range(len(visits)):
        i0, i1, i2 = visits[j]
        n0, n1, n2 = sizes[j]
        for k in range(centres.shape[2]):
            a, b, c = centres[n0, i0, k], centres[n1, i1, k], centres[n2, i2, k]
            u = min(.5, radii[n0, i0, k] + tolerance[j])
            v = min(.5, radii[n1, i1, k] + tolerance[j])
            w = min(.5, radii[n2, i2, k] + tolerance[j])
            kept = False
            for r in range(references):
                if _fits(a-phases[r, i0], b-phases[r, i1], c-phases[r, i2], u, v, w):
                    kept = True
                    break
            if kept:
                for r in range(references, len(phases)):
                    if _fits(a-phases[r, i0], b-phases[r, i1], c-phases[r, i2], u, v, w):
                        kept = False
                        break
            if kept and len(limits):
                t1, t2 = times[i1]-times[i0], times[i2]-times[i0]
                kept = not (_has_rate(a,b,c,u,v,w,t1,t2,limits[0],limits[1]) or
                            _has_rate(a,b,c,u,v,w,t1,t2,limits[2],limits[3]))
            result[j] += kept
    return result


def forecast_joint_success(arcs, times, visits, counts, reference_rates, rivals,
                           period, tolerance, correction=0., *, domain=None, confinement=None):
    """Fraction retaining a reference and excluding every rival for each plan.

    visits and counts have one row per plan. tolerance is a nonnegative
    per-plan allowance in angle units. correction may be a fixed historical
    nonlinear angular offset at each available time. Supply both domain and
    confinement to require that the complete compatible set lies in a band.
    """
    times = np.asarray(times, float)
    visits, counts = np.asarray(visits), np.asarray(counts)
    rates = np.r_[np.atleast_1d(reference_rates), np.atleast_1d(rivals)]
    tol = np.broadcast_to(np.asarray(tolerance, float), (len(visits),))
    correction = np.broadcast_to(np.asarray(correction, float), times.shape)
    if (visits.ndim != 2 or visits.shape[1] != 3 or visits.shape != counts.shape
            or not np.issubdtype(visits.dtype, np.integer) or not np.all(np.isin(counts, arcs.counts))
            or times.shape != arcs.information.shape or np.any(visits < 0)
            or np.any(visits >= len(times)) or np.any(np.diff(times[visits], axis=1) <= 0)
            or period <= 0 or not np.isfinite(period) or np.any(tol < 0) or not np.isfinite(tol).all()
            or not np.isfinite(times).all() or not np.isfinite(correction).all()
            or np.size(reference_rates) == 0 or np.size(rivals) == 0 or not np.isfinite(rates).all()):
        raise ValueError("Invalid schedule, counts, period, rates, correction or angular allowance.")
    limits = np.empty(0)
    if domain is not None or confinement is not None:
        if (domain is None or confinement is None or len(domain)!=2 or len(confinement)!=2
                or not np.isfinite([*domain, *confinement]).all()
                or not domain[0] <= confinement[0] < confinement[1] <= domain[1]):
            raise ValueError("Supply a finite confinement interval inside the rate domain.")
        left, right = np.asarray(confinement)/period
        limits = np.array([domain[0]/period, np.nextafter(left, -np.inf),
                           np.nextafter(right, np.inf), domain[1]/period])
    phases = rates[:, None] * times / period
    centres = arcs.centres - (correction/period)[None, :, None]
    hits = _hits(centres, arcs.radii, visits, np.searchsorted(arcs.counts, counts),
                 tol / period, phases, np.size(reference_rates), times, limits)
    return hits / arcs.centres.shape[-1]


def geometry_scores(times, visits, counts, info, gaps, period):
    """Worst named-gap PPS, normalized window loss and local rate information.

    Use per-cell PPS weights for ``info``, i.e. ``4 * arcs.information`` for
    either a second-moment axis or a directed mean. Give gaps and period in
    consistent angle units (180 or pi for axes, 360 or 2*pi for directions).
    The local information refers to rates expressed in radians per unit time.
    """
    if period in (180., np.pi):
        local_scale = 1.
    elif period in (360., 2 * np.pi):
        local_scale = .25
    else:
        raise ValueError("Use 180 or pi for an axis, 360 or 2*pi for a direction.")
    t = np.asarray(times)[visits]
    w = np.asarray(info)[visits] * counts
    total = w.sum(axis=1)
    signal = np.exp(2j*np.pi*np.outer(np.asarray(times), gaps)/period)
    modulus = abs(np.einsum("dk,dkr->dr", w, signal[visits])).max(axis=1)
    pps = np.maximum(total - modulus, 0.)/2
    safe = np.where(total > 0, total, 1.)
    centre = (w*t).sum(axis=1)/safe
    local = local_scale * (w*(t-centre[:, None])**2).sum(axis=1)
    return pps, 2*pps/safe, local
