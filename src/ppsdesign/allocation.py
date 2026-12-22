"""Check a cell allocation against a global bound for one specified rate gap."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .core import _as_float, _readout_params, _times_weights, separation


@dataclass
class AllocationCertificate:
    """PPS per allocated cell, numerical upper bounds, and their disk witness."""
    score: float
    upper_bound: float
    outside_support_upper_bound: float | None
    dual: np.ndarray


def allocation_certificate(times, weights, gap, counts, *, upper_weights=None, dual=None,
                           readout="axial"):
    """Evaluate a proposed integer allocation under Supplementary Notes 3 and 8.

    Weights are per-cell angular (axial) or directional (directed) information.
    With upper_weights, weights gives the lower endpoints of a coordinatewise
    uncertainty box. Its lower corner attains the worst score for each allocation.
    Times and gap use compatible units, with angles in radians. At least one cell
    must be allocated.

    The returned upper bound applies to all allocations on these candidate
    times at this gap. The outside-support bound applies to integer allocations
    of the same total budget that use a time with a proposed count of zero.
    If all times are occupied that bound is None. A disk witness may be given
    in coordinates centred at times[0], or estimated by convex optimization.
    Bounds are evaluated in floating point. The accompanying verification
    scripts check the manuscript examples with outward-rounded arithmetic.
    """
    harmonic, _, _ = _readout_params(readout)
    t, w = _times_weights(times, weights)
    n = _as_float(counts, "counts")
    if n.shape != w.shape or np.any(n < 0) or np.any(n != np.floor(n)) or n.sum() <= 0:
        raise ValueError("Supply one nonnegative integer count per time and a positive total.")
    if np.ndim(gap) != 0 or not np.isfinite(gap):
        raise ValueError("Supply one finite rate difference in radians per time unit.")
    if upper_weights is not None:
        high = _as_float(upper_weights, "upper_weights")
        if high.shape != w.shape or np.any(high < w):
            raise ValueError("Each upper weight must be at least its lower weight.")

    phase = harmonic * float(gap) * t
    axes = np.column_stack((np.cos(phase), np.sin(phase)))
    if dual is not None:
        u = _as_float(dual, "dual")
        if u.shape != (2,) or np.linalg.norm(u) > 1 + 1e-12:
            raise ValueError("The disk witness must have two coordinates and norm at most one.")
    elif not np.any(w):
        u = np.zeros(2)
    else:
        # Scale the epigraph for stable optimization across weight magnitudes.
        half = (w / w.max()) / 2
        vectors = half[:, None] * axes
        derivative = np.column_stack((vectors, np.ones(len(t))))
        constraints = [
            {"type": "ineq", "fun": lambda z: z[2] - half + vectors @ z[:2],
             "jac": lambda z: derivative},
            {"type": "ineq", "fun": lambda z: 1 - z[:2] @ z[:2],
             "jac": lambda z: np.array([-2*z[0], -2*z[1], 0.])},
        ]
        fit = minimize(lambda z: z[2], [0., 0., 0.5], method="SLSQP",
                       jac=lambda z: np.array([0., 0., 1.]), constraints=constraints,
                       options={"ftol": 1e-12, "maxiter": 1000})
        if not np.isfinite(fit.x).all():
            raise RuntimeError("The disk fit did not yield a finite witness.")
        # Any feasible witness gives a bound, including an early optimizer stop.
        u = fit.x[:2]
    u = u / max(1.0, np.linalg.norm(u))
    # Stable near an alias: 1 - u.a = (||a-u||^2 + 1-||u||^2)/2 for ||a||=1.
    c = w * (np.sum((axes-u)**2, axis=1) + max(0.0, 1.0-u@u)) / 4
    upper = float(c.max())
    budget = n.sum()
    score = float(separation(gap, t, w*(n / budget), readout=readout))
    outside = None
    if np.any(n == 0):
        outside = float(upper - (upper - c[n == 0].max()) / budget)
    return AllocationCertificate(score, upper, outside, u)
