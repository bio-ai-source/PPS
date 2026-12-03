"""Periodic phase projection for the three-visit RPE1 schedule."""
from itertools import product

import numpy as np


def interval_summary(centers, radii, times):
    """Union of feasible rate intervals after eliminating the common phase on every lift."""
    period = np.pi
    bound = np.pi/2  # 90 degrees per hour
    centers = (centers + period/2) % period - period/2
    # Fix the first phase lift at zero. The allowed slope, the offset between
    # two centres, and their combined radii bound the lift indices.
    lifts = [range(-int(np.floor(2 + t*bound/period)), int(np.floor(2 + t*bound/period)) + 1)
             for t in times[1:]]
    choices = np.asarray([(0, a, b) for a, b in product(*lifts)])
    lifted = centers[:, None, :] + period * choices[None, :, :]
    lo = np.full(lifted.shape[:2], -bound)
    hi = np.full(lifted.shape[:2], bound)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        # Pairwise overlap of lifted phase intervals on the real line is
        # necessary and sufficient for their common intersection.
        delta = lifted[:, :, j] - lifted[:, :, i]
        width = (radii[:, i] + radii[:, j])[:, None]
        dt = times[j]-times[i]
        lo = np.maximum(lo, (delta-width)/dt)
        hi = np.minimum(hi, (delta+width)/dt)
    empty = lo > hi + 1e-13
    lo[empty], hi[empty] = np.inf, -np.inf
    order = np.argsort(lo, axis=1)
    lo, hi = np.take_along_axis(lo,order,axis=1), np.take_along_axis(hi,order,axis=1)
    valid = np.isfinite(lo)
    prev = np.full_like(lo, -np.inf)
    prev[:, 1:] = np.maximum.accumulate(hi, axis=1)[:, :-1]
    separate = valid & (lo > prev + 1e-12)
    n_components = separate.sum(axis=1)
    # Each sorted interval contributes only its part extending the previous union.
    width = np.zeros_like(lo)
    np.subtract(hi, np.maximum(prev,lo), out=width, where=valid)
    total = np.rad2deg(np.maximum(0, width).sum(axis=1))
    hull = np.zeros(len(lo))
    np.subtract(hi.max(axis=1), lo[:,0], where=n_components>0, out=hull)
    return n_components, total, np.rad2deg(hull)
