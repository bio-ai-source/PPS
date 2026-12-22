"""Estimate axial anisotropy or directed mean-precision profiles from pilot cells."""

import numpy as np


def _validate_pilot_columns(times, x, y):
    columns = [np.asarray(v, dtype=float) for v in (times, x, y)]
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in columns):
        raise ValueError("Supply finite, nonempty time, x and y columns.")
    if len({len(v) for v in columns}) != 1:
        raise ValueError("Each pilot cell needs a time and two coordinates.")
    return columns


def pilot_profile(times, x, y):
    """Return sorted (time, anisotropy, cell_count) rows for two fixed coordinates.

    Each row of the input describes one pilot observation. The coordinates are
    centred separately within each visit and retain their original relative scale.
    """
    times, x, y = _validate_pilot_columns(times, x, y)
    rows = []
    for time in np.unique(times):
        mask = times == time
        points = np.column_stack((x[mask], y[mask]))
        if len(points) < 3:
            raise ValueError(f"Time {time:g} has fewer than three pilot cells.")
        centred = points - points.mean(axis=0)
        small, large = np.linalg.eigvalsh(centred.T @ centred)
        if small <= 0 or large <= 0:
            raise ValueError(f"Time {time:g} has singular covariance. Check the two coordinates.")
        rho = float((large - small) / (large + small))
        if not 0 <= rho < 1:
            raise ValueError(f"Time {time:g} has unresolved covariance anisotropy.")
        rows.append((float(time), rho, len(points)))
    return rows


def directed_pilot_profile(times, x, y, *, origin=None):
    """Return sorted (time, weight, cell_count) rows for a directed population mean.

    ``weight`` is the per-cell directional precision ``4 |m_k|^2 / v_perp,k``, where
    ``m_k`` is the visit centroid relative to ``origin`` (default: the equally weighted
    average of visit centroids) and ``v_perp,k`` is the unbiased sample variance along
    the direction perpendicular to ``m_k`` (Methods and Supplementary Note 9).
    """
    times, x, y = _validate_pilot_columns(times, x, y)
    unique_times = np.unique(times)
    groups = []
    for time in unique_times:
        points = np.column_stack((x[times == time], y[times == time]))
        if len(points) < 3:
            raise ValueError(f"Time {time:g} has fewer than three pilot cells.")
        groups.append((float(time), points))
    if origin is None:
        centre = np.mean([pts.mean(axis=0) for _, pts in groups], axis=0)
    else:
        centre = np.asarray(origin, dtype=float)
        if centre.shape != (2,) or not np.isfinite(centre).all():
            raise ValueError("origin must be a finite (x, y) pair.")
    rows = []
    for time, points in groups:
        shifted = points - centre
        mean = shifted.mean(axis=0)
        radius = float(np.hypot(mean[0], mean[1]))
        if radius == 0.0:
            rows.append((time, 0.0, len(points)))
            continue
        tangent = np.array([-mean[1], mean[0]]) / radius
        proj = (shifted - mean) @ tangent
        var_perp = float(np.var(proj, ddof=1))
        if var_perp <= 0.0:
            raise ValueError(f"Time {time:g} has zero tangential variance. Check the two coordinates.")
        weight = float(4.0 * radius**2 / var_perp)
        rows.append((time, weight, len(points)))
    return rows
