"""Estimate a covariance anisotropy profile from independent pilot cells."""

import numpy as np


def pilot_profile(times, x, y):
    """Return sorted (time, anisotropy, cell_count) rows for two fixed coordinates.

    Each row of the input describes one pilot observation. The coordinates are
    centred separately within each visit and retain their original relative scale.
    """
    columns = [np.asarray(v, dtype=float) for v in (times, x, y)]
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in columns):
        raise ValueError("Supply finite, nonempty time, x and y columns.")
    if len({len(v) for v in columns}) != 1:
        raise ValueError("Each pilot cell needs a time and two coordinates.")
    times, x, y = columns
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
