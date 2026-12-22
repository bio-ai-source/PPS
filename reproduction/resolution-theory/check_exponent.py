"""Recompute fixed-pair exponents for Figure 3 from its schedules (h = pi).

Run from any location after placing this file in reproduction/resolution-theory/.
The curvature bound brackets the minimum on the entire phase circle.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
GRID_SIZE = 1 << 16


def exponent(times, radii, counts, gap, scale=1.0):
    s = radii**2 / (scale**2 - radii**2)
    phase_shift = gap * (times - times[0])
    q = 4 * counts * s
    b_kl = -np.angle(q @ np.exp(2j * phase_shift)) / 2
    pps = q @ np.sin(b_kl + phase_shift)**2
    def cost(b):
        return np.sum(counts * np.log1p(s * np.sin(np.asarray(b)[..., None] + phase_shift)**2), axis=-1) / 2
    grid = np.arange(GRID_SIZE) * (np.pi / GRID_SIZE)
    values = cost(grid)
    idx = int(np.argmin(values))
    radius = np.pi / GRID_SIZE
    refined = minimize_scalar(cost, method='bounded', bounds=(grid[idx] - radius, grid[idx] + radius))
    upper = min(float(values[idx]), float(refined.fun))
    # At a global minimum B'=0. The nearest grid point is within radius/2.
    curvature = np.sum(counts * (s + 0.5*s**2))
    lower = max(0.0, float(values[idx]) - curvature * radius**2 / 8)
    s_peak = max(s)
    gamma = np.log1p(s_peak) / s_peak if s_peak else 1.0
    assert lower <= upper + 1e-10
    assert gamma * pps / 8 <= upper + 1e-10
    assert lower <= pps / 8 + 1e-10
    return pps/8, lower, upper


def main():
    source = HERE.parent / 'source-data' / 'validation-exclusion.csv'
    with source.open(newline='') as stream:
        schedules = list(csv.DictReader(stream))
    rows = []
    for row in schedules:
        times = np.array([float(row[f'time_{k}']) for k in (1, 2, 3)])
        counts = np.full(3, 8000)
        radii = 0.20 * np.exp(-2 * times)
        pps8, lower, upper = exponent(times, radii, counts, np.pi)
        np.testing.assert_allclose(pps8, float(row['profiled_KL_to_rival'])/4, rtol=1e-10)
        rows.append([row['schedule'], *times, np.pi, pps8, lower, upper])
    with (HERE / 'branch-exponents.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['schedule', 'time_1', 'time_2', 'time_3', 'gap',
                         'PPS_over_8', 'exponent_lower', 'exponent_upper'])
        writer.writerows(rows)
    print('Verified', len(rows), 'designs; largest numerical enclosure width:',
          max(r[-1]-r[-2] for r in rows))


if __name__ == '__main__':
    main()
