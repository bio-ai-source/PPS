"""Check the direction-only identities and reproduce the supplement's six Gaussian-design examples.

Run python angular-directions/check_angular.py from the reproduction directory.
The angular calculation requires only NumPy. Output CSV is saved beside this script.
"""
import csv
from pathlib import Path

import numpy as np


def quadrature_kl(contrast, delta):
    """Integrate the density of the original (undoubled) angle in Cartesian coordinates."""
    angle = np.arange(32768) * (2 * np.pi / 32768)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    eigenvalues = np.array([1 + contrast, 1 - contrast])
    rotate = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
    precision = np.diag(1 / eigenvalues)
    reference = np.einsum('ij,jk,ik->i', unit, precision, unit)
    rival = np.einsum('ij,jk,ik->i', unit, rotate @ precision @ rotate.T, unit)
    # Density relative to uniform angular measure; the determinant is shared by both laws.
    weights = 1 / (np.sqrt(eigenvalues.prod()) * reference)
    np.testing.assert_allclose(weights.mean(), 1., rtol=0., atol=1e-12)
    return np.mean(weights * np.log(rival / reference))


def angular_phase_bounds(times, gap, contrasts, counts, grid_size=65536):
    strength = contrasts**2 / (1 - contrasts**2)
    phase = np.arange(grid_size) * (np.pi / grid_size)
    mismatch = phase[:, None] + gap * times
    objective = np.log1p(strength * np.sin(mismatch)**2) @ counts
    upper = float(objective.min())
    # The closest grid point is within half a step of a stationary global minimum.
    # For log(1+s*sin²(x)), |second derivative| <= 2*s+s² on the whole real line.
    curvature_bound = float(np.dot(counts, 2 * strength + strength**2))
    error = curvature_bound * (np.pi / grid_size)**2 / 8
    # Real-arithmetic enclosure evaluated in double precision, with a rounding allowance.
    rounding = 64 * np.finfo(float).eps * (1 + np.sum(counts * strength))
    return max(0., upper - error - rounding), upper + rounding


def main():
    errors = []
    for contrast in (0., .05, .2, .6, .9, .99):
        for delta in (0., .02, .35, .7, np.pi / 2, np.pi, -.43):
            strength = contrast**2 / (1 - contrast**2)
            analytic = np.log1p(strength * np.sin(delta)**2)
            errors.append(abs(analytic - quadrature_kl(contrast, delta)))
    if max(errors) > 1e-12:
        raise AssertionError(f'Quadrature failed, maximum discrepancy {max(errors)}')
    print(f'{len(errors)} independent quadratures, maximum discrepancy {max(errors):.3g} nats')
    schedules = {'Regular': (0., .5, 1.), 'Near alias': (0., 1., 1.01),
                 'Nonuniform': (0., .29, .73)}
    rows = []
    for schedule, times in schedules.items():
        times = np.asarray(times)
        contrasts = .2 * np.exp(-2 * times)
        counts = np.full(len(times), 8000)
        for gap in (np.pi, 2 * np.pi):
            low, high = angular_phase_bounds(times, gap, contrasts, counts)
            q = 4 * counts * contrasts**2 / (1 - contrasts**2)
            psi = (q.sum() - abs(np.dot(q, np.exp(2j * gap * times)))) / 2
            # Allow for subtractive cancellation in psi at an exact alias.
            if low > psi / 4 + 1e-10 or high < (1 - max(contrasts)**2) * psi / 4 - 1e-10:
                raise AssertionError((schedule, gap, low, high, psi))
            rows.append((schedule, *times, gap, low, high))
    with Path(__file__).with_name('angular-kl.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('schedule', 't0', 't1', 't2', 'gap_rad_per_time',
                         'angular_KL_lower_nats', 'angular_KL_upper_nats'))
        writer.writerows(rows)


if __name__ == '__main__':
    main()
