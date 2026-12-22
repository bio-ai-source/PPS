"""KL when a rival may change both ordered variances separately at every time.

Run python profile_eigenvalues.py --output source-data/free-eigenvalues.csv
to reproduce the eigenvalue-refitting checks of Supplementary Note 3 and run the independent matrix checks.
Intervals use real-arithmetic bounds evaluated in ordinary double precision.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from pps import separation


def variance_profile_terms(angle, n, ratio):
    """Return the minimized directional KL contributions for the specified angles."""
    # Axial distance, allowing the selected direction to be reversed.
    distance = np.abs((angle + np.pi / 2) % np.pi - np.pi / 2)
    residual = np.sin(2 * np.minimum(distance, np.pi / 4)) ** 2
    s = ratio ** 2 / ((1 - ratio) * (1 + ratio))
    return 0.5 * n * np.log1p(s * residual)


def profile_enclosure(h, times, counts, contrast, intervals=16384):
    """Bound the infimum over one common relative phase, in nats.

    contrast[k] = (major variance - minor variance) / their sum at time k.
    Magnitudes of the variances otherwise cancel.
    """
    times = np.asarray(times, dtype=float)
    n = np.asarray(counts, dtype=float)
    ratio = np.asarray(contrast, dtype=float)
    # separation validates the design and the per-time contrasts.
    psi, _ = separation(h, times, n, ratio, 1.0)
    if np.ndim(h) != 0 or not isinstance(intervals, int) or intervals < 1:
        raise ValueError("Provide one finite gap and a positive integer number of intervals.")
    q = 4 * n * ratio**2 / ((1 - ratio) * (1 + ratio))
    if not np.any(q):
        return 0.0, 0.0
    width = np.pi / intervals
    phase = (np.arange(intervals) + 0.5) * width
    offsets = h * (times - times[0])
    angles = phase[:, None] + offsets
    # The integrand increases with distance to the nearest multiple of pi.
    # Within a phase bin each such distance can decrease by at most width/2.
    distances = np.abs((angles + np.pi / 2) % np.pi - np.pi / 2)
    local_lower = variance_profile_terms(np.maximum(0, distances - width / 2), n, ratio).sum(axis=1)
    local_upper = variance_profile_terms(angles, n, ratio).sum(axis=1)
    fixed_phase = -0.5 * np.angle(np.dot(q, np.exp(2j * offsets)))
    fixed_candidate = variance_profile_terms(fixed_phase + offsets, n, ratio).sum()
    lower = max(float(psi) * (1 - np.max(ratio)**2) / 8, local_lower.min())
    upper = min(float(psi) / 2, fixed_candidate, local_upper.min())
    # Modulo pi and floating point can disagree by roundoff at exact aliases.
    # Pad displayed numerical endpoints; this is not directed interval arithmetic.
    padding = 32 * np.finfo(float).eps * (1 + np.sum(q)) * (1 + np.max(np.abs(offsets)))
    return max(0.0, float(lower) - padding), float(upper) + padding


def check_matrix_oracle():
    """Directly minimize 2-D Gaussian KL over ordered variances, including isotropy."""
    rng = np.random.default_rng(84017)
    for delta in np.r_[0.0, np.pi / 4, np.pi / 2, rng.uniform(-np.pi, np.pi, 40)]:
        a = rng.uniform(0.2, 3)
        ratio = rng.uniform(0, 0.93)
        true = np.diag([a * (1 + ratio), a * (1 - ratio)])
        rot = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
        def matrix_kl(params):
            log_low, log_gap = params
            rival = rot @ np.diag(np.exp([log_low + log_gap, log_low])) @ rot.T
            return 0.5 * (np.trace(np.linalg.solve(rival, true)) - 2
                          + np.linalg.slogdet(rival)[1] - np.linalg.slogdet(true)[1])
        fit = minimize(matrix_kl, (np.log(a), 0.1), bounds=[(None, None), (0, None)],
                       method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9})
        expected = variance_profile_terms(delta, 1, ratio)
        if not np.isclose(fit.fun, expected, atol=1e-9, rtol=1e-8):
            raise AssertionError((delta, fit.fun, expected))
    for _ in range(24):
        t = np.sort(rng.uniform(0, 2, 4))
        r = rng.uniform(0, 0.85, 4)
        n = rng.integers(2, 90, 4)
        h = rng.uniform(-8, 8)
        lo, hi = profile_enclosure(h, t, n, r, 2048)
        test_phase = np.arange(20001) * np.pi / 20001
        grid = variance_profile_terms(test_phase[:, None] + h*(t-t[0]), n, r).sum(axis=1).min()
        if not lo <= grid + 1e-9 or not hi >= grid - 1e-5 or lo > hi + 1e-9:
            raise AssertionError((lo, hi, grid))
    assert profile_enclosure(2.0, [0, 1], [3, 2], [0, 0]) == (0.0, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('source-data/free-eigenvalues.csv'))
    args = parser.parse_args()
    check_matrix_oracle()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['schedule', 't0', 't1', 't2', 'h', 'fixed_KL', 'relaxed_KL_lower', 'relaxed_KL_upper'])
        for label, t in [('Regular', [0, .5, 1]), ('Near alias', [0, 1, 1.01]),
                         ('Nonuniform', [0, .29, .73])]:
            r = .2 * np.exp(-2*np.array(t))
            for h in (np.pi, 2 * np.pi):
                fixed, _ = separation(h, t, [8000]*3, r, 1)
                bounds = profile_enclosure(h, t, [8000]*3, r)
                writer.writerow([label, *t, h, float(fixed)/2, *bounds])


if __name__ == '__main__':
    main()
