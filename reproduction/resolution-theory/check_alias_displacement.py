"""Reproduce the single-visit displacement table and check the local branch expansion.

Run in the released source tree with 'python resolution-theory/check_alias_displacement.py'.
The optional --paper argument selects another copy of the source tree.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

BASE = np.array([0.0, 1.0 / 3, 2.0 / 3, 1.0])
H0 = 3 * np.pi
REMOTE = (np.pi / 2, 4 * np.pi)
ROOT = Path(__file__).resolve().parent
CELLS = 1600


def angular_weights(times):
    radius = 0.18 * np.exp(-1.8 * times)
    return 4 * CELLS * radius**2 / (1 - radius**2)


def divergence(gap, times, q):
    # Rationalized PPS/2 remains accurate even for tiny displacements.
    i, j = np.triu_indices(len(times), 1)
    diffs = times[j] - times[i]
    return np.sum(q[i] * q[j] * np.sin(gap * diffs)**2) / (
        q.sum() + abs(q @ np.exp(2j * gap * times))
    )


def two_group_kl(delta, moved, rest):
    square_sine = np.sin(delta)**2
    length = np.hypot(rest + moved * np.cos(2 * delta), moved * np.sin(2 * delta))
    return moved * rest * square_sine / (rest + moved + length)


def free_spectrum_kl(times, q, moved_index):
    """Quarter-turn formula and independent numerical profile of the original cost."""
    s = q / (4 * CELLS)
    costs = 0.5 * CELLS * np.log1p(s)
    expected = 0.0 if moved_index is None else min(
        costs[moved_index], np.delete(costs, moved_index).sum()
    )

    def phase_cost(phase):
        angle = np.asarray(phase)[..., None] + H0 * times
        cosine = np.maximum(np.cos(2 * angle), 0.)
        return 0.5 * CELLS * np.sum(np.log1p(s * (1 - cosine**2)), axis=-1)

    # The grid is staggered so the check also has to locate the best phase.
    step = np.pi / 2048
    grid = (np.arange(2048) + 0.37) * step
    center = grid[np.argmin(phase_cost(grid))]
    numerical = minimize_scalar(phase_cost, bounds=(center - step, center + step),
                                method="bounded", options={"xatol": 1e-13}).fun
    np.testing.assert_allclose(numerical, expected, atol=1e-10, rtol=1e-12)
    return expected


def turning_signal(gap, times, q):
    i, j = np.triu_indices(len(times), 1)
    diffs = times[j] - times[i]
    return np.sin(2 * np.asarray(gap)[..., None] * diffs) @ (q[i] * q[j] * diffs)


def minimum_remote(times, q):
    # Roots of the derivative of the squared spectral-window modulus.
    grid = np.linspace(*REMOTE, 8193)
    signal = turning_signal(grid, times, q)
    candidates = [*REMOTE]
    for left in np.where((signal[:-1] <= 0) & (signal[1:] > 0))[0]:
        root = brentq(turning_signal, grid[left], grid[left + 1], args=(times, q))
        candidates.append(root)
    return min((divergence(h, times, q), h) for h in candidates)


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def benchmark_table(paper):
    path = paper / "schedule-benchmark/results/selected-schedules.csv"
    names = {"Equal visits", "Classical window", "PPS", "Classical mirror"}
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["rule"]
            if name not in names:
                continue
            ticks = [0, int(row["first_tick"]), int(row["second_tick"]), 24]
            times = np.array(ticks) / 24
            q = angular_weights(times)
            changed = np.flatnonzero(np.abs(times - BASE) > 1e-12)
            if len(changed):
                (index,) = changed
                shift = times[index] - BASE[index]
                fixed = two_group_kl(H0 * shift, q[index], q.sum() - q[index])
                assert np.isclose(fixed, q[index] / 2)
            else:
                index, shift, fixed = None, 0.0, 0.0
            refitted = free_spectrum_kl(times, q, index)
            absolute_kl = divergence(H0, times, q)
            remote, worst_h = minimum_remote(times, q)
            assert np.isclose(absolute_kl, fixed, atol=1e-12)
            assert np.isclose(remote, float(row["min_remote_KL"]), atol=1e-10)
            assert np.isclose(worst_h, float(row["worst_gap"]), atol=1e-7)
            rows.append(dict(design=name, first_tick=ticks[1], second_tick=ticks[2],
                             moved_visit=(index + 1 if index is not None else ""),
                             displacement=shift, kl_at_initial_alias=fixed,
                             free_spectrum_kl_at_initial_alias=refitted,
                             min_remote_kl=remote, minimizing_gap=worst_h))
    assert len(rows) == len(names)
    return rows


def small_moves():
    weights = angular_weights(BASE)
    centered = BASE - np.average(BASE, weights=weights)
    direction = np.array([0.0, 0.0, 1.0, 0.0])
    mean_u = np.average(direction, weights=weights)
    c = np.dot(weights * centered, direction) / np.dot(weights, centered**2)
    residual = direction - mean_u - c * centered
    local_coefficient = H0**2 * np.dot(weights, residual**2) / 2
    fixed_coefficient = H0**2 * np.dot(weights, (direction - mean_u)**2) / 2
    rows = []
    for d in (-1/120, -1/1200, -1/12000, 1/12000, 1/1200, 1/120):
        times = BASE + d * direction
        q = angular_weights(times)
        root = brentq(turning_signal, H0 - .4, H0 + .4, args=(times, q))
        fixed = divergence(H0, times, q)
        local = divergence(root, times, q)
        assert local < fixed
        if abs(d) < 1e-4:
            assert abs(local / (local_coefficient * d**2) - 1) < .001
            assert abs(fixed / (fixed_coefficient * d**2) - 1) < .001
            assert abs((root - H0) / (-H0 * c * d) - 1) < .001
        rows.append(dict(displacement=d, fixed_gap_kl=fixed, refitted_gap=root,
                         refitted_gap_kl=local, predicted_refitted_gap=H0 - d * H0 * c,
                         fixed_quadratic_kl=fixed_coefficient * d**2,
                         refitted_quadratic_kl=local_coefficient * d**2))
    return rows


def check_phase_minima():
    # Direct angle-domain minimization independently tests the two-group identity,
    # including its clipped form when both slope families have tolerance eta.
    rng = np.random.default_rng(7143)
    for _ in range(40):
        moved, rest = rng.uniform(.1, 150, 2)
        angle = rng.uniform(-4 * np.pi, 4 * np.pi)
        eta = rng.uniform(0, np.pi / 10)
        length = abs((angle + np.pi / 2) % np.pi - np.pi / 2)

        def angular_cost(x):
            distance = np.abs((x + np.pi / 2) % np.pi - np.pi / 2)
            return np.sin(np.maximum(distance - 2 * eta, 0))**2

        def phase_cost(phase):
            return (rest * angular_cost(phase) + moved * angular_cost(phase + angle)) / 2

        step = np.pi / 8192
        grid = np.arange(8192) * step
        center = grid[np.argmin(phase_cost(grid))]
        actual = minimize_scalar(phase_cost, bounds=(center - step, center + step),
                                 method="bounded", options={"xatol": 1e-14}).fun
        expected = two_group_kl(max(length - 4 * eta, 0), moved, rest)
        assert abs(actual - expected) < 1e-9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    dump_csv(ROOT / "benchmark-alias.csv", benchmark_table(args.paper))
    dump_csv(ROOT / "small-displacements.csv", small_moves())
    check_phase_minima()
    print("Verified the four benchmark rows, the two-sided local expansion and 40 tolerance checks.")
