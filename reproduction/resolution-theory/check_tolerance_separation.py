"""Verify near-overlap KL at general schedules and the shifted-visit timing bounds."""
import argparse
import csv
from pathlib import Path

import numpy as np


def clipped_profile(offsets, weights, eta):
    """Global phase minimum of twice the family KL, by pieces of a trigonometric sum."""
    offsets = np.asarray(offsets, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if eta >= np.pi / 4:
        return 0.0
    # Break at a clipped flank, change of sign, or antipode of an offset.
    boundaries = np.array([0, -2 * eta, 2 * eta, np.pi / 2])
    cuts = np.unique(np.r_[0.0, (boundaries[:, None] - offsets).ravel() % np.pi, np.pi])

    def evaluate(phase):
        distances = np.abs((phase + offsets + np.pi / 2) % np.pi - np.pi / 2)
        return weights @ np.sin(np.maximum(distances - 2 * eta, 0.0)) ** 2

    best = min(evaluate(x) for x in cuts)
    for left, right in zip(cuts[:-1], cuts[1:]):
        midpoint = (left + right) / 2
        centred = (midpoint + offsets + np.pi / 2) % np.pi - np.pi / 2
        active = np.abs(centred) > 2 * eta
        if not np.any(active):
            return 0.0
        corrected = offsets[active] - 2 * eta * np.sign(centred[active])
        resultant = weights[active] @ np.exp(2j * corrected)
        if resultant != 0:
            candidate = (-np.angle(resultant) / 2) % np.pi
            if left < candidate < right:
                best = min(best, evaluate(candidate))
    return best


def two_groups(left, right, residual):
    """Evaluate twice the KL for two residual offsets, avoiding cancellation at zero."""
    total = left + right
    product = left * right
    phase_cross = np.sin(residual) ** 2
    modulus = np.hypot(left - right, 2 * np.sqrt(product) * np.cos(residual))
    return 2 * product * phase_cross / (total + modulus)


def check_exact_forms():
    rng = np.random.default_rng(34608)
    for _ in range(100):
        distance = rng.uniform(0.001, np.pi / 2)
        shift = rng.uniform(0, np.pi)
        offsets = shift + np.array([0, distance, 0])
        weights = rng.lognormal(size=3)
        for eta in (0.0, rng.uniform(0, distance / 4), distance / 4, 0.7):
            expected = two_groups(weights[0] + weights[2], weights[1],
                                  max(distance - 4 * eta, 0))
            np.testing.assert_allclose(clipped_profile(offsets, weights, eta), expected,
                                       rtol=1e-9, atol=2e-14)

    # Three distinct shortest arcs tie in the second example. Coincident endpoints and
    # strictly interior offsets occur in the first. The third spans more than 90 degrees.
    cases = [([0, 0, 13, 43, 71], [1, 3, 29, 13, 2]),
             ([0, 60, 120], [2, 4, 25]),
             ([0, 44, 92, 125], [3, 42, 5, 11])]
    for offsets_deg, weights in cases:
        offsets = np.deg2rad(offsets_deg)
        unique, inverse = np.unique(offsets, return_inverse=True)
        grouped = np.bincount(inverse, weights=weights)
        gaps = np.diff(unique, append=unique[0] + np.pi)
        largest = gaps.max()
        endpoint_pairs = [(grouped[i], grouped[(i + 1) % len(grouped)])
                          for i in np.flatnonzero(np.isclose(gaps, largest))]
        critical = (np.pi - largest) / 4
        for gap in (0.01, 0.001, 0.0001):
            observed = clipped_profile(offsets, weights, critical - gap)
            expected = min(two_groups(left, right, 4 * gap)
                           for left, right in endpoint_pairs)
            np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=2e-14)
        coefficient = min(16 * left * right / (left + right)
                          for left, right in endpoint_pairs)
        np.testing.assert_allclose(observed / gap ** 2, coefficient, rtol=1e-6)


def timing_bounds():
    # A 60-degree/hour gap over visits at 0, 31/12 and 6 hours.
    times = np.array([0.0, 31 / 12, 6.0])
    d = np.max(np.abs((np.deg2rad(60 * times) + np.pi / 2) % np.pi - np.pi / 2))
    np.testing.assert_allclose(np.rad2deg(d), 25)
    rows = []
    for tolerance in [0, 2, 5, 6.25, 10, 15]:
        residual = max(d - 4 * np.deg2rad(tolerance), 0)
        if residual < 1e-14:
            residual = 0.0
        low = (np.sin(residual / 2) / np.sin(d / 2)) ** 2
        high = (np.sin(residual) / np.sin(d)) ** 2
        for relative in np.geomspace(1e-7, 1e7, 81):
            ratio = two_groups(1, relative, residual) / two_groups(1, relative, d)
            assert low - 1e-12 <= ratio <= high + 1e-12
        rows.append(dict(offset_gap_deg=25, per_family_tolerance_deg=tolerance,
                         residual_offset_gap_deg=round(np.rad2deg(residual), 10),
                         min_KL_fraction=low, sup_KL_fraction=high,
                         inf_cell_multiplier=1 / high if high else "inf",
                         max_cell_multiplier=1 / low if low else "inf"))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("tolerance-separation.csv"))
    args = parser.parse_args()
    check_exact_forms()
    rows = timing_bounds()
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Two-offset profiles, tied and unique covering arcs, and retained KL bounds verified.")
