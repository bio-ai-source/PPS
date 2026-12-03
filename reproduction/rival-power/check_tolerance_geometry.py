"""Independently verify the angular model-overlap threshold in degrees."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


def two_family_minimum(offsets):
    """Full feasibility calculation with separate true and rival angular deviations."""
    k = len(offsets)
    # Variables: relative phase, true deviations, rival deviations, maximum tolerance.
    objective = np.r_[0, np.zeros(2*k), 1]
    equalities = np.zeros((k, 2*k+2))
    inequalities = np.zeros((4*k, 2*k+2))
    for j in range(k):
        equalities[j, [0, 1+j, 1+k+j]] = [1, 1, -1]
        for side, index in enumerate((1+j, 1+k+j)):
            for direction, sign in enumerate((1, -1)):
                inequalities[4*j+2*side+direction, [index, -1]] = [sign, -1]
    bounds = [(-90, 90)] + [(None, None)]*(2*k) + [(0, 45)]
    best = np.inf
    # Offsets in [0,180), phase within [-90,90], deviations at most 45 each.
    # Only these translates can give zero equality residual.
    for lifts in product((-1, 0, 1), repeat=k):
        shifted = offsets + 180*np.array(lifts)
        result = linprog(objective, A_ub=inequalities, b_ub=np.zeros(4*k),
                         A_eq=equalities, b_eq=-shifted, bounds=bounds, method='highs')
        if result.success:
            best = min(best, result.fun)
    return best


def check_held_out_axes():
    """Measure the reference slope's best maximum discrepancy at the three shifted visits."""
    source = Path(__file__).resolve().parents[1] / "source-data" / "rpe1"
    with (source / "dense-reference.csv").open(newline="") as handle:
        dense = list(csv.DictReader(handle))
    with (source / "reference-summary.csv").open(newline="") as handle:
        references = list(csv.DictReader(handle))
    for row in references:
        origin = int(row["start_frame"])
        rate = float(row["reference_rate_deg_h"])
        frames = {origin + shift for shift in (0, 31, 72)}
        visits = [v for v in dense if int(v["start_frame"]) == origin and int(v["frame"]) in frames]
        assert len(visits) == 3
        residuals = [float(v["held_out_angle_deg"]) - rate*float(v["hours"]) for v in visits]
        angles = np.sort(np.mod(residuals, 180))
        gaps = np.diff(angles, append=angles[0] + 180)
        discrepancy = (180 - gaps.max()) / 2
        # Independently minimize the maximal wrapped residual over a fine intercept grid.
        phases = np.arange(180_000) / 1000
        wrapped = (angles[:, None] - phases[None, :] + 90) % 180 - 90
        grid_minimum = np.abs(wrapped).max(axis=0).min()
        assert abs(grid_minimum - discrepancy) <= 0.000501
        print(f"Shifted visits, origin {origin}: fitted-phase maximum discrepancy "
              f"{discrepancy:.4f} degrees.")


if __name__ == '__main__':
    rng = np.random.default_rng(2051)
    designs = [np.array([0, 155, 0])]
    for _ in range(31):
        designs.append(rng.uniform(0, 180, rng.integers(1, 5)))
    errors = []
    for x in designs:
        ordered = np.sort(x)
        gaps = np.diff(ordered, append=ordered[0] + 180)
        threshold = (180 - gaps.max())/4
        errors.append(abs(two_family_minimum(x) - threshold))
    assert max(errors) < 1e-10
    print(f'{len(designs)} two-family linear programs matched the circular-gap threshold '
          f'to {max(errors):.3g} degrees.')
    check_held_out_axes()
