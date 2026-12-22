"""Matched-draw estimation benchmark for the two named Gaussian acquisition schedules."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pps import amplitude_fit
from validate_pps import DOMAIN, N, radii, scatter

SEED = 913206
GRID_SIZE = 1601
TRUTH = 3 * np.pi / 4
PHASE = 0.23
METHODS = ("APLS", "equal_weight_phasor", "known_radial_ML", "domain_midpoint")
DESIGNS = {"near_alias": [0.0, 1.0, 1.01], "nonuniform": [0.0, 0.29, 0.73]}


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(times, rng, n_draws):
    """Gaussian scatter from covariance-aligned Bartlett draws rotated to the true axis."""
    truths = rng.choice([-TRUTH, TRUTH], size=n_draws)
    batches = []
    for time, radius in zip(times, radii(times)):
        base = scatter(np.diag([1 + radius, 1 - radius]), rng, n_draws)
        theta = PHASE + time * truths
        rotations = np.empty_like(base)
        rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(theta)
        rotations[:, 1, 0] = np.sin(theta)
        rotations[:, 0, 1] = -np.sin(theta)
        batches.append(rotations @ base @ rotations.transpose(0, 2, 1))
    return truths, np.stack(batches, axis=1)


def fit_all(matrices, times, grid, steering, oracle_weights):
    counts = np.full(len(times), N)
    fit = amplitude_fit(times, counts, matrices, DOMAIN, grid_size=len(grid))
    moments = (matrices[:, 0, 0] - matrices[:, 1, 1]) / 2 + 1j * matrices[:, 0, 1]
    unweighted = grid[np.argmax(abs(steering @ moments))]
    oracle = grid[np.argmax(abs(steering @ (moments * oracle_weights)))]
    return np.array([fit.rate, unweighted, oracle, 0.0])


def verify_oracle(matrices, times, oracle_weights):
    """Check differences in the unprofiled phasor score against matrix Gaussian log likelihood."""
    differences = []
    for rate, phase in [(0.4, 0.1), (-2.1, 0.8), (2.9, 0.2)]:
        angle = 2 * (phase + rate * times)
        radius = radii(times)
        cov = np.empty_like(matrices)
        cov[:, 0, 0] = 1 + radius * np.cos(angle)
        cov[:, 1, 1] = 1 - radius * np.cos(angle)
        cov[:, 0, 1] = cov[:, 1, 0] = radius * np.sin(angle)
        matrix_loglik = -N / 2 * np.sum(np.linalg.slogdet(cov)[1] +
                                         np.trace(np.linalg.solve(cov, matrices), axis1=1, axis2=2))
        z = (matrices[:, 0, 0] - matrices[:, 1, 1]) / 2 + 1j * matrices[:, 0, 1]
        score = np.real(np.sum(oracle_weights * z * np.exp(-1j * angle)))
        differences.append(matrix_loglik - score)
    np.testing.assert_allclose(differences, differences[0], rtol=1e-12, atol=1e-9)


def mc_interval(values):
    """Pointwise two-sided normal MC interval for a mean, also used for paired differences."""
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    offset = norm.ppf(0.975) * se
    return float(mean), float(se), float(mean - offset), float(mean + offset)


def binomial_interval(count, n_draws):
    low = 0.0 if count == 0 else beta.ppf(0.025, count, n_draws - count + 1)
    high = 1.0 if count == n_draws else beta.ppf(0.975, count + 1, n_draws - count)
    return low, high


def run(output, n_draws):
    if n_draws < 2:
        raise ValueError("At least two independent Monte Carlo draws are required.")
    output.mkdir(parents=True, exist_ok=True)
    draws, summaries, contrasts, checks = [], [], [], []
    streams = np.random.SeedSequence(SEED).spawn(len(DESIGNS))
    grid = np.linspace(*DOMAIN, GRID_SIZE)
    fine_grid = np.linspace(*DOMAIN, 2 * (GRID_SIZE - 1) + 1)
    for (label, schedule), stream in zip(DESIGNS.items(), streams):
        times = np.array(schedule)
        radius = radii(times)
        weights = N * radius / (1 - radius**2)
        steering = np.exp(-2j * grid[:, None] * times)
        fine_steering = np.exp(-2j * fine_grid[:, None] * times)
        truths, matrices = generate(times, np.random.default_rng(stream), n_draws)
        verify_oracle(matrices[0], times, weights)
        estimates = np.array([fit_all(m, times, grid, steering, weights) for m in matrices])
        n_check = min(100, n_draws)
        fine = np.array([fit_all(m, times, fine_grid, fine_steering, weights) for m in matrices[:n_check]])
        for j, name in enumerate(METHODS):
            movement = abs(fine[:, j] - estimates[:n_check, j])
            checks.append(dict(schedule=label, method=name, checked_draws=n_check,
                               max_abs_rate_difference=np.max(movement),
                               coarse_fine_differences_gt_pi_over_2=np.sum(movement > np.pi / 2)))
        for i, truth in enumerate(truths):
            row = dict(schedule=label, draw=i + 1, generating_rate=truth)
            row.update(zip(METHODS, estimates[i]))
            draws.append(row)
        errors = estimates - truths[:, None]
        losses = errors**2
        for j, name in enumerate(METHODS):
            count = int(np.sum(abs(errors[:, j]) >= np.pi / 2))
            mean, se, lo, hi = mc_interval(losses[:, j])
            low_p, high_p = binomial_interval(count, n_draws)
            summaries.append(dict(schedule=label, method=name, draws=n_draws, mse=mean, mcse=se,
                                  mse_lower95=lo, mse_upper95=hi, large_error_count=count,
                                  large_error_fraction=count/n_draws, fraction_lower95=low_p,
                                  fraction_upper95=high_p))
            if j:
                mean, se, lo, hi = mc_interval(losses[:, 0] - losses[:, j])
                contrasts.append(dict(schedule=label, comparator=name, draws=n_draws,
                                      mse_APLS_minus_comparator=mean, paired_mcse=se,
                                      paired_lower95=lo, paired_upper95=hi))
        print(f"{label}: {n_draws} draws completed", flush=True)
    write_table(output / "replicates.csv", draws)
    write_table(output / "estimator-summary.csv", summaries)
    write_table(output / "paired-contrasts.csv", contrasts)
    write_table(output / "grid-check.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000, help="per schedule, independently drawn")
    args = parser.parse_args()
    run(args.output, args.draws)
