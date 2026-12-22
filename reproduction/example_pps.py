"""Regenerate the independent Gaussian schedule check and a worked raw-cell fit.

Run python example_pps.py from any directory. Optional --output DIR keeps the
packaged results intact. Uses independent random streams for the two schedules.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from pps import amplitude_fit, design_bounds, gaussian_rate_set, sample_matrices, separation

N = 8000
REPLICATIONS = 5000
SEED = 604217
TRUTH = 0.75 * np.pi
RIVAL = -0.25 * np.pi
PHASE = 0.23
DOMAIN = (-np.pi, np.pi)
SCHEDULES = {"near_alias": [0.0, 1.0, 1.01], "nonuniform": [0.0, 0.29, 0.73]}


def covariances(times):
    radii = .2 * np.exp(-2 * np.asarray(times))
    angles = 2 * (PHASE + TRUTH * np.asarray(times))
    cosine, sine = radii * np.cos(angles), radii * np.sin(angles)
    return np.array([[[1+c, s], [s, 1-c]] for c,s in zip(cosine, sine)])


def gaussian_scatter(scale, rng, reps):
    # Bartlett factor for a Wishart_2(scale, N) with known zero mean.
    factor = np.zeros((reps, 2, 2))
    factor[:, 0, 0] = np.sqrt(rng.chisquare(N, size=reps))
    factor[:, 1, 0] = rng.standard_normal(reps)
    factor[:, 1, 1] = np.sqrt(rng.chisquare(N-1, size=reps))
    product = np.linalg.cholesky(scale) @ factor
    return (product @ product.transpose(0, 2, 1)) / N


def interval(hits):
    lower = 0. if hits == 0 else beta.ppf(.025, hits, REPLICATIONS-hits+1)
    upper = 1. if hits == REPLICATIONS else beta.ppf(.975, hits+1, REPLICATIONS-hits)
    return float(lower), float(upper)


def inside(rate, intervals):
    return any(lo <= rate <= hi for lo, hi in intervals)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    streams = np.random.SeedSequence(SEED).spawn(len(SCHEDULES) + 1)
    counts = [N]*3
    with (output/'schedule-design.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['schedule', 'effective_information', 'min_KL_to_rival', 'kappa_lower', 'kappa_upper'])
        for name, times in SCHEDULES.items():
            radii = .2*np.exp(-2*np.array(times))
            psi, info = separation(TRUTH-RIVAL, times, counts, radii, 1.)
            writer.writerow([name, info, psi/2, *design_bounds(times, counts, radii, 1., DOMAIN)])
    with (output/'schedule-check.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['schedule', 'event', 'successes', 'draws', 'fraction', 'exact_95_low', 'exact_95_high'])
        for index, (name, times) in enumerate(SCHEDULES.items()):
            rng = np.random.default_rng(streams[index])
            batches = [gaussian_scatter(s, rng, REPLICATIONS) for s in covariances(times)]
            hits = np.zeros(3, dtype=int)
            for matrices in zip(*batches):
                accepted = gaussian_rate_set(times, counts, matrices, DOMAIN)
                truth = inside(TRUTH, accepted)
                hits += [truth, truth and not inside(RIVAL, accepted), len(accepted) > 1]
            for event, number in zip(('truth_in_set', 'truth_in_rival_out', 'multiple_components'), hits):
                writer.writerow([name, event, number, REPLICATIONS, number/REPLICATIONS, *interval(number)])

    rng = np.random.default_rng(streams[-1])
    times = SCHEDULES['nonuniform']
    groups = [rng.multivariate_normal([0, 0], s, N) for s in covariances(times)]
    counts, matrices = sample_matrices(groups)
    fit = amplitude_fit(times, counts, matrices, DOMAIN, grid_size=1601)
    psi, info = separation(TRUTH-RIVAL, times, counts, .2*np.exp(-2*np.array(times)), 1.)
    record = dict(times=times, counts=counts.tolist(), raw_second_moments=matrices.tolist(),
                  true_rate=TRUTH, rival=RIVAL, true_phase=PHASE, domain=DOMAIN, alpha=.05,
                  phase_profiled_KL_to_rival=float(psi/2), effective_information=info,
                  apls_rate=fit.rate, apls_phase=fit.phase, fitted_amplitudes=fit.amplitudes.tolist(),
                  kappa_bounds=design_bounds(times, counts, .2*np.exp(-2*np.array(times)), 1., DOMAIN),
                  apls_objective=fit.objective, apls_excess_bound=fit.excess_bound,
                  gaussian_rate_intervals=gaussian_rate_set(times, counts, matrices, DOMAIN))
    (output/'worked-fit.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'example-outputs')
    main(parser.parse_args().output)
