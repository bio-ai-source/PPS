"""Maximin (Hunt-Stein) power for excluding a pre-specified rival under unknown phase.

H0: rate = rival (any phase) against H1: rate = rival + h (any phase), h = pi, known
radial parameters. The most powerful rotation-invariant test rejects for large

    S = log I0(|X(rival + h)|) - log I0(|X(rival)|),

the log ratio of phase-integrated likelihoods (Wijsman's representation). Its size
and power do not depend on the phases, so one Monte Carlo null sample (rate 0) and
one alternative sample (rate h) determine them; by the Hunt-Stein theorem this
power is the maximin power over all level-alpha tests.

As a cross-check, the closest-law Neyman-Pearson power (rival fixed at its
KL-closest phase) is also simulated; its exact value is archived in
rival-power/gaussian-power.csv.

    python maximin.py           # 88 schedules, about 2 minutes
"""
import argparse
from multiprocessing import Pool

import numpy as np

import common as cm

SEED = 20261202
NULL_DRAWS = 100_000
ALTERNATIVE_DRAWS = 50_000


def maximin_power(times, counts, h, rng, null_draws=NULL_DRAWS, alternative_draws=ALTERNATIVE_DRAWS,
                  epsilon=cm.EPSILON, damping=cm.DAMPING):
    t = np.asarray(times)
    r = cm.radii(t, epsilon, damping)
    c = cm.weights(t, counts, epsilon=epsilon, damping=damping)
    z0, _ = cm.eigenbasis_moments(r, counts, rng, null_draws)
    s0 = cm.invariant_log_ratio(z0, t, c, 0.0, h)
    critical = cm.upper_quantile(s0)
    z1, _ = cm.eigenbasis_moments(r, counts, rng, alternative_draws)
    s1 = cm.invariant_log_ratio(cm.rotate(z1, t, h, 0.0), t, c, 0.0, h)
    return critical, int((s1 > critical).sum()), alternative_draws, float((s0 > critical).mean())


def closest_np_power(times, counts, h, rng, draws=50_000):
    """Monte Carlo Neyman-Pearson power between the two closest laws (cross-check)."""
    t = np.asarray(times)
    r = cm.radii(t)
    c = cm.weights(t, counts)
    q = cm.angular_information(t, counts)
    b = np.angle(np.dot(q, np.exp(2j * h * t))) / 2       # KL-closest phase of the rate-0 law
    def llr(z):
        x_alt = (c * z * np.exp(-2j * h * t)).sum(axis=1)
        x_null = (c * z).sum(axis=1)
        return np.real(x_alt) - np.real(np.exp(-2j * b) * x_null)
    z0, _ = cm.eigenbasis_moments(r, counts, rng, draws)
    critical = cm.upper_quantile(llr(cm.rotate(z0, t, 0.0, b)))
    z1, _ = cm.eigenbasis_moments(r, counts, rng, draws)
    return float((llr(cm.rotate(z1, t, h, 0.0)) > critical).mean())


def job(item):
    index, label, times, archived = item
    counts = [cm.N_CELLS] * 3
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
    critical, hits, draws, size = maximin_power(times, counts, cm.H, rng)
    row = dict(index=index, schedule=label, time_1=times[0], time_2=times[1], time_3=times[2],
               profiled_KL_to_rival=float(archived["profiled_KL_to_rival"]),
               maximin_critical=critical, maximin_hits=hits, maximin_draws=draws,
               maximin_power=hits / draws, null_rejection_check=size)
    if label != "random" and label != "path":
        row["np_power_mc"] = closest_np_power(times, counts, cm.H, rng)
    else:
        row["np_power_mc"] = ""
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    items = [(i, label, times, archived) for i, (label, times, archived) in enumerate(cm.load_schedules())]
    with Pool(args.processes) as pool:
        rows = pool.map(job, items)
    cm.write_rows(cm.RESULTS / "maximin-power.csv", rows)
    for row in rows:
        if row["np_power_mc"] != "":
            print(row)
    print(f"Wrote {len(rows)} maximin powers.")


if __name__ == "__main__":
    main()
