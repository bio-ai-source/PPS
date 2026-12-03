"""Calibrated profile-likelihood rate set (PLR set) for the Fig. 3 schedules.

For each schedule:
  1. one Monte Carlo critical value c_alpha from 200,000 null draws at rate 0 and
     phase 0 (the null law of T(v) is the same at every rate and phase);
  2. 4,000 experiments at the true rate 3pi/4 and phase 0.23, recording coverage
     (T(truth) <= c_alpha), exclusion of the rival -pi/4 (T(rival) > c_alpha) and the
     joint event;
  3. a pathwise invariance check: the statistic computed at (rate v, phase phi) from
     rotated moments equals the statistic at (0, 0) from the unrotated moments.

Optional (--plugin): the plug-in variant with per-visit radial parameters estimated
from the sample eigenvalues (r_hat = |Z|, a_hat = trace/2), on the three named and
five random schedules, with (a) the critical value of the plug-in statistic computed
at the true radial parameters and (b) a per-experiment parametric bootstrap at the
estimated radial parameters.

    python plr.py            # main validation, about 15 minutes with 4 processes
    python plr.py --plugin   # plug-in variant, about 10 minutes
"""
import argparse
from multiprocessing import Pool

import numpy as np

import common as cm

SEED = 20261201
CALIBRATION_DRAWS = 200_000
EXPERIMENTS = 4_000


def streams():
    return np.random.SeedSequence(SEED).spawn(3 * 88)


def calibrate(times, counts, rng, draws, chunk=20_000, plugin=False, a=cm.A):
    """Monte Carlo null sample of T at rate 0, phase 0; returns (critical value, sample)."""
    t = np.asarray(times)
    r = cm.radii(t)
    c = cm.weights(t, counts)
    sample = []
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        z, ahat = cm.eigenbasis_moments(r, counts, rng, size, a=a)
        coefficients = plugin_weights(z, ahat, counts) if plugin else c
        sample.append(cm.plr_statistic(z, t, coefficients, 0.0))
    sample = np.concatenate(sample)
    return cm.upper_quantile(sample), sample


def plugin_weights(z, ahat, counts):
    rhat = np.abs(z)
    return np.asarray(counts, dtype=float)[None, :] * rhat / (ahat**2 - rhat**2)


def order_statistic_interval(sample, alpha=cm.ALPHA, z=1.96):
    """Distribution-free 95% interval for the (1 - alpha) quantile from the sorted sample."""
    s = np.sort(sample)
    B = len(s)
    centre = (1 - alpha) * B
    half = z * np.sqrt(B * alpha * (1 - alpha))
    lo, hi = int(np.floor(centre - half)), int(np.ceil(centre + half))
    return float(s[max(lo, 0)]), float(s[min(hi, B - 1)])


def validate(job):
    index, label, times = job
    t = np.asarray(times)
    counts = [cm.N_CELLS] * 3
    seq = streams()
    critical, sample = calibrate(t, counts, np.random.default_rng(seq[3 * index]), CALIBRATION_DRAWS)
    low, high = order_statistic_interval(sample)
    rng = np.random.default_rng(seq[3 * index + 1])
    z_tilde, _ = cm.eigenbasis_moments(cm.radii(t), counts, rng, EXPERIMENTS)
    z = cm.rotate(z_tilde, t, cm.TRUTH, cm.PHASE)
    c = cm.weights(t, counts)
    t_truth = cm.plr_statistic(z, t, c, cm.TRUTH)
    t_rival = cm.plr_statistic(z, t, c, cm.RIVAL)
    # pathwise invariance: the truth statistic equals the eigenbasis statistic at (0, 0)
    deviation = float(np.max(np.abs(t_truth - cm.plr_statistic(z_tilde, t, c, 0.0))))
    kept = t_truth <= critical
    excluded = t_rival > critical
    psi_value = float(cm.psi(cm.H, t, counts)[0])
    return dict(index=index, schedule=label, time_1=t[0], time_2=t[1], time_3=t[2],
                profiled_KL_to_rival=psi_value / 2, critical_value=critical,
                critical_low=low, critical_high=high, calibration_draws=CALIBRATION_DRAWS,
                null_mean=float(sample.mean()), null_p50=float(np.median(sample)),
                experiments=EXPERIMENTS, truth_kept=int(kept.sum()),
                rival_excluded=int(excluded.sum()), joint=int((kept & excluded).sum()),
                invariance_max_deviation=deviation)


def plugin_job(job):
    index, label, times = job
    t = np.asarray(times)
    counts = [cm.N_CELLS] * 3
    seq = np.random.SeedSequence([SEED, 7, index])
    calib, data, boot = (np.random.default_rng(s) for s in seq.spawn(3))
    oracle_critical, _ = calibrate(t, counts, calib, 100_000, plugin=True)
    experiments, bootstrap = 500, 500
    z_tilde, ahat = cm.eigenbasis_moments(cm.radii(t), counts, data, experiments)
    z = cm.rotate(z_tilde, t, cm.TRUTH, cm.PHASE)
    c_hat = plugin_weights(z, ahat, counts)
    t_truth = cm.plr_statistic(z, t, c_hat, cm.TRUTH)
    t_rival = cm.plr_statistic(z, t, c_hat, cm.RIVAL)
    boot_critical = np.empty(experiments)
    rhat = np.abs(z)
    for e in range(experiments):
        # parametric bootstrap at the estimated per-visit radial parameters of this
        # experiment: covariance diag(a_hat_k + r_hat_k, a_hat_k - r_hat_k) at visit k
        zb, ab = cm.eigenbasis_moments(rhat[e], counts, boot, bootstrap, a=ahat[e])
        cb = plugin_weights(zb, ab, counts)
        boot_critical[e] = cm.upper_quantile(cm.plr_statistic(zb, t, cb, 0.0))
    return dict(index=index, schedule=label, time_1=t[0], time_2=t[1], time_3=t[2],
                experiments=experiments, bootstrap_draws=bootstrap,
                oracle_calibrated_critical=oracle_critical,
                oracle_kept=int((t_truth <= oracle_critical).sum()),
                oracle_joint=int(((t_truth <= oracle_critical) & (t_rival > oracle_critical)).sum()),
                bootstrap_critical_median=float(np.median(boot_critical)),
                bootstrap_kept=int((t_truth <= boot_critical).sum()),
                bootstrap_joint=int(((t_truth <= boot_critical) & (t_rival > boot_critical)).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", action="store_true")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    schedules = cm.load_schedules()
    if args.plugin:
        chosen = [i for i, (label, _, _) in enumerate(schedules) if label != "random"][-3:]
        chosen += [i for i, (label, _, _) in enumerate(schedules) if label == "random"][:5]
        jobs = [(i, schedules[i][0], schedules[i][1]) for i in sorted(chosen)]
        with Pool(args.processes) as pool:
            rows = pool.map(plugin_job, jobs)
        cm.write_rows(cm.RESULTS / "plr-plugin.csv", rows)
        for row in rows:
            print(row)
        return
    jobs = [(i, label, times) for i, (label, times, _) in enumerate(schedules)]
    with Pool(args.processes) as pool:
        rows = []
        for row in pool.imap(validate, jobs):
            rows.append(row)
            print(f"{row['index']:2d} {row['schedule']:10s} KL={row['profiled_KL_to_rival']:8.3f} "
                  f"c={row['critical_value']:6.3f} kept={row['truth_kept']} "
                  f"excl={row['rival_excluded']} joint={row['joint']}", flush=True)
    cm.write_rows(cm.RESULTS / "plr-validation.csv", rows)


if __name__ == "__main__":
    main()
