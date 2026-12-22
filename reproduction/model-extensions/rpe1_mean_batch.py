"""RPE1 illustration: rotating mean versus covariance axis under per-visit batch offsets.

Data: the 358 untreated control tracks (test.zip) in the six-hour window from frame 6
(0.5-6.5 h after the archived cycle origin). The rotation centre of the mean is taken from
the independent 5,188-track training cohort (other acquisition dates): the centroid of
its mean FUCCI loop over normalized cycle phase. Each replay emulates a destructive
experiment: 300 distinct tracks are drawn without replacement and split into three
visits of 100 cells, so no cell is observed twice. Per-visit isotropic offsets with SD
s in {0, 0.02, 0.05, 0.1, 0.2} label units emulate batch-specific staining or plate shifts.

Covariance-axis outputs (APLS rate estimate; moment-arc confidence set of the main text,
Bonferroni 0.05/3 per visit) use centred moments and are invariant to the offsets.
Mean-angle output: the rate maximizing |sum_k (M_k - c) e^{-i w t_k}| over [-90, 90] deg/h.

    python rpe1_mean_batch.py      # writes results/rpe1-mean-*.csv
"""
import csv
import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
import pps  # noqa: E402
from replay import load_labels, dense, moment_arcs, accepts, TEST, TRAIN  # noqa: E402

SEED = 2026113001
REPLAYS = 5000
ORIGIN = 6
SCHEDULES = {"equal": (0, 36, 72), "shifted": (0, 31, 72)}
OFFSETS = (0.0, 0.02, 0.05, 0.1, 0.2)       # 0.2 added beyond the planned levels to show the trend
DRAWS = 100
RATE_GRID_DEG = np.linspace(-90, 90, 1801)


def loop_centre(tracks, bins=100):
    loop = np.zeros((bins, 2))
    grid = (np.arange(bins) + .5) / bins
    for t in tracks.values():
        phase = np.arange(len(t)) / (len(t) - 1)
        loop += np.column_stack([np.interp(grid, phase, t[:, j]) for j in range(2)])
    loop /= len(tracks)
    centroid = loop.mean(axis=0)
    # algebraic (Kasa) circle fit to the loop
    A = np.c_[2 * loop, np.ones(bins)]
    b = np.sum(loop**2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return loop, centroid, sol[:2]


def mean_angle_slope(z, centre):
    m = z.mean(axis=0) - complex(*centre)
    ang = np.degrees(np.unwrap(np.angle(m)))
    t = np.arange(len(ang)) / 12
    return float(np.polyfit(t, ang, 1)[0]), ang


def refine(scores):
    spacing = RATE_GRID_DEG[1] - RATE_GRID_DEG[0]
    ix = np.argmax(scores, axis=1)
    est = RATE_GRID_DEG[ix].copy()
    rows = np.flatnonzero((ix > 0) & (ix < len(RATE_GRID_DEG) - 1))
    c = ix[rows]
    left, centre, right = scores[rows, c - 1], scores[rows, c], scores[rows, c + 1]
    denom = left + right - 2 * centre
    off = np.where(denom < 0, (left - right) / (2 * np.where(denom < 0, denom, -1)), 0)
    est[rows] += np.clip(off, -.5, .5) * spacing
    return est


def main():
    test, _ = load_labels(TEST, "test")
    train, _ = load_labels(TRAIN, "train")
    ids = sorted(test)
    Z = np.stack([test[k][:ORIGIN + 73, 0] + 1j * test[k][:ORIGIN + 73, 1] for k in ids])
    loop, centroid, circle = loop_centre(train)
    _, own_centroid, _ = loop_centre(test)
    window = Z[:, ORIGIN:ORIGIN + 73]
    axis_deg, _ = dense(window)
    t_dense = np.arange(73) / 12
    axis_slope = float(np.polyfit(t_dense, axis_deg, 1)[0])
    centres = {"training-loop centroid (used)": centroid, "training-loop circle fit": circle,
               "control-loop centroid": own_centroid, "label-box midpoint (0.5, 0.5)": np.array([.5, .5])}
    sens = []
    for name, c in centres.items():
        slope, _ = mean_angle_slope(window, c)
        sens.append(dict(centre=name, centre_x=c[0], centre_y=c[1], dense_mean_angle_slope_deg_h=slope,
                         dense_axis_slope_deg_h=axis_slope))
    mean_slope = sens[0]["dense_mean_angle_slope_deg_h"]
    rng = np.random.default_rng(SEED)
    perms = np.array([rng.permutation(len(ids))[:3 * DRAWS] for _ in range(REPLAYS)]).reshape(REPLAYS, 3, DRAWS)
    eta = rng.standard_normal((REPLAYS, 3, 2))
    rows, invariance = [], []
    cands = np.deg2rad(axis_slope + np.array([0., 60., -60.]))
    for sched, frames in SCHEDULES.items():
        times = np.asarray(frames) / 12
        base_cov_est, base_events = None, None
        for s in OFFSETS:
            beta = s * (eta[..., 0] + 1j * eta[..., 1])                         # R x 3
            vals = np.stack([Z[perms[:, k], ORIGIN + frames[k]] for k in range(3)], axis=1) + beta[:, :, None]
            centred = vals - vals.mean(axis=2, keepdims=True)
            c11 = np.mean(centred.real**2, axis=2) * DRAWS / (DRAWS - 1)
            c22 = np.mean(centred.imag**2, axis=2) * DRAWS / (DRAWS - 1)
            c12 = np.mean(centred.real * centred.imag, axis=2) * DRAWS / (DRAWS - 1)
            mats = np.stack([np.stack([c11, c12], -1), np.stack([c12, c22], -1)], -2)
            cov_est = np.array([np.degrees(pps.amplitude_fit(times, np.full(3, DRAWS), mats[i],
                                                             (-np.pi / 2, np.pi / 2), grid_size=1801).rate)
                                for i in range(REPLAYS)])
            arcs = [moment_arcs(vals[:, k, :], .05 / 3) for k in range(3)]
            centers = np.column_stack([a[0] for a in arcs]); radii = np.column_stack([a[1] for a in arcs])
            inc = accepts(centers, radii, times, cands)
            ref, up, lo = inc.T
            events = np.array([ref.sum(), (ref & ~up).sum(), (ref & ~lo).sum(), (ref & ~up & ~lo).sum()])
            M = vals.mean(axis=2) - complex(*centroid)
            kern = np.exp(-1j * np.deg2rad(np.outer(times, RATE_GRID_DEG)))
            mean_est = refine(np.abs(M @ kern))
            if base_cov_est is None:
                base_cov_est, base_events, base_mats = cov_est, events, mats
            change = np.abs(cov_est - base_cov_est)
            invariance.append(dict(schedule=sched, offset_sd=s,
                                   max_abs_change_covariance_entries=float(np.max(np.abs(mats - base_mats))),
                                   max_abs_change_axis_rate_deg_h=float(change.max()),
                                   replays_with_changed_axis_rate=int(np.sum(change > 1e-9)),
                                   ci_events_identical=bool(np.array_equal(events, base_events)),
                                   note=("exact alias: the APLS profile is tied across branches 60 deg/h apart, "
                                         "so rounding at the 1e-17 level selects the branch")
                                   if sched == "equal" else ""))
            ce = cov_est - axis_slope
            me = mean_est - mean_slope
            rows.append(dict(schedule=sched, offset_sd=s, replays=REPLAYS, draws_per_visit=DRAWS,
                             dense_axis_slope_deg_h=axis_slope, dense_mean_angle_slope_deg_h=mean_slope,
                             axis_rate_rmse_deg_h=float(np.sqrt(np.mean(ce**2))),
                             axis_rate_median_abs_error=float(np.median(np.abs(ce))),
                             axis_rate_gross_errors=int(np.sum(np.abs(ce) >= 30)),
                             ci_reference_kept=int(events[0]), ci_keep_exclude_plus60=int(events[1]),
                             ci_keep_exclude_minus60=int(events[2]), ci_keep_exclude_both=int(events[3]),
                             mean_rate_rmse_deg_h=float(np.sqrt(np.mean(me**2))),
                             mean_rate_median_abs_error=float(np.median(np.abs(me))),
                             mean_rate_gross_errors=int(np.sum(np.abs(me) >= 30))))
            print(rows[-1], flush=True)
    out = HERE / "results"
    for name, data in (("rpe1-mean-batch", rows), ("rpe1-mean-centre-sensitivity", sens),
                       ("rpe1-mean-invariance", invariance)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader(); w.writerows(data)
    np.savez(out / "rpe1-mean-dense.npz", axis_deg=axis_deg,
             mean_angle_deg=mean_angle_slope(window, centroid)[1], loop=loop, centroid=centroid,
             mean_track=window.mean(axis=0))
    for r in sens:
        print(r)
    for r in invariance:
        print(r)


if __name__ == "__main__":
    main()
