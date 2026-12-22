"""Recalculate the RPE1 whole-track bootstrap from the public FUCCI labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import betabinom

from replay import PAPER, TEST, complex_tracks, dense, load_labels, table, write


SOURCE = PAPER / "source-data" / "rpe1"


def resampled_axes(tracks, draws, seed):
    """Resample complete track IDs, then form a centred covariance at every frame."""
    rng = np.random.default_rng(seed)
    n, frames = tracks.shape
    centered = tracks - tracks.mean(axis=0)
    squared = centered ** 2
    features = np.column_stack((centered.real, centered.imag, squared.real, squared.imag))
    axis = np.empty((draws, frames))
    for first in range(0, draws, 256):
        size = min(256, draws - first)
        sampled = rng.integers(n, size=(size, n))
        offsets = np.arange(size)[:, None] * n
        counts = np.bincount((sampled + offsets).ravel(), minlength=size * n).reshape(size, n)
        x, y, re_sq, im_sq = np.split(counts @ features / n, 4, axis=1)
        moment = re_sq + 1j * im_sq - (x + 1j * y) ** 2
        axis[first:first + size] = np.angle(moment, deg=True) / 2
    return axis


def dense_bootstrap(tracks, protocol):
    source_curves = table(SOURCE / "dense-reference.csv")
    summaries = table(SOURCE / "reference-summary.csv")
    draws = protocol["dense_reference_bootstraps"]
    ids = protocol["reference_track_ids"]
    z = complex_tracks(tracks, ids, max(protocol["start_frames"]) + 73)
    time = (np.arange(73) - 36) * protocol["minutes_per_frame"] / 60
    curves, results = [], []
    for summary in summaries:
        origin = int(summary["start_frame"])
        window = z[:, origin:origin + 73]
        fitted_axis, _ = dense(window)
        angles = resampled_axes(window, draws, [protocol["seed"], 0, origin])
        angles = np.unwrap(angles, period=180, axis=1)
        angles += 180 * np.round((fitted_axis[0] - angles[:, :1]) / 180)
        lower, upper = np.quantile(angles, [.025, .975], axis=0)
        source_window = [r for r in source_curves if int(r["start_frame"]) == origin]
        for j, recorded in enumerate(source_window):
            row = dict(start_frame=origin, frame=origin + j, reference_angle_deg=fitted_axis[j],
                       reference_angle_lower_deg=lower[j], reference_angle_upper_deg=upper[j])
            for key, value in row.items():
                np.testing.assert_allclose(value, float(recorded[key]), rtol=0, atol=1e-9)
            curves.append(row)
        slope = fitted_axis @ time / (time @ time)
        residual = fitted_axis - fitted_axis.mean() - slope * time
        slopes = angles @ time / (time @ time)
        residuals = angles - angles.mean(axis=1, keepdims=True) - slopes[:, None] * time
        observed_max = np.max(np.abs(residual))
        null_maxima = np.max(np.abs(residuals - residual), axis=1)
        lo, hi = np.quantile(slopes, [.025, .975])
        result = dict(start_frame=origin, reference_rate_deg_h=slope, rate_lower_deg_h=lo,
                      rate_upper_deg_h=hi, rms_residual_deg=np.sqrt(np.mean(residual ** 2)),
                      max_residual_deg=observed_max, null_residual_max_p95_deg=np.quantile(null_maxima, .95),
                      constant_slope_bootstrap_p=(1 + np.count_nonzero(null_maxima >= observed_max)) / (1 + draws))
        for key, value in result.items():
            np.testing.assert_allclose(value, float(summary[key]), rtol=0, atol=1e-9)
        results.append(result)
    return curves, results


def one_hour_check(tracks, protocol):
    """Check reported one-hour limits against independent whole-track resamples.

    The rank of an original order statistic in another sample from the same
    bootstrap distribution is beta-binomial. Linear percentile interpolation
    lies between its two adjacent order statistics. Use the two corresponding
    rank limits and a Bonferroni allocation over the 12 displayed endpoints.
    """
    frames = protocol["figure_frames"]
    z = complex_tracks(tracks, sorted(tracks), max(frames) + 1)[:, frames]
    n = protocol["figure_bootstraps"]
    estimated, _ = dense(z)
    changes = (np.diff(estimated) + 90) % 180 - 90
    draw_angles = resampled_axes(z, n, [protocol["seed"], 20261127])
    draw_changes = (np.diff(draw_angles, axis=1) + 90) % 180 - 90
    source = table(SOURCE / "one-hour-changes.csv")
    if len(source) != len(changes):
        raise ValueError("The number of one-hour intervals differs from the protocol")
    tail = .01 / (2 * 2 * len(changes))
    rows = []
    for j, original in enumerate(source):
        np.testing.assert_array_equal(frames[j:j+2], [int(original[k]) for k in ("start_frame", "end_frame")])
        np.testing.assert_allclose(changes[j], float(original["observed_angle_change_degrees"]), atol=1e-9, rtol=0)
        row = dict(start_frame=frames[j], end_frame=frames[j + 1], observed_change_deg=changes[j])
        values = draw_changes[:, j]
        for side, p in (("lower", .025), ("upper", .975)):
            original_limit = float(original["paired_track_resampling_" + side])
            k = 1 + (n - 1) * p
            left = int(np.floor(k))
            right = int(np.ceil(k))
            rank_lo = betabinom.ppf(tail, n, left, n + 1 - left)
            rank_hi = betabinom.ppf(1 - tail, n, right, n + 1 - right)
            rank = np.count_nonzero(values <= original_limit)
            if not rank_lo <= rank <= rank_hi:
                raise ArithmeticError(f"Independent bootstrap disagrees at {frames[j]}–{frames[j+1]}, {side} limit")
            row["published_" + side + "_deg"] = original_limit
            row["independent_" + side + "_deg"] = np.quantile(values, p)
            row[side + "_rank_in_independent_draws"] = rank
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST, help="Original test.zip or the label subset")
    parser.add_argument("--output", type=Path, help="Optional directory for the recomputed tables")
    args = parser.parse_args()
    tracks, _ = load_labels(args.test, "test")
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    curves, summaries = dense_bootstrap(tracks, protocol)
    hours = one_hour_check(tracks, protocol)
    if args.output:
        write(args.output / "dense-bootstrap-curves.csv", curves)
        write(args.output / "dense-bootstrap-summary.csv", summaries)
        write(args.output / "one-hour-bootstrap-check.csv", hours)
    largest = max(abs(r[f"published_{s}_deg"] - r[f"independent_{s}_deg"]) for r in hours for s in ("lower", "upper"))
    print(f"Matched both dense-window fits, all {2 * len(curves)} pointwise interval endpoints and null-residual tests.")
    print(f"All {2 * len(hours)} one-hour limits passed the independent 20,000-draw rank check "
          f"(maximum absolute difference {largest:.3f} degrees).")


if __name__ == "__main__":
    main()
