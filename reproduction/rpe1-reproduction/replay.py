"""Recalculate RPE1 covariance axes and fixed-rival exclusions from the public labels."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from rate_intervals import interval_summary

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
TEST = HERE / "labels" / "test-fucci-labels.zip"
TRAIN = HERE / "labels" / "train-fucci-labels.zip"
SCHEDULES = {"equal": (0, 36, 72), "shifted": (0, 31, 72)}
EVENTS = ("reference_kept", "reference_kept_positive_alias_excluded",
          "reference_kept_negative_alias_excluded", "reference_kept_both_aliases_excluded")
TOLERANCES = (0, 2, 5, 6.25, 10, 15)


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def load_labels(path, cohort):
    """Read original ZIP member bytes, checking the CRC before decoding each array."""
    tracks = {}
    hashes = {}
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not (name.startswith(f"{cohort}/labels/") and name.endswith(".npy")):
                continue
            track = Path(name).stem
            payload = archive.read(name)
            a = np.load(io.BytesIO(payload), allow_pickle=False)
            if track in tracks or a.ndim != 3 or a.shape[0] != 2 or a.shape[2] != 1:
                raise ValueError(f"Unexpected label member {name}")
            points = a[:, :, 0].T.astype(float)
            if not np.isfinite(points).all():
                raise ValueError(f"Nonfinite label values in {name}")
            tracks[track] = points
            hashes[track] = hashlib.sha256(payload).hexdigest()
    expected = {"test": 358, "train": 5188}[cohort]
    if len(tracks) != expected:
        raise ValueError(f"Expected {expected} {cohort} tracks, read {len(tracks)}")
    return tracks, hashes


def complex_tracks(tracks, ids, frames):
    points = np.stack([tracks[key][:frames] for key in ids])
    if points.shape[1] != frames:
        raise ValueError("Requested frames extend beyond a track")
    return points[:, :, 0] + 1j * points[:, :, 1]


def dense(z):
    centered = z - z.mean(axis=0)
    moment = np.mean(centered ** 2, axis=0)
    theta = np.unwrap(np.angle(moment)) / 2
    gap = np.abs(moment) / np.mean(np.abs(centered) ** 2, axis=0)
    return np.rad2deg(theta), gap


def moment_arcs(values, alpha):
    """Tangent directions to the ellipse of the centred complex second moment."""
    n = values.shape[1]
    element = (values - values.mean(axis=1, keepdims=True)) ** 2
    m = element.mean(axis=1)
    noise = element - m[:, None]
    q = -2 * np.log(alpha)  # upper alpha quantile of chi-square with 2 df
    factor = q / (n * (n - 1))
    xx = m.real ** 2 - factor * np.sum(noise.real ** 2, axis=1)
    yy = m.imag ** 2 - factor * np.sum(noise.imag ** 2, axis=1)
    xy = m.real * m.imag - factor * np.sum(noise.real * noise.imag, axis=1)
    spread = np.hypot(xx - yy, 2 * xy)
    big = (xx + yy + spread) / 2
    small = (xx + yy - spread) / 2
    direction = np.arctan2(2 * xy, xx - yy) / 2
    direction += np.where(m.real*np.cos(direction) + m.imag*np.sin(direction) < 0, np.pi, 0)
    halfwidth = np.arctan2(np.sqrt(np.maximum(-small, 0)), np.sqrt(np.maximum(big, 0))) / 2
    return direction/2, np.where(big <= 0, np.pi/2, halfwidth)


def accepts(centers, radii, times, candidates):
    """A rate fits iff the three phase arcs share a point on the axial circle.

    A nonempty intersection contains a lower endpoint of some proper arc, or all
    arcs cover the circle. Testing those endpoints avoids discretizing phase or rate.
    """
    phase = centers[:, :, None] - np.asarray(times)[None, :, None] * candidates
    endpoints = phase - radii[:, :, None]
    accepted = np.zeros((len(centers), len(candidates)), dtype=bool)
    for lower in np.moveaxis(endpoints, 1, 0):
        diff = (lower[:, None, :] - phase + np.pi/2) % np.pi - np.pi/2
        accepted |= np.all(np.abs(diff) <= radii[:, :, None] + 5e-13, axis=1)
    return accepted


def replay(z, origin, reference_rate, draws_per_visit, trials, seed, tolerances=(0,), *, component_counts=None):
    """Count candidate events and optionally empty/disconnected sets at zero tolerance."""
    rng = np.random.default_rng(seed)
    rates = np.deg2rad(reference_rate + np.array([0, 60, -60]))
    counts = {(name, tol): np.zeros(len(EVENTS), dtype=int)
              for name in SCHEDULES for tol in tolerances}
    for offset in range(0, trials, 256):
        size = min(256, trials - offset)
        ids = rng.integers(len(z), size=(size, 3, draws_per_visit))
        arcs = {}
        for frames in SCHEDULES.values():
            for slot, frame in enumerate(frames):
                if frame not in arcs:
                    arcs[frame] = moment_arcs(z[ids[:, slot], origin+frame], .05/3)
        for name, frames in SCHEDULES.items():
            centers, radii = (np.column_stack(col) for col in zip(*(arcs[f] for f in frames)))
            if component_counts is not None:
                n_components, _, _ = interval_summary(centers, radii, np.asarray(frames)/12)
                total = component_counts.setdefault(name, np.zeros(2, dtype=int))
                total += [sum(n_components == 0), sum(n_components > 1)]
            previous = None
            for tolerance in sorted(tolerances):
                expanded = np.minimum(np.pi/2, radii + np.deg2rad(tolerance))
                included = accepts(centers, expanded, np.asarray(frames)/12, rates)
                if previous is not None and np.any(previous & ~included):
                    raise ArithmeticError("Widening an arc removed a previously feasible candidate")
                previous = included
                ref, upper, lower = included.T
                counts[name, tolerance] += [ref.sum(), (ref & ~upper).sum(),
                                           (ref & ~lower).sum(), (ref & ~lower & ~upper).sum()]
    return counts


def match_counts(values, record, fields=EVENTS):
    np.testing.assert_array_equal(values, [int(record[key]) for key in fields])


def original(test, output):
    source = PAPER / "source-data" / "rpe1"
    protocol = json.loads((source / "protocol.json").read_text())
    cohort_a, cohort_b = (protocol[name + "_track_ids"] for name in ("reference", "held_out"))
    if set(cohort_a) & set(cohort_b) or set(cohort_a + cohort_b) != set(test):
        raise ValueError("Archived split does not match input labels")
    a, b = (complex_tracks(test, ids, 85) for ids in (cohort_a, cohort_b))
    seed = protocol["seed"]
    times = np.arange(73) / 12
    observed = table(source / "dense-reference.csv")
    counts_table = table(source / "schedule-comparison.csv")
    tolerance_table = table(PAPER / "model-tolerance" / "tolerance-replay.csv")
    dense_rows, replay_rows, tolerance_rows = [], [], []
    for origin in (0, 6):
        subset = [r for r in observed if int(r["start_frame"]) == origin]
        fits = {}
        for data, key in ((a, "reference"), (b, "held_out")):
            angle, gap = dense(data[:, origin:origin+73])
            np.testing.assert_allclose(angle, [float(r[f"{key}_angle_deg"]) for r in subset], atol=1e-8)
            np.testing.assert_allclose(gap, [float(r[f"{key}_eigengap"]) for r in subset], atol=1e-10)
            slope, intercept = np.polyfit(times, angle, 1)
            fits[key] = slope, intercept, angle
            dense_rows.append(dict(start_frame=origin, cohort=key, tracks=len(data), rate_deg_h=slope,
                                   max_abs_residual_deg=max(abs(angle-intercept-slope*times))))
        slope, intercept, _ = fits["reference"]
        aligned = b.copy()
        adjustment = intercept + times*slope - fits["held_out"][2]
        aligned[:, origin:origin+73] *= np.exp(1j * np.deg2rad(adjustment))
        for n in (50, 100):
            for tag, data in (("observed", b), ("aligned", aligned)):
                tolerances = TOLERANCES if (n == 100 and tag == "observed") else (0,)
                counts = replay(data, origin, slope, n, 10000, [seed, 1, origin, n], tolerances)
                for (name, tolerance), values in counts.items():
                    events = dict(zip(EVENTS, values, strict=True))
                    if n == 100 and tag == "observed":
                        frozen = next(r for r in tolerance_table if int(r["origin_frame"]) == origin
                                      and r["schedule"] == name and float(r["tolerance_deg"]) == tolerance)
                        match_counts(values, frozen)
                        tolerance_rows.append(dict(origin_frame=origin, schedule=name, tolerance_deg=tolerance,
                                                   family_overlap_threshold_deg=0 if name=="equal" else 6.25,
                                                   trials=10000, **events))
                    if tolerance == 0:
                        frozen = next(r for r in counts_table if int(r["start_frame"]) == origin
                                      and r["schedule"] == name and r["data"] == tag
                                      and int(r["cells_per_visit"]) == n)
                        match_counts(values, frozen)
                        replay_rows.append(dict(start_frame=origin, cells_per_visit=n, data=tag,
                                                schedule=name, trials=10000, **events))
    write(output / "dense-check.csv", dense_rows)
    write(output / "tolerance-replay.csv", tolerance_rows)
    write(output / "sparse-check.csv", replay_rows)
    angle, _ = dense(complex_tracks(test, sorted(test), 79))
    for r in table(source / "one-hour-changes.csv"):
        change = angle[int(r["end_frame"])] - angle[int(r["start_frame"])]
        np.testing.assert_allclose((change+90)%180-90, float(r["observed_angle_change_degrees"]), atol=1e-8)
    return a, b, seed


def all_windows(a, b, seed, output):
    folder = PAPER / "rpe1-windows" / "results"
    schedule_table = table(folder / "window-replay.csv")
    fit_table = table(folder / "dense-fits.csv")
    fields = ("reference_kept", "keep_exclude_plus", "keep_exclude_minus", "keep_exclude_both")
    output_rows = []
    times = np.arange(73) / 12
    for half, (reference, held_out) in enumerate(((a, b), (b, a))):
        label = ("A", "B")[half]
        for origin in range(13):
            ref, gap = dense(reference[:, origin:origin+73])
            test, test_gap = dense(held_out[:, origin:origin+73])
            slope, intercept = np.polyfit(times, ref, 1)
            line = slope * times + intercept
            quadratic = np.polyval(np.polyfit(times, ref, 2), times)
            def rmse(fitted):
                difference = (test - fitted + 90) % 180 - 90
                return np.sqrt(np.mean(difference**2))
            fit_values = [slope, max(abs(ref-line)), min(gap), min(test_gap), rmse(line), rmse(quadratic)]
            fit_fields = ("reference_rate_deg_h", "reference_max_abs_residual_deg",
                          "reference_min_eigengap_over_trace", "heldout_min_eigengap_over_trace",
                          "heldout_linear_axis_rmse_deg", "heldout_quadratic_axis_rmse_deg")
            frozen = next(r for r in fit_table if r["reference_half"] == label and int(r["start_frame"]) == origin)
            np.testing.assert_allclose(fit_values, [float(frozen[f]) for f in fit_fields], atol=1e-8)
            components = {}
            counts = replay(held_out, origin, slope, 100, 5000, [seed, 1, origin, 100],
                            component_counts=components)
            for (name, _), values in counts.items():
                frozen = next(r for r in schedule_table if r["reference_half"] == label and
                              int(r["start_frame"]) == origin and r["schedule"] == name)
                match_counts(values, frozen, fields)
                match_counts(components[name], frozen, ("empty_sets", "disconnected_sets"))
                output_rows.append(dict(reference_half=label, start_frame=origin, schedule=name,
                                        trials=5000, **dict(zip(fields, values, strict=True)),
                                        empty_sets=components[name][0], disconnected_sets=components[name][1]))
    write(output / "window-check.csv", output_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",type=Path,default=TEST,help="Original test.zip or bundled subset")
    parser.add_argument("--output",type=Path,default=HERE/"check")
    args=parser.parse_args()
    test, hashes = load_labels(args.test, "test")
    # The archived fingerprint concatenates track ID, colon and the binary member digest.
    aggregate = hashlib.sha256()
    for track in sorted(hashes):
        aggregate.update(track.encode() + b":" + bytes.fromhex(hashes[track]))
    protocol = json.loads((PAPER / "source-data/rpe1/protocol.json").read_text())
    if aggregate.hexdigest() != protocol["label_sha256"]:
        raise ValueError("RPE1 test label fingerprint differs from the archived protocol")
    a, b, seed = original(test, args.output)
    all_windows(a, b, seed, args.output)
    print("Verified original RPE1 dense axes, contrasts, tolerance counts and 13 windows in both directions.")
