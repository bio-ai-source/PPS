"""Shared loading and covariance-axis utilities for the RPE1 biology analyses.

Data are the per-track FUCCI label arrays of Leger et al. (Zenodo 10.5281/zenodo.14987478,
version 3): untreated test tracks (acquisition prefix 0303), untreated training tracks
(eight acquisition prefixes) and drug-treated test tracks. Each label array holds two
per-track min-max normalized log intensities at 5-min frames over one complete
mitosis-to-mitosis cycle. Component 0 behaves as the Geminin reporter and component 1
as the Cdt1 reporter (verified in biology.py, `channel_identity`).

Angles: the covariance major-axis angle theta of a frame is half the argument of the
complex traceless second moment E[(c_0 + i c_1)^2] of centred coordinates; it is axial
(period 180 degrees). `dense_axes` unwraps twice the angle across frames before halving.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

for _option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_option, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
LABELS = PAPER / "rpe1-reproduction" / "labels"
ARCHIVES = {
    "test": LABELS / "test-fucci-labels.zip",
    "train": LABELS / "train-fucci-labels.zip",
    "drug": PAPER / "rpe1-drugged" / "labels" / "test-drugged-fucci-labels.zip",
}
EXPECTED = {"test": 358, "train": 5188, "drug": 73}
FRAMES_PER_HOUR = 12
UNTREATED = ("0303", "0403", "0503", "0603", "0607", "0608", "0609", "0610", "0611")
RESULTS = HERE / "results"


def _read_archive(path, cohort):
    tracks = {}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".npy") or "/labels/" not in name:
                continue
            if name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1].startswith("._"):
                continue
            array = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            if array.ndim != 3 or array.shape[0] != 2 or array.shape[2] != 1:
                raise ValueError(f"Unexpected label member {name}")
            points = array[:, :, 0].T.astype(float)
            if not np.isfinite(points).all():
                raise ValueError(f"Nonfinite values in {name}")
            tracks[Path(name).stem] = points
    if len(tracks) != EXPECTED[cohort]:
        raise ValueError(f"Expected {EXPECTED[cohort]} {cohort} tracks, read {len(tracks)}")
    return tracks


def load_groups():
    """Return {group: {track_id: (frames, 2) array}} for the 9 untreated acquisitions and 'drug'."""
    groups = {}
    for cohort in ("test", "train"):
        for track_id, points in _read_archive(ARCHIVES[cohort], cohort).items():
            groups.setdefault(track_id.split(".")[0], {})[track_id] = points
    if tuple(sorted(groups)) != UNTREATED:
        raise ValueError(f"Unexpected acquisition prefixes {sorted(groups)}")
    groups["drug"] = _read_archive(ARCHIVES["drug"], "drug")
    return groups


def complex_matrix(tracks, frames, start=0):
    """Stack tracks with at least start+frames frames as complex coordinates (tracks, frames)."""
    rows = [t[start:start + frames, 0] + 1j * t[start:start + frames, 1]
            for t in tracks if len(t) >= start + frames]
    return np.asarray(rows)


def axis_and_gap(z):
    """Axis angle (degrees, wrapped to [-90, 90)) and eigengap/trace of each column of z."""
    centred = z - z.mean(axis=0)
    moment = np.mean(centred**2, axis=0)
    spread = np.mean(np.abs(centred)**2, axis=0)
    theta = np.degrees(np.angle(moment) / 2)
    return (theta + 90) % 180 - 90, np.abs(moment) / spread


def dense_axes(z):
    """Unwrapped axis angles (degrees) and eigengap/trace across consecutive frames."""
    centred = z - z.mean(axis=0)
    moment = np.mean(centred**2, axis=0)
    theta = np.degrees(np.unwrap(np.angle(moment)) / 2)
    gap = np.abs(moment) / np.mean(np.abs(centred)**2, axis=0)
    return theta, gap


def ols_slope(theta, frames_per_hour=FRAMES_PER_HOUR):
    t = np.arange(len(theta)) / frames_per_hour
    return float(np.polyfit(t, theta, 1)[0])


def weighted_moments(z, weights):
    """Axis angles and gaps for many resamples at once.

    z: (tracks, frames) complex; weights: (resamples, tracks) nonnegative counts.
    Returns moments (resamples, frames) complex, spread (resamples, frames).
    """
    w = np.asarray(weights, dtype=float)
    total = w.sum(axis=1, keepdims=True)
    mean = (w @ z) / total
    second = (w @ (z**2)) / total
    absolute = (w @ (np.abs(z)**2)) / total
    moment = second - mean**2
    spread = absolute - np.abs(mean)**2
    return moment, spread


def bootstrap_counts(rng, n_tracks, resamples):
    """Multinomial resampling counts of whole tracks (resamples, tracks)."""
    return rng.multinomial(n_tracks, np.full(n_tracks, 1 / n_tracks), size=resamples)


def wrap180(angle):
    return (np.asarray(angle) + 90) % 180 - 90


def per_cell_information(z):
    """Empirical angular information per cell, 4|E c^2|^2 / Var(Im(c^2 e^{-i arg E c^2})).

    For Gaussian cells with covariance a I + r Q this equals 4 r^2 / (a^2 - r^2), the
    per-cell q of the manuscript; in general it is the inverse asymptotic variance of the
    axis estimate (radians^-2) per cell, from the sandwich formula. z: (cells, frames).
    """
    centred = z - z.mean(axis=0)
    square = centred**2
    moment = square.mean(axis=0)
    rotated = square * np.exp(-1j * np.angle(moment))
    variance = np.var(rotated.imag, axis=0, ddof=1)
    return 4 * np.abs(moment)**2 / variance


def gaussian_information(gap):
    """Per-cell angular information 4 rho^2 / (1 - rho^2) of a Gaussian with eigengap/trace rho."""
    gap = np.asarray(gap, dtype=float)
    return 4 * gap**2 / (1 - gap**2)


def smooth(values, width=5):
    kernel = np.ones(width) / width
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def geminin_onset(track, threshold=0.3, earliest=6):
    """Hours from the start of the track until Geminin (component 0) first exceeds threshold.

    Frames before `earliest` (30 min) are skipped because Geminin is still being degraded
    at mitotic exit in the first frames.
    """
    values = smooth(track[:, 0])
    above = np.flatnonzero(values[earliest:] > threshold)
    return (above[0] + earliest) / FRAMES_PER_HOUR if len(above) else np.nan


def cdt1_peak(track):
    """Hours until the maximum of smoothed Cdt1 (component 1) in the first 75% of the cycle."""
    values = smooth(track[:, 1])
    limit = max(2, int(len(values) * 0.75))
    return int(np.argmax(values[:limit])) / FRAMES_PER_HOUR


def cdt1_drop(track, level=0.5):
    """Hours until smoothed Cdt1 first falls below `level` after its peak (S-phase entry proxy)."""
    values = smooth(track[:, 1])
    limit = max(2, int(len(values) * 0.75))
    peak = int(np.argmax(values[:limit]))
    below = np.flatnonzero(values[peak:] < level)
    return (below[0] + peak) / FRAMES_PER_HOUR if len(below) else np.nan


def cycle_hours(track):
    return len(track) / FRAMES_PER_HOUR


def axial_slope(moments, spreads, frames_per_hour=FRAMES_PER_HOUR, limit=90.0):
    """Branch-free rotation rate (degrees per hour) of a dense axis trajectory.

    moments: (..., F) complex traceless second moments E[c^2]; spreads: (..., F) E|c|^2.
    With u_t = moment_t / spread_t = gap_t exp(2 i theta_t), the estimate maximizes
    |sum_t u_t exp(-2 i v t)| over v in [-limit, limit] (axial circular regression with
    eigengap weights). Unlike least squares on unwrapped angles it cannot jump between
    180-degree branches when the anisotropy is small. Coarse 0.5 deg/h grid, then local
    grids of 0.025 and 0.001 deg/h around the running maximum.
    """
    u = np.asarray(moments) / np.asarray(spreads)
    single = u.ndim == 1
    u = np.atleast_2d(u)
    t = np.arange(u.shape[1]) / frames_per_hour
    coarse = np.arange(-limit, limit + 1e-9, 0.5)
    score = np.abs(u @ np.exp(-2j * np.deg2rad(coarse)[None, :] * t[:, None]))
    best = coarse[np.argmax(score, axis=1)]
    for half, step in ((0.5, 0.025), (0.025, 0.001)):
        offsets = np.arange(-half, half + step / 2, step)
        updated = np.empty_like(best)
        for lo in range(0, len(u), 256):
            local = best[lo:lo + 256, None] + offsets[None, :]
            phasor = np.exp(-2j * np.deg2rad(local)[:, None, :] * t[None, :, None])
            fine = np.abs(np.einsum("bf,bfl->bl", u[lo:lo + 256], phasor))
            updated[lo:lo + 256] = local[np.arange(len(local)), np.argmax(fine, axis=1)]
        best = np.clip(updated, -limit, limit)
    return float(best[0]) if single else best


def write_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    import csv
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
