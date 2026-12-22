"""Shared definitions for the destructive (no-reuse) RPE1 replays.

Conventions follow Supplementary Note 6: the two label
components in native order are (x, y); the covariance axis of a cloud is half the
argument of its centred complex second moment; a six-hour window spans 73 frames of
5 min starting at frame 6 (primary, 30 min after the start of each labelled cycle) or frame
0; visits are at window-relative frames (0, 36, 72) for the equal schedule and
(0, 31, 72) for the shifted schedule; rivals are the gold-standard slope plus or
minus 60 degrees per hour; nominal 95% sets project per-visit Wald arcs of the
sandwich moment ellipse at level 0.05/3 (Bonferroni) onto the rate.

Replay design:
  * every replay draws 3n DISTINCT tracks and gives n to each visit (no cell is
    observed twice, as in a destructive assay);
  * populations are split by hashed track identifiers into a pilot P, a gold-standard
    part G (dense live-imaging slope = truth) and a destructive part D;
  * an optional synchronization jitter adds a per-track release offset;
  * per-visit bootstrap-calibrated arcs replace the asymptotic Wald arcs on request.
"""
import hashlib
import os
import sys
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
sys.path.insert(0, str(PAPER))
from replay import accepts, dense, load_labels, moment_arcs  # noqa: E402  (read-only reuse)

TEST = PAPER / "rpe1-reproduction" / "labels" / "test-fucci-labels.zip"
TRAIN = PAPER / "rpe1-reproduction" / "labels" / "train-fucci-labels.zip"
ROOT_SEED = 2026112904
ORIGINAL_SEED = 2026112504          # seed of the with-replacement replays (Supplementary Note 6)
WINDOW = 73
ORIGINS = (6, 0)
SCHEDULES = {"equal": (0, 36, 72), "shifted": (0, 31, 72)}
RIVAL = 60.0                        # degrees per hour
DOMAIN = (-90.0, 90.0)              # degrees per hour
ALPHA = 0.05
K = 3
WALD_ALPHA = ALPHA / K              # Bonferroni, as in the with-replacement replays
SIDAK_ALPHA = 1 - (1 - ALPHA) ** (1 / K)
TIMES = np.arange(WINDOW) / 12      # hours
ACQUISITIONS = ("0303", "0403", "0503", "0603", "0607", "0608", "0609", "0610", "0611")
EVENTS = ("kept", "kept_excl_up", "kept_excl_lo", "kept_excl_both")
CHUNK = 256

_CACHE = {}


# ----------------------------------------------------------------------------- data
def acquisitions():
    """Return {acquisition: {track_id: (frames, 2) array}} for the 9 untreated acquisitions."""
    if "acquisitions" not in _CACHE:
        test, _ = load_labels(TEST, "test")
        train, _ = load_labels(TRAIN, "train")
        groups = {"0303": dict(sorted(test.items()))}
        for key in sorted(train):
            groups.setdefault(key.split(".")[0], {})[key] = train[key]
        if tuple(sorted(groups)) != ACQUISITIONS:
            raise ValueError(f"Unexpected acquisitions {sorted(groups)}")
        _CACHE["acquisitions"] = groups
    return _CACHE["acquisitions"]


def population(name):
    """Tracks of one acquisition, or of all 5,188 training tracks for name == 'pooled'."""
    groups = acquisitions()
    if name == "pooled":
        merged = {}
        for key in ACQUISITIONS[1:]:
            merged.update(groups[key])
        if len(merged) != 5188:
            raise ValueError("The pooled training cohort must contain 5,188 tracks.")
        return merged
    return groups[name]


def digest(track_id):
    return hashlib.sha256(("pps-v9:" + track_id).encode()).hexdigest()


def split(ids, fractions):
    """Order identifiers deterministically by salted SHA-256 digest and cut into consecutive parts."""
    order = sorted(ids, key=digest)
    cuts = np.round(np.cumsum(fractions) * len(order)).astype(int)
    cuts[-1] = len(order)
    parts, start = [], 0
    for cut in cuts:
        parts.append(order[start:cut])
        start = cut
    if sum(map(len, parts)) != len(order) or len(set().union(*map(set, parts))) != len(order):
        raise ValueError("Split parts must partition the identifiers.")
    return parts


def complex_matrix(tracks, ids, frames):
    """(tracks, frames) complex array x + iy of the first `frames` observations."""
    rows = []
    for key in ids:
        points = tracks[key]
        if len(points) < frames:
            raise ValueError(f"Track {key} is shorter than {frames} frames.")
        rows.append(points[:frames, 0] + 1j * points[:frames, 1])
    return np.stack(rows)


def long_enough(tracks, ids, frames):
    return [key for key in ids if len(tracks[key]) >= frames]


# ------------------------------------------------------------------------ geometry
def dense_line(z, origin=0):
    """Dense covariance-axis angles (deg), eigengap/trace and their least-squares line."""
    angle, gap = dense(z[:, origin:origin + WINDOW])
    slope, intercept = np.polyfit(TIMES, angle, 1)
    return dict(slope=float(slope), intercept=float(intercept), angle=angle, gap=gap)


def wrap_axis_deg(x):
    """Axis angle differences in degrees, wrapped to [-90, 90)."""
    return (np.asarray(x) + 90) % 180 - 90


def required_tolerance(angles_deg, frames, slope):
    """Half the shortest arc covering (axis - slope * t) mod 180 at the given frames (deg).

    This is the smallest common angular tolerance at which the slope fits the axes
    after optimizing the initial phase (Supplementary Note 3, bounded deviations).
    """
    t = np.asarray(frames) / 12
    offsets = np.sort((np.asarray(angles_deg)[list(frames)] - slope * t) % 180)
    gaps = np.diff(np.r_[offsets, offsets[0] + 180])
    return float((180 - gaps.max()) / 2)


def overlap_threshold(frames, gap_deg_h=RIVAL):
    """Lambda(h)/4: tolerance at which two slope families with gap h share a law (deg)."""
    t = np.asarray(frames) / 12
    offsets = np.sort((gap_deg_h * t) % 180)
    gaps = np.diff(np.r_[offsets, offsets[0] + 180])
    return float((180 - gaps.max()) / 4)


def psi(gap_deg_h, frames, relative_gap, n):
    """Phase-profiled separation Psi(h) of a schedule from per-visit eigengap/trace values.

    q_k = 4 n rho_k^2 / (1 - rho_k^2) is the Gaussian angular information of n cells at a
    visit whose covariance has relative eigengap rho_k = (l1 - l2) / (l1 + l2).
    """
    rho = np.asarray(relative_gap, float)
    q = 4 * n * rho**2 / (1 - rho**2)
    t = np.asarray(frames) / 12
    h = np.deg2rad(gap_deg_h)
    return float((q.sum() - abs(np.sum(q * np.exp(2j * h * t)))) / 2)


# ------------------------------------------------------------------------ sampling
def destructive_draws(rng, pool, trials, n, visits=K):
    """(trials, visits, n) indices; within each trial all visits*n indices are distinct."""
    if visits * n > pool:
        raise ValueError(f"A destructive replay needs {visits * n} tracks but the pool has {pool}.")
    out = np.empty((trials, visits, n), dtype=np.int64)
    base = np.arange(pool)
    for start in range(0, trials, CHUNK):
        size = min(CHUNK, trials - start)
        permuted = rng.permuted(np.tile(base, (size, 1)), axis=1)
        out[start:start + size] = permuted[:, :visits * n].reshape(size, visits, n)
    return out


def replacement_draws(rng, pool, trials, n, visits=K):
    """The with-replacement protocol: independent draws with replacement at every visit.

    Called chunk by chunk with ORIGINAL_SEED this reproduces the index stream of Supplementary Note 6.
    """
    out = np.empty((trials, visits, n), dtype=np.int64)
    for start in range(0, trials, CHUNK):
        size = min(CHUNK, trials - start)
        out[start:start + size] = rng.integers(pool, size=(size, visits, n))
    return out


def reuse_statistics(idx):
    """Mean distinct tracks per visit and mean tracks shared by two visits."""
    distinct = np.mean([[len(np.unique(row)) for row in idx[:, k]] for k in range(idx.shape[1])])
    shared = []
    for i in range(idx.shape[1]):
        for j in range(i + 1, idx.shape[1]):
            shared.append(np.mean([len(np.intersect1d(a, b)) for a, b in zip(idx[:, i], idx[:, j])]))
    return float(distinct), float(np.mean(shared))


# ---------------------------------------------------------------------------- arcs
def wald_arcs(values, alpha=WALD_ALPHA):
    """Centre and half-width (radians, axis angle) of the projected sandwich moment ellipse."""
    return moment_arcs(values, alpha)


def gaussian_moment_arcs(moment, covariance, alpha=WALD_ALPHA):
    """Same cone construction as `moment_arcs`, from a moment and its 2x2 covariance.

    moment: complex array (...); covariance: (..., 2, 2) covariance of (Re, Im).
    """
    q = -2 * np.log(alpha)
    xx = moment.real**2 - q * covariance[..., 0, 0]
    yy = moment.imag**2 - q * covariance[..., 1, 1]
    xy = moment.real * moment.imag - q * covariance[..., 0, 1]
    spread = np.hypot(xx - yy, 2 * xy)
    big = (xx + yy + spread) / 2
    small = (xx + yy - spread) / 2
    direction = np.arctan2(2 * xy, xx - yy) / 2
    direction += np.where(moment.real * np.cos(direction) + moment.imag * np.sin(direction) < 0, np.pi, 0)
    halfwidth = np.arctan2(np.sqrt(np.maximum(-small, 0)), np.sqrt(np.maximum(big, 0))) / 2
    return direction / 2, np.where(big <= 0, np.pi / 2, halfwidth)


def bootstrap_arcs(values, rng, alpha=SIDAK_ALPHA, resamples=399, chunk=64):
    """Per-visit bootstrap-calibrated arcs.

    The centre is the sample axis; the half-width is half the (1 - alpha) quantile of the
    absolute doubled-angle deviation of the axis over `resamples` resamples of the n cells.
    """
    trials, n = values.shape
    centre = np.empty(trials)
    half = np.empty(trials)
    for start in range(0, trials, chunk):
        block = values[start:start + chunk]
        size = len(block)
        c = block - block.mean(axis=1, keepdims=True)
        m = np.mean(c**2, axis=1)
        idx = rng.integers(n, size=(size, resamples, n))
        sample = np.take_along_axis(np.broadcast_to(block[:, None, :], (size, resamples, n)), idx, axis=2)
        sample = sample - sample.mean(axis=2, keepdims=True)
        mb = np.mean(sample**2, axis=2)
        deviation = np.abs(np.angle(mb * np.conj(m)[:, None]))
        centre[start:start + size] = np.angle(m) / 2
        half[start:start + size] = np.quantile(deviation, 1 - alpha, axis=1) / 2
    return centre, np.minimum(half, np.pi / 2)


def evaluate(centers, radii, frames, truth_deg, tolerance_deg=0.0):
    """Boolean events (kept, kept & +rival excluded, kept & -rival excluded, kept & both)."""
    times = np.asarray(frames) / 12
    rates = np.deg2rad(truth_deg + np.array([0.0, RIVAL, -RIVAL]))
    expanded = np.minimum(np.pi / 2, radii + np.deg2rad(tolerance_deg))
    included = accepts(centers, expanded, times, rates)
    ref, upper, lower = included.T
    return np.column_stack([ref, ref & ~upper, ref & ~lower, ref & ~upper & ~lower])


# ------------------------------------------------------------------ point estimate
RATE_GRID = np.deg2rad(np.linspace(DOMAIN[0], DOMAIN[1], 1441))   # 0.125 deg/h spacing


def moments(values):
    c = values - values.mean(axis=1, keepdims=True)
    return np.mean(c**2, axis=1)


def periodogram_rate(z_moments, frames, return_ties=False):
    """Phase-profiled least squares with one common amplitude (equal-weight periodogram).

    z_moments: (trials, K) complex centred second moments. Returns degrees per hour.
    Grid points within a relative 1e-9 of the maximum count as tied and the smallest
    such rate is taken, so the choice does not depend on floating-point rounding. With
    visits at 0, 3 and 6 h the scores at v and v +- 60 deg/h are identical for any data
    (an exact alias); return_ties=True also flags replays whose maximum is tied with a
    grid point at least 30 deg/h away, for which a point estimate is undetermined.
    """
    times = np.asarray(frames) / 12
    kernel = np.exp(-2j * times[:, None] * RATE_GRID[None, :])
    scores = np.abs(z_moments @ kernel)
    maxima = scores.max(axis=1)
    near = scores >= maxima[:, None] * (1 - 1e-9)
    ix = near.argmax(axis=1)
    estimate = RATE_GRID[ix].copy()
    far = np.abs(RATE_GRID[None, :] - RATE_GRID[ix][:, None]) >= np.deg2rad(30)
    tied = np.any(near & far, axis=1)
    inner = (ix > 0) & (ix < len(RATE_GRID) - 1)
    rows = np.flatnonzero(inner)
    left, mid, right = (scores[rows, ix[rows] + d] for d in (-1, 0, 1))
    denom = left + right - 2 * mid
    offset = np.where(denom < 0, (left - right) / (2 * np.where(denom < 0, denom, -1)), 0)
    estimate[rows] += np.clip(offset, -.5, .5) * (RATE_GRID[1] - RATE_GRID[0])
    if return_ties:
        return np.rad2deg(estimate), tied
    return np.rad2deg(estimate)


# ------------------------------------------------------------------------- summary
def wilson(hits, count, z=1.959963984540054):
    hits, count = np.asarray(hits, float), np.asarray(count, float)
    p = hits / count
    denom = 1 + z**2 / count
    middle = (p + z**2 / (2 * count)) / denom
    radius = z / denom * np.sqrt(p * (1 - p) / count + z**2 / (4 * count**2))
    return middle - radius, middle + radius


def seed(*parts):
    return np.random.SeedSequence([ROOT_SEED, *[int(p) for p in parts]])


def write_csv(path, rows):
    import csv
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    import csv
    import gzip
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
