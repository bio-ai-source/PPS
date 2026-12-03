"""Transcriptomic avatars: sequenced cells standing in for live-imaged cells of known age.

A live-imaged track synchronized at division has, at age a, a cycle coordinate (for the
main mapping a/T with T its own cycle duration). A sequenced cell has a coordinate from
its FUCCI order (cycle_coordinate.py). An avatar of the track at age a is a sequenced
cell with (nearly) the same coordinate; its expression-plane and index-sort FUCCI
coordinates are then what a destructive assay would have recorded for that track.

* Dense cohorts (pilot and gold standard): every track contributes weight 1/K to each of
  the K = 5 sequenced cells nearest in coordinate (reuse allowed: these are population
  quantities).
* Destructive collections: each of the 3n drawn tracks of a replay receives the nearest
  sequenced cell not yet used in that replay (greedy, visit by visit, in draw order), so
  no sequenced cell is observed twice within a replay.
"""
from __future__ import annotations

import numba
import numpy as np
import pandas as pd

import seqcommon as sc

K_NEAREST = 5
MAPPINGS = ("era", "published", "landmark")


class Pool:
    """Sequenced cells usable as avatars: coordinate (one mapping) and plane values."""

    def __init__(self, mapping="era", subset="all"):
        cells = sc.load_cells()
        coords = pd.read_csv(sc.DERIVED / "cycle-coordinates.csv.gz")
        plane = pd.read_csv(sc.DERIVED / "plane-coordinates.csv.gz")
        if not (coords.cell.equals(cells.cell) and plane.cell.equals(cells.cell)):
            raise ValueError("derived tables out of order")
        column = {"era": "era_fraction", "published": "published_fraction", "landmark": "landmark_coordinate"}[mapping]
        keep = np.ones(len(cells), bool) if subset == "all" else sc.reference_mask(cells)
        coordinate = coords[column].to_numpy()[keep]
        order = np.argsort(coordinate, kind="stable")
        self.mapping, self.subset = mapping, subset
        self.coordinate = coordinate[order]
        self.cell = cells.cell.to_numpy()[keep][order]
        self.values = {
            "expression": (plane.x + 1j * plane.y).to_numpy()[keep][order],
            "seq-FUCCI": (plane.fucci_x + 1j * plane.fucci_y).to_numpy()[keep][order],
        }

    def __len__(self):
        return len(self.coordinate)

    def knn_weights(self, targets, k=K_NEAREST):
        """Weights over pool cells: each target gives 1/k to its k nearest cells."""
        targets = np.asarray(targets, float)
        idx = np.searchsorted(self.coordinate, targets)
        lo = np.clip(idx - k, 0, len(self) - 2 * k)
        cand = lo[:, None] + np.arange(2 * k)[None, :]
        dist = np.abs(self.coordinate[cand] - targets[:, None])
        nearest = np.take_along_axis(cand, np.argsort(dist, axis=1)[:, :k], axis=1)
        w = np.bincount(nearest.ravel(), minlength=len(self)).astype(float) / k
        return w, float(np.median(np.abs(self.coordinate[nearest] - targets[:, None])))


class Tracks:
    """Live-imaged untreated tracks with cycle and G1 durations."""

    def __init__(self, ids, tracks, durations):
        self.ids = list(ids)
        self.points = [tracks[i] for i in self.ids]
        d = durations.set_index("track").loc[self.ids]
        self.cycle = d.cycle_h.to_numpy()
        self.g1 = d.g1_h.to_numpy()
        self.frames = np.array([len(p) for p in self.points])

    def coordinate(self, frame, mapping, kappa):
        age = frame / sc.FRAMES_PER_HOUR
        if mapping in ("era", "published"):
            return age / self.cycle
        before = age < self.g1
        return np.where(before, kappa * age / self.g1,
                        kappa + (1 - kappa) * (age - self.g1) / (self.cycle - self.g1))

    def fucci(self, frame, rows=None):
        rows = range(len(self.ids)) if rows is None else rows
        return np.array([self.points[r][frame, 0] + 1j * self.points[r][frame, 1] for r in rows])

    def subset(self, mask):
        out = object.__new__(Tracks)
        out.ids = [i for i, m in zip(self.ids, mask) if m]
        out.points = [p for p, m in zip(self.points, mask) if m]
        out.cycle, out.g1, out.frames = self.cycle[mask], self.g1[mask], self.frames[mask]
        return out


def load_tracks():
    """All 5,546 untreated tracks split into pilot, gold-standard and destructive parts."""
    bio, dest = sc.bio(), sc.dest()
    groups = bio.load_groups()
    tracks = {}
    for acq in bio.UNTREATED:
        tracks.update(groups[acq])
    durations = pd.read_csv(sc.DERIVED / "live-durations.csv.gz", dtype={"track": str, "acquisition": str})
    parts = dest.split(sorted(tracks), sc.FRACTIONS)
    return {name: Tracks(ids, tracks, durations) for name, ids in zip(("pilot", "gold", "destructive"), parts)}


def kappa():
    d = pd.read_csv(sc.DERIVED / "live-durations.csv.gz", dtype={"track": str, "acquisition": str})
    ok = d.g1_h.notna() & (d.g1_h < d.cycle_h)
    return float(np.median(d.g1_h[ok] / d.cycle_h[ok]))


def cohort_profiles(tracks, pool, origin, frames=sc.WINDOW, mapping="era"):
    """Dense moments per frame of the window in the three planes (pilot or gold cohorts)."""
    k = kappa()
    out = {plane: [] for plane in ("expression", "seq-FUCCI", "live FUCCI")}
    match_error = []
    for f in range(origin, origin + frames):
        targets = tracks.coordinate(f, mapping, k)
        w, err = pool.knn_weights(targets)
        match_error.append(err)
        for plane in ("expression", "seq-FUCCI"):
            out[plane].append(sc.moments(pool.values[plane], w))
        out["live FUCCI"].append(sc.moments(tracks.fucci(f)))
    return out, np.array(match_error)


def stack(profile):
    moment = np.array([p["moment"] for p in profile])
    spread = np.array([p["spread"] for p in profile])
    cov = np.array([p["cov"] for p in profile])
    info = np.array([p["info"] for p in profile])
    gap = np.array([p["gap"] for p in profile])
    mean = np.array([p["mean"] for p in profile])
    return dict(moment=moment, spread=spread, cov=cov, info=info, gap=gap, mean=mean,
                axis=np.degrees(np.unwrap(np.angle(moment)) / 2))


def dense_rate(stacked):
    return float(sc.axial_slope(stacked["moment"], stacked["spread"]))


def alignment(stacked, step=3):
    """Median |axis - direction of mean progression| (deg, axial) over interior frames."""
    mean = stacked["mean"]
    velocity = mean[2 * step:] - mean[:-2 * step]
    direction = np.angle(velocity)
    axis = np.angle(stacked["moment"][step:-step]) / 2
    diff = (np.degrees(axis - direction) + 90) % 180 - 90
    return float(np.median(np.abs(diff)))


@numba.njit(cache=True)
def greedy_match(sorted_coord, targets):
    """targets: (trials, m) in processing order -> (trials, m) indices into sorted_coord."""
    trials, m = targets.shape
    size = len(sorted_coord)
    out = np.empty((trials, m), np.int64)
    for r in range(trials):
        used = np.zeros(size, np.bool_)
        for k in range(m):
            t = targets[r, k]
            lo, hi = 0, size
            while lo < hi:
                mid = (lo + hi) // 2
                if sorted_coord[mid] < t:
                    lo = mid + 1
                else:
                    hi = mid
            left, right = lo - 1, lo
            while left >= 0 and used[left]:
                left -= 1
            while right < size and used[right]:
                right += 1
            if left < 0:
                pick = right
            elif right >= size:
                pick = left
            elif t - sorted_coord[left] <= sorted_coord[right] - t:
                pick = left
            else:
                pick = right
            used[pick] = True
            out[r, k] = pick
    return out


def gaussian_events(moment, cov, frames, n, truth, normals, tolerance=0.0):
    """Monte Carlo probabilities of (kept, +rival excluded, -rival excluded, both) under the
    Gaussian law N(m_k, V_k/n) of a snapshot moment, with the analysis' Bonferroni Wald arcs."""
    dest = sc.dest()
    f = list(frames)
    c = cov[f] / n
    chol = np.linalg.cholesky(c + 1e-18 * np.eye(2))
    noise = np.einsum("kij,dkj->dki", chol, normals)
    draws = moment[f][None, :] + noise[..., 0] + 1j * noise[..., 1]
    centres, radii = dest.gaussian_moment_arcs(draws, c[None, :, :, :])
    return dest.evaluate(centres, radii, frames, truth, tolerance).mean(axis=0)


def psi_per_cell(info, frames, gap_deg=sc.RIVAL):
    """PPS separation per cell at the rival gap from per-cell information at the visits."""
    q = np.asarray(info)[list(frames)]
    t = np.asarray(frames) / sc.FRAMES_PER_HOUR
    h = np.deg2rad(gap_deg)
    return float((q.sum() - abs(np.sum(q * np.exp(2j * h * t)))) / 2)
