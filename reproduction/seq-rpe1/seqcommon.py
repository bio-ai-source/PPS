"""Shared definitions for the RPE1 sequencing analyses (seq-rpe1/).

Planes and angles follow the conventions of the manuscript: a cell is a complex number
z = x + iy in a two-dimensional plane; the covariance (major) axis of a cohort is half
the argument of the centred complex second moment m = E[(z - Ez)^2]; eigengap/trace is
rho = |m| / E|z - Ez|^2; the per-cell angular information is the sandwich quantity
4|m|^2 / Var(Im(c^2 exp(-i arg m))), which equals 4 rho^2/(1 - rho^2) for Gaussian cells.

Planes used here:
  expression   top two principal components of standardized log expression of the
               Tirosh et al. (2016) S and G2/M genes, fitted without FUCCI or labels;
               rotated so that the mean S-gene loading points along +x and reflected so
               that the mean G2/M loading lies at a positive angle;
  seq-FUCCI    the two index-sort FUCCI intensities of the sequenced cells (log10):
               x = archived RFP, y = archived GFP (Cdt1-RFP and Geminin-GFP in the source study);
  live FUCCI   the per-track min-max normalized live-imaging labels (x = Geminin,
               y = Cdt1), as in the rest of the paper.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DERIVED = HERE / "derived"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
ROOT_SEED = 2026113001
TARGET = 1e4                    # library-size normalization target (counts per 10,000)
FRAMES_PER_HOUR = 12
WINDOW = 73                     # frames of a six-hour window, as in Supplementary Note 6
WINDOWS = {"W1": 6, "W2": 78}   # window origin frames: 0.5-6.5 h and 6.5-12.5 h after division
SCHEDULES = {"equal": (0, 36, 72), "shifted": (0, 31, 72),
             "window-early": (0, 18, 72), "window-late": (0, 54, 72)}
RIVAL = 60.0
FRACTIONS = (0.2, 0.3, 0.5)     # pilot, gold standard, destructive part of the live tracks


LANDMARK_LEVEL = 0.3            # empirical landmark: archive RFP crosses 30% of its rise
SMOOTH_POSITIONS = 9            # running-median width (positions) for the reporter curve


def cached_njit(function):
    """Use Numba when installed; the same numeric function also runs in plain Python."""
    try:
        from numba import njit
    except ModuleNotFoundError as error:
        if error.name != "numba":
            raise
        return function
    return njit(cache=True)(function)


def seed(*parts):
    return np.random.SeedSequence([ROOT_SEED, *[int(p) for p in parts]])


def reference_mask(cells):
    """Cells whose phase composition is that of balanced growth: the pulse-labeled cells.

    The chase group was enriched for early-order cells (about 81% (pooled) before the RFP landmark against
    39-47% in the pulse group), so the chase group cannot calibrate a steady-state age distribution.
    """
    return cells.condition.str.startswith("Pulse").to_numpy()


# --------------------------------------------------------------------------- inputs
def load_cells():
    return pd.read_csv(DERIVED / "cells.csv.gz")


def load_cc():
    """(cells, genes) total UMI counts of the present cell-cycle genes, gene table."""
    counts = pd.read_csv(DERIVED / "cc-counts.csv.gz")
    genes = pd.read_csv(DERIVED / "cell-cycle-genes.csv")
    genes = genes[genes.present == 1].reset_index(drop=True)
    if counts.columns[1:].tolist() != genes.hgnc_symbol.tolist():
        raise ValueError("cc-counts columns differ from the gene table")
    return counts, genes


def log_expression(counts, umi):
    return np.log1p(np.asarray(counts, float) / np.asarray(umi, float)[:, None] * TARGET)


# ---------------------------------------------------------------------------- plane
class Plane:
    """Label-free cell-cycle plane: PCA of standardized log expression of the gene set."""

    def __init__(self, logx, is_s, centre_groups=None):
        logx = np.asarray(logx, float)
        if centre_groups is not None:
            logx = centre_within(logx, centre_groups)
        self.mean = logx.mean(axis=0)
        self.sd = logx.std(axis=0, ddof=1)
        self.sd[self.sd == 0] = 1.0
        z = (logx - self.mean) / self.sd
        _, singular, vt = np.linalg.svd(z, full_matrices=False)
        loadings = vt[:2].T
        self.variance_share = (singular[:2] ** 2 / np.sum(singular ** 2)).tolist()
        s_dir = loadings[np.asarray(is_s)].mean(axis=0)
        g_dir = loadings[~np.asarray(is_s)].mean(axis=0)
        angle = np.arctan2(s_dir[1], s_dir[0])
        rot = np.array([[np.cos(-angle), -np.sin(-angle)], [np.sin(-angle), np.cos(-angle)]])
        loadings = loadings @ rot.T
        g = g_dir @ rot.T
        if np.arctan2(g[1], g[0]) < 0:
            loadings[:, 1] *= -1
        self.loadings = loadings
        self.s_angle = float(np.degrees(np.arctan2(*loadings[np.asarray(is_s)].mean(axis=0)[::-1])))
        self.g_angle = float(np.degrees(np.arctan2(*loadings[~np.asarray(is_s)].mean(axis=0)[::-1])))

    def project(self, logx, centre_groups=None):
        logx = np.asarray(logx, float)
        if centre_groups is not None:
            logx = centre_within(logx, centre_groups)
        xy = ((logx - self.mean) / self.sd) @ self.loadings
        return xy[:, 0] + 1j * xy[:, 1]


def centre_within(values, groups):
    out = np.array(values, float)
    groups = np.asarray(groups)
    grand = out.mean(axis=0)
    for g in np.unique(groups):
        rows = groups == g
        out[rows] = out[rows] - out[rows].mean(axis=0) + grand
    return out


# ------------------------------------------------------------------- circular stats
def circular_mean(angles, weights=None):
    w = np.ones_like(angles) if weights is None else weights
    s = np.sum(w * np.exp(1j * angles))
    return float(np.angle(s)), float(np.abs(s) / np.sum(w))


def circular_correlation(a, b):
    """Fisher-Lee circular correlation (invariant to separate rotations of a and b).

    rho = sum_{i<j} sin(a_i - a_j) sin(b_i - b_j) / sqrt(sum sin^2(a_i - a_j) sum sin^2(b_i - b_j)),
    computed in O(n) from first and second trigonometric moments (Fisher 1993, eq. 6.36).
    Positive values mean that b increases with a (same sense of rotation).
    """
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    A = np.sum(np.cos(a) * np.cos(b))
    B = np.sum(np.sin(a) * np.sin(b))
    C = np.sum(np.cos(a) * np.sin(b))
    D = np.sum(np.sin(a) * np.cos(b))
    E, F = np.sum(np.cos(2 * a)), np.sum(np.sin(2 * a))
    G, H = np.sum(np.cos(2 * b)), np.sum(np.sin(2 * b))
    return float(4 * (A * B - C * D) / np.sqrt((n * n - E * E - F * F) * (n * n - G * G - H * H)))


def concordance(theta, psi):
    """Best common offset, mean resultant length and median |deviation| (deg) of theta - psi."""
    d = np.exp(1j * (theta - psi))
    offset = np.angle(d.mean())
    resid = np.angle(d * np.exp(-1j * offset))
    return float(np.degrees(offset)), float(np.abs(d.mean())), float(np.degrees(np.median(np.abs(resid))))


def eta_squared(z, groups):
    """Share of the total spread sum |z - mean|^2 between the groups."""
    z = np.asarray(z)
    total = np.sum(np.abs(z - z.mean()) ** 2)
    between = 0.0
    for g in pd.unique(np.asarray(groups)):
        part = z[np.asarray(groups) == g]
        between += len(part) * np.abs(part.mean() - z.mean()) ** 2
    return float(between / total)


# --------------------------------------------------------------- cycle coordinates
def tie_rank(position, cells):
    """Ranks 1..N of cells ordered by published position, ties broken by a cell hash."""
    key = [int(hashlib.sha256(("pps-seq-rpe1-tie:" + c).encode()).hexdigest()[:12], 16) for c in cells]
    order = np.lexsort((np.asarray(key), np.asarray(position)))
    rank = np.empty(len(order), int)
    rank[order] = np.arange(1, len(order) + 1)
    return rank


def era_fraction(position, cells, reference):
    """Cycle fraction from the published FUCCI order through the steady-state age distribution.

    In balanced exponential growth with doubling time T the fraction of cells younger than
    age a is F(a) = 2(1 - 2^(-a/T)); a cell at population quantile u therefore has cycle
    fraction phi = -log2(1 - u/2) (ergodic rate analysis, Kafri et al. 2013).

    The quantile u of every cell is taken in the REFERENCE population (boolean mask), the
    cells whose phase composition is that of balanced growth; within a position bin the
    cells are spread uniformly over the bin's quantile range in the order of a cell hash.
    """
    position = np.asarray(position)
    reference = np.asarray(reference, bool)
    ref = np.sort(position[reference])
    below = np.searchsorted(ref, position, side="left") / len(ref)       # F(pos-)
    upto = np.searchsorted(ref, position, side="right") / len(ref)       # F(pos)
    rank = tie_rank(position, cells)
    first = {}
    count = {}
    for p, r in zip(position, rank):
        first[p] = min(first.get(p, r), r)
        count[p] = count.get(p, 0) + 1
    within = np.array([(r - first[p] + 0.5) / count[p] for p, r in zip(position, rank)])
    u = below + within * (upto - below)
    return -np.log2(1 - np.clip(u, 0, 1) / 2)


# ------------------------------------------------------------------ weighted moments
def moments(z, w=None):
    """Mean, centred complex second moment, spread, per-cell sandwich covariance of c^2.

    z: (cells,) complex; w: nonnegative weights (default equal). Returns dict.
    """
    z = np.asarray(z)
    w = np.ones(len(z)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mean = np.sum(w * z)
    c = z - mean
    c2 = c ** 2
    m = np.sum(w * c2)
    spread = np.sum(w * np.abs(c) ** 2)
    dev = c2 - m
    parts = np.stack([dev.real, dev.imag])
    cov = (parts * w) @ parts.T                    # per-cell covariance of (Re, Im) of c^2
    rotated = c2 * np.exp(-1j * np.angle(m))
    var_im = np.sum(w * (rotated.imag - np.sum(w * rotated.imag)) ** 2)
    return dict(mean=mean, moment=m, spread=spread, gap=np.abs(m) / spread, cov=cov,
                info=4 * np.abs(m) ** 2 / var_im, axis_deg=np.degrees(np.angle(m) / 2))


def load_module(name, path):
    """Import a sibling analysis module under a distinct name (several are called common.py)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bio():
    """rpe1-biology/common.py (live-imaging loaders, axial regression, G1 markers)."""
    return load_module("rpe1_biology_common", PAPER / "rpe1-biology" / "common.py")


def dest():
    """rpe1-destructive/common.py (splits, destructive draws, Wald arcs, rival events)."""
    return load_module("rpe1_destructive_common", PAPER / "rpe1-destructive" / "common.py")


def axial_slope(moment, spread, limit=90.0):
    """Branch-free dense rate (deg/h) of an axis trajectory sampled every 5 min."""
    return bio().axial_slope(np.asarray(moment), np.asarray(spread), FRAMES_PER_HOUR, limit)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
