"""Shared definitions for the circadian single-cell sequencing analyses (seq-circadian).

Units: time in hours, rates in degrees per hour unless a name ends in _rad. A cell is a
complex number x + iy in a two-dimensional clock plane. At a collection with n cells,
    mean            m   = mean(x)                         (direction: period 2 pi)
    second moment   Z   = mean((x - m)^2)                 (axis = arg(Z) / 2: period pi)
The covariance axis is unchanged by any per-collection offset of all cells (batch shift);
the mean direction is not.

Pre-specified constants (fixed before any time-resolved statistic was computed)
------------------------------------------------------------------------------
* truth: one turn per circadian cycle. SCN collections are labelled in circadian time in
  constant darkness and fly collections in zeitgeber or circadian time, so the truth is
  15 deg/h in the labelled units; if the labels count external hours in darkness, the
  rate is 360/tau with tau ~ 23.7 h (C57BL/6), 15.2 deg/h. Sets keep the truth if they
  contain any rate in TRUTH_BAND.
* rivals: arrhythmic (0), 12-h harmonic (30), period 30 h (12) and period 18 h (20).
* rate domain for set construction: DOMAIN (width 45 deg/h, the axis alias period of a
  4-h grid), containing every rival with a margin of 7.5 deg/h.
"""
import hashlib
import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DERIVED = HERE / "derived"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER.parent / "src"))

ROOT_SEED = 2026113001
TRUTH_BAND = (15.0, 15.2)
TRUTH = 15.0
RIVALS = {"arrhythmic": 0.0, "period 30 h": 12.0, "period 18 h": 20.0, "12-h harmonic": 30.0}
DOMAIN = (-7.5, 37.5)
ALPHA = 0.05

CLOCK_MOUSE = ["Arntl", "Npas2", "Clock", "Cry1", "Cry2", "Per1", "Per2", "Per3", "Nr1d1", "Nr1d2",
               "Dbp", "Tef", "Hlf", "Nfil3", "Bhlhe40", "Bhlhe41", "Ciart", "Rorc"]
CLOCK_FLY = ["per", "tim", "vri", "Pdp1", "cwo", "Clk", "cry"]
# Canonical order of mRNA peaks around the cycle, used only to fix the handedness of the plane.
CANONICAL_MOUSE = ["Nr1d1", "Dbp", "Per1", "Per2", "Cry1", "Arntl"]
CANONICAL_FLY = ["vri", "per", "tim", "Pdp1", "Clk", "cry"]
SCN_TIMES = tuple(range(14, 59, 4))
FLY_TIMES = (2, 6, 10, 14, 18, 22)


# ----------------------------------------------------------------------------- data
def load_scn(cls="neuron"):
    table = pd.read_csv(DERIVED / "scn-cells.csv.gz")
    if cls != "all":
        table = table[table.cls == cls]
    return table.reset_index(drop=True)


def load_fly(condition=None):
    table = pd.read_csv(DERIVED / "fly-cells.csv.gz", dtype={"date": str})
    if condition is not None:
        table = table[table.condition == condition]
    return table.reset_index(drop=True)


def log_expression(table, genes):
    """log1p(counts per 10,000) of the clock genes, and log10 of the cell's total count."""
    counts = table[genes].to_numpy(float)
    total = table["total"].to_numpy(float)
    return np.log1p(counts / total[:, None] * 1e4), np.log10(total)


def digest(key):
    return hashlib.sha256(("pps-seq:" + key).encode()).hexdigest()


def hashed_fraction(keys):
    """Deterministic pseudo-uniform number in [0, 1) per key (cell barcode + sample)."""
    return np.array([int(digest(k)[:12], 16) / 16**12 for k in keys])


# ----------------------------------------------------------------------------- plane
class Plane:
    """Label-free clock plane: depth-regressed, standardized clock genes, top two components.

    Fitted on pooled cells without collection times. The handedness is fixed so that the
    canonical gene order runs counterclockwise (weighted sum of signed loading steps > 0);
    the plane is rotated so that the first canonical gene loads at angle 0 (display only).
    """

    def __init__(self, X, depth, genes, canonical):
        D = np.column_stack([np.ones(len(X)), depth])
        self.beta = np.linalg.lstsq(D, X, rcond=None)[0]
        R = X - D @ self.beta
        self.mu = R.mean(axis=0)
        self.sd = R.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        S = (R - self.mu) / self.sd
        C = S.T @ S / len(S)
        values, vectors = np.linalg.eigh(C)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        loadings = vectors[:, 0] + 1j * vectors[:, 1]
        idx = [genes.index(g) for g in canonical]
        lc = loadings[idx]
        nxt = np.roll(lc, -1)
        self.handedness_score = float(np.sum(np.abs(lc) * np.abs(nxt) * np.sin(np.angle(nxt) - np.angle(lc))))
        if self.handedness_score < 0:
            loadings = np.conj(loadings)
            self.handedness_score = -self.handedness_score
        loadings = loadings * np.exp(-1j * np.angle(loadings[idx[0]]))
        self.loadings = loadings
        self.genes = list(genes)
        self.eigenvalues = values
        self.explained = values[:2] / values.sum()

    def project(self, X, depth):
        D = np.column_stack([np.ones(len(X)), depth])
        S = (X - D @ self.beta - self.mu) / self.sd
        return S @ self.loadings


# ----------------------------------------------------------------------------- per-collection moments
def mean_stats(z, centre):
    """Mean direction statistics: M = mean(z) - centre, tangential per-cell variance, information."""
    n = len(z)
    m = z.mean() - centre
    c = z - z.mean()
    u = 1j * m / abs(m) if abs(m) > 0 else 1j
    vperp = np.mean((c.real * u.real + c.imag * u.imag) ** 2)
    cov = np.cov(np.stack([c.real, c.imag]), bias=True)
    return dict(n=n, M=m, vperp=vperp, cov=cov, p_cell=4 * abs(m) ** 2 / vperp)


def axis_stats(z):
    """Axis statistics: Z = mean((z - mean)^2), anisotropy, tangential sandwich variance, information."""
    n = len(z)
    c = z - z.mean()
    e = c ** 2
    Z = e.mean()
    a = np.mean(np.abs(c) ** 2) / 2
    w = e - Z
    u = 1j * Z / abs(Z) if abs(Z) > 0 else 1j
    vperp = np.mean((w.real * u.real + w.imag * u.imag) ** 2)
    cov = np.cov(np.stack([w.real, w.imag]), bias=True)
    rho = abs(Z) / (2 * a)           # S = a I + r Q(theta) gives Z = 2 r exp(2 i theta): rho = r / a
    return dict(n=n, Z=Z, a=a, rho=rho, vperp=vperp, cov=cov,
                q_cell=4 * abs(Z) ** 2 / vperp, q_gauss=4 * rho ** 2 / (1 - rho ** 2))


def wrap180(x):
    return (np.asarray(x) + 90) % 180 - 90


def wrap360(x):
    return (np.asarray(x) + 180) % 360 - 180


# ----------------------------------------------------------------------------- rate estimation
GRID = np.linspace(-90, 90, 7201)          # deg/h, 0.025 deg/h spacing


def profile(values, weights, times, harmonic, grid=GRID):
    """|sum_k w_k V_k exp(-i harmonic omega t_k)| over a rate grid (deg/h)."""
    t = np.asarray(times, float)
    kernel = np.exp(-1j * harmonic * np.deg2rad(grid)[None, :] * t[:, None])
    return np.abs((np.asarray(weights) * np.asarray(values)) @ kernel)


def argmax_rate(values, weights, times, harmonic, domain=DOMAIN, grid=GRID):
    inside = (grid >= domain[0]) & (grid <= domain[1])
    g = grid[inside]
    s = profile(values, weights, times, harmonic, g)
    j = int(np.argmax(s))
    if 0 < j < len(g) - 1:
        y0, y1, y2 = s[j - 1], s[j], s[j + 1]
        curvature = y0 - 2 * y1 + y2
        if curvature < 0:
            return float(g[j] + np.clip(0.5 * (y0 - y2) / curvature, -.5, .5) * (g[1] - g[0]))
    return float(g[j])


# ----------------------------------------------------------------------------- separations
def psi_profile(gaps_deg, times, weights, harmonic):
    """min_b sum_k w_k sin^2(harmonic (b + h t_k)/2), closed form, h in deg/h."""
    h = np.deg2rad(np.atleast_1d(np.asarray(gaps_deg, float)))
    t = np.asarray(times, float)
    w = np.asarray(weights, float)
    return (w.sum() - np.abs(np.exp(1j * harmonic * h[:, None] * t[None, :]) @ w)) / 2


# ----------------------------------------------------------------------------- arcs and acceptance
def cone_arcs(moment, covariance, n, alpha, period):
    """Direction arcs tangent to the Wald ellipse of a complex statistic (sandwich covariance / n).

    period = pi for the axis (arc in axis-angle units), 2 pi for the mean direction.
    Returns centre and half-width in radians of the angle (axis or direction).
    """
    q = -2 * np.log(alpha)
    cov = np.asarray(covariance) / np.asarray(n)[..., None, None]
    xx = moment.real ** 2 - q * cov[..., 0, 0]
    yy = moment.imag ** 2 - q * cov[..., 1, 1]
    xy = moment.real * moment.imag - q * cov[..., 0, 1]
    spread = np.hypot(xx - yy, 2 * xy)
    big = (xx + yy + spread) / 2
    small = (xx + yy - spread) / 2
    direction = np.arctan2(2 * xy, xx - yy) / 2
    direction += np.where(moment.real * np.cos(direction) + moment.imag * np.sin(direction) < 0, np.pi, 0)
    half = np.arctan2(np.sqrt(np.maximum(-small, 0)), np.sqrt(np.maximum(big, 0)))
    if period == np.pi:
        return direction / 2, np.where(big <= 0, np.pi / 2, half / 2)
    return direction, np.where(big <= 0, np.pi, half)


def accepts(centers, radii, times, rates_rad, period):
    """Rates for which all per-collection arcs share a phase (exact endpoint test).

    centers, radii: (m, K) radians; times (K,) hours; rates_rad (R,) radians per hour.
    """
    phase = centers[:, :, None] - np.asarray(times)[None, :, None] * rates_rad
    endpoints = phase - radii[:, :, None]
    accepted = np.zeros((len(centers), len(rates_rad)), dtype=bool)
    half = period / 2
    for lower in np.moveaxis(endpoints, 1, 0):
        diff = (lower[:, None, :] - phase + half) % period - half
        accepted |= np.all(np.abs(diff) <= radii[:, :, None] + 5e-13, axis=1)
    return accepted


def required_tolerance(angles_deg, times, rate, period_deg):
    """Half the shortest arc covering (angle - rate t) mod period: the smallest common tolerance."""
    offsets = np.sort((np.asarray(angles_deg) - rate * np.asarray(times)) % period_deg)
    gaps = np.diff(np.r_[offsets, offsets[0] + period_deg])
    return float((period_deg - gaps.max()) / 2)


def overlap_threshold(times, gap_deg_h, period_deg):
    """Lambda(h)/4: the tolerance at which rates differing by h share a law at these times."""
    offsets = np.sort((gap_deg_h * np.asarray(times)) % period_deg)
    gaps = np.diff(np.r_[offsets, offsets[0] + period_deg])
    return float((period_deg - gaps.max()) / 4)


# ----------------------------------------------------------------------------- utilities
def wilson(hits, count, z=1.959963984540054):
    hits, count = np.asarray(hits, float), np.asarray(count, float)
    p = hits / count
    denom = 1 + z ** 2 / count
    middle = (p + z ** 2 / (2 * count)) / denom
    radius = z / denom * np.sqrt(p * (1 - p) / count + z ** 2 / (4 * count ** 2))
    return middle - radius, middle + radius


def seed(*parts):
    return np.random.SeedSequence([ROOT_SEED, *[int(p) for p in parts]])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


def read_csv(path):
    return pd.read_csv(path)
