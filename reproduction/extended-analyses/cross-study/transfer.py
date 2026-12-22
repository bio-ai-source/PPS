"""Source clock and inference for transport between independent laboratories."""
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER / "seq-circadian"))
sys.path.insert(0, str(HERE.parent / "fixed-budget"))
import common as cm
from design_menu import best, geometry_scores, menu, serialize

CALENDARS = {"GSE288579": np.arange(2, 23, 4), "GSE292219": np.arange(3, 24, 4)}
SOURCE_TIMES = np.array([0, 6, 12, 18])
RATES = np.array([15., 0., 30., 12., 20., 105.])
INFERENCE = ("Frozen origin",)
Q = -2 * np.log(.05 / 3)
ELIGIBLE = ["Asgr1", "Cps1", "Apob", "Slc10a1", "Pck1"]
OTHER = ["Pecam1", "Kdr", "Clec4g", "Lyz2", "Adgre1", "Ptprc", "Krt19", "Col1a1", "Des"]


def profile_distance(z, times, rates):
    """Residual Euclidean norm after fitting a complex offset and amplitude."""
    centred = z - z.mean(axis=-1, keepdims=True)
    centred_ss = np.sum(abs(centred)**2, axis=-1)
    waves = np.exp(1j * np.deg2rad(rates)[:, None] * times)
    waves -= waves.mean(axis=1, keepdims=True)
    wave_ss = np.sum(abs(waves)**2, axis=1)
    unit = np.divide(waves, np.sqrt(wave_ss)[:, None], out=np.zeros_like(waves),
                     where=wave_ss[:, None] > 1e-12)
    explained = abs(np.einsum("...k,rk->...r", centred, unit.conj()))**2
    return np.sqrt(np.maximum(centred_ss[..., None] - explained, 0)), np.sqrt(centred_ss), wave_ss > 1e-12


def unbiased_visit_covariance(cov, counts):
    """Convert empirical per-cell second moments (denominator n) to sample covariance."""
    n = np.asarray(counts, dtype=float)
    if np.any(n <= 1):
        raise ValueError("Estimating covariance requires at least two cells per visit.")
    return cov * (n / (n - 1))[..., None, None]


def compatible(mode, moments, cov, counts, times, rates, eta, shape):
    if mode == "Profiled origin, Wald":
        from profile_wald import accepts_shape
        return accepts_shape(moments, cov / counts[..., None, None], times, rates, shape)
    if mode == "Frozen origin":
        centres, widths = cm.cone_arcs(moments, cov, counts, .05/3, 2*np.pi)
        return cm.accepts(centres, np.minimum(np.pi, widths + np.deg2rad(eta)),
                          times, np.deg2rad(rates), 2*np.pi)
    # Under the model ||P z|| <= e ||C z||, both orthogonal projections
    # contract errors. The triangle inequality adds at most (1+e) ||error||.
    residual, centred, rotating = profile_distance(moments, times, rates)
    allowance = shape * rotating
    lam = np.linalg.eigvalsh(cov)[..., -1].clip(min=0)
    noise_bound = np.sqrt((Q * lam / counts).sum(axis=-1))
    return residual <= (allowance * centred[..., None] +
                        (1 + allowance) * noise_bound[..., None] + 1e-10)


def outcomes(accepted):
    keep = accepted[:, 0]
    np.testing.assert_array_equal(keep, accepted[:, -1], err_msg="Exact 4-hour lattice alias diverged")
    return np.column_stack((keep, keep & ~accepted[:, 1:3].any(axis=1),
                            keep & ~accepted[:, 1:5].any(axis=1), keep & ~accepted[:, -1]))


OUTCOMES = ["retain", "joint_distant", "joint_four", "spurious_alias_exclusion"]


def fit_source():
    cells = pd.read_csv(HERE.parent / "liver/liver-clock-cells.csv.gz")
    x, depth = cm.log_expression(cells, cm.CLOCK_MOUSE)
    plane = cm.Plane(x, depth, cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
    z = plane.project(x, depth)
    groups = [sorted(g.mouse.unique()) for _,g in cells.groupby("zt")]
    masks = {m: cells.mouse.to_numpy() == m for g in groups for m in g}
    means = {m: z[mask].mean() for m,mask in masks.items()}
    origin = np.mean([np.mean([means[m] for m in group]) for group in groups])
    covs = {m: np.cov(np.array([z[mask].real,z[mask].imag]), ddof=1) for m,mask in masks.items()}
    quartets = list(product(*groups))
    means = np.array([[means[m]-origin for m in q] for q in quartets])
    covs = np.array([[covs[m] for m in q] for q in quartets])
    eta = np.quantile([cm.required_tolerance(np.angle(row, deg=True), SOURCE_TIMES, 15, 360)
                       for row in means], .9)
    ratios = []
    for key in combinations(range(4),3):
        ii = list(key)
        residual, centred, _ = profile_distance(means[:,ii], SOURCE_TIMES[ii], np.array([15.]))
        ratios.extend(residual[:,0]/centred)
    shape = np.quantile(ratios,.9)
    return plane, origin, means, covs, eta, shape


def project_external(table, weights, origin):
    x, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    shift = weights.depth_intercept.to_numpy() + depth[:,None] * weights.depth_slope.to_numpy()
    standard = (x - shift - weights.residual_mean.to_numpy()) / weights.residual_sd.to_numpy()
    return standard @ (weights.pc_real.to_numpy() + 1j*weights.pc_imag.to_numpy()) - origin


def interpolate(values, times):
    low = times // 6
    fraction = (times % 6 / 6).reshape((1, len(times)) + (1,) * (values.ndim-2))
    return values[:, low] * (1-fraction) + values[:, (low+1)%4] * fraction

