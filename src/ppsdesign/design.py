"""Choose visit times and cell allocations from a candidate set.

An anisotropy model maps visit times to r/a at those times. Use ``ou_anisotropy`` for
the decaying Ornstein-Uhlenbeck benchmark, ``table_anisotropy`` to interpolate a pilot
profile, or any callable. Several models can be supplied to plan robustly: the chosen
design then minimizes the worst ratio of its loss to the best loss attainable under
each model (minimax regret ratio).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .core import (angular_information, cells_needed, effective_information, exact_aliases,
                   pair_certificate, risk_proxy, separation, ziv_zakai)

__all__ = ["ou_anisotropy", "table_anisotropy", "table_weights", "lattice_schedules",
           "evaluate", "Design", "search"]


def ou_anisotropy(epsilon, damping, noise_variance=0.0):
    """r/a(t) = epsilon exp(-2 damping t) / (1 + noise variance) for the OU benchmark."""
    def model(times):
        return epsilon * np.exp(-2 * damping * np.asarray(times, float)) / (1 + noise_variance)
    return model


def table_anisotropy(times, anisotropy):
    """Linear interpolation of a pilot anisotropy profile (r/a against time)."""
    grid = np.asarray(times, float)
    values = np.asarray(anisotropy, float)
    if grid.ndim != 1 or not grid.size or grid.shape != values.shape:
        raise ValueError("Supply one anisotropy value for each pilot time.")
    if (not np.isfinite(grid).all() or not np.isfinite(values).all()
            or np.any((values < 0) | (values >= 1)) or len(np.unique(grid)) != len(grid)):
        raise ValueError("Pilot times must be finite and unique, with anisotropy in [0, 1).")
    order = np.argsort(grid)
    grid, values = grid[order], values[order]

    def model(t):
        return np.interp(np.asarray(t, float), grid, values)
    return model


def table_weights(times, weights):
    """Linear interpolation of a pilot per-cell precision weight profile."""
    grid = np.asarray(times, float)
    values = np.asarray(weights, float)
    if grid.ndim != 1 or not grid.size or grid.shape != values.shape:
        raise ValueError("Supply one weight value for each pilot time.")
    if (not np.isfinite(grid).all() or not np.isfinite(values).all()
            or np.any(values < 0) or len(np.unique(grid)) != len(grid)):
        raise ValueError("Pilot times must be finite and unique, with nonnegative weights.")
    order = np.argsort(grid)
    grid, values = grid[order], values[order]

    def model(t):
        return np.interp(np.asarray(t, float), grid, values)
    return model


def lattice_schedules(start, stop, step, visits, *, min_gap=None, fixed=None):
    """All schedules of ``visits`` times on a lattice that include the ``fixed`` times.

    By default the first and last lattice points are fixed. ``min_gap`` is the
    smallest allowed spacing (default one step).
    """
    if not np.isfinite([start, stop, step]).all() or stop <= start or step <= 0:
        raise ValueError("Require finite start < stop and a positive lattice step.")
    if visits < 1 or (min_gap is not None and (not np.isfinite(min_gap) or min_gap < 0)):
        raise ValueError("Supply a positive visit count and a nonnegative minimum gap.")
    # Clip the final tick to the requested window even when its span is off-grid.
    ticks = int(np.floor((stop - start) / step + 1e-10))
    # Decimal rounding would destroy exact aliases on grids such as thirds.
    lattice = start + step * np.arange(ticks + 1)
    fixed = (lattice[0], lattice[-1]) if fixed is None else tuple(fixed)
    if len(set(fixed)) != len(fixed) or any(
        not np.any(np.isclose(lattice, value, rtol=0, atol=1e-9)) for value in fixed
    ):
        raise ValueError("Fixed visits must be distinct points on the specified lattice.")
    min_gap = step if min_gap is None else min_gap
    free = [x for x in lattice if all(abs(x - f) > 1e-9 for f in fixed)]
    needed = visits - len(fixed)
    if needed < 0:
        raise ValueError("More fixed times than visits.")
    schedules = []
    for chosen in itertools.combinations(free, needed):
        times = np.sort(np.array([*fixed, *chosen], float))
        if np.all(np.diff(times) >= min_gap - 1e-9):
            schedules.append(times)
    return schedules


def _band_minimum(times, weights, band, grid_size=4097, *, readout="axial"):
    """Sample the band and include exact geometric aliases between grid points."""
    lo, hi = band
    if not np.isfinite([lo, hi]).all() or not 0 <= lo <= hi:
        raise ValueError("Rival differences must satisfy 0 <= low <= high.")
    if lo == 0 or len(np.unique(np.asarray(times)[weights > 0])) < 2:
        return float(lo), 0.0
    aliases = exact_aliases(times, weights, hi, readout=readout)
    in_band = aliases[aliases >= np.nextafter(lo, -np.inf)]
    if len(in_band):
        return float(np.clip(in_band[0], lo, hi)), 0.0
    grid = np.linspace(lo, hi, grid_size) if lo < hi else np.array([lo])
    scores = separation(grid, times, weights, readout=readout)
    i = int(np.argmin(scores))
    return float(grid[i]), float(scores[i])


def _visit_weights(counts, profile, per_cell_weights):
    if per_cell_weights:
        return np.asarray(counts, float) * np.asarray(profile, float)
    return angular_information(counts, profile)


def _objective_value(times, counts, profile, domain_width, band, objective, large_error,
                     *, readout="axial", per_cell_weights=False):
    weights = _visit_weights(counts, profile, per_cell_weights)
    if objective == "maximin":
        return -_band_minimum(times, weights, band, readout=readout)[1]
    # Valley-filled Ziv-Zakai risks. They rank schedules reliably under optimization;
    # the interval-error (union) MSE is accurate for typical schedules but gives no
    # weight to near-aliases at the edge of the rate domain, which an optimizer exploits.
    risk = ziv_zakai(times, weights, domain_width, large_error=large_error, readout=readout)
    return risk.mse if objective == "mse" else risk.large_error


def evaluate(times, counts, anisotropy_model, domain_width, *, band=None, large_error=np.pi / 2,
             alpha=0.05, power=0.8, readout="axial", per_cell_weights=False):
    """Summary of one design under one anisotropy or per-cell weight model."""
    times = np.asarray(times, float)
    counts = np.asarray(counts, float)
    profile = anisotropy_model(times)
    weights = _visit_weights(counts, profile, per_cell_weights)
    band = (large_error, domain_width) if band is None else band
    worst_gap, worst_psi = _band_minimum(times, weights, band, readout=readout)
    risk = ziv_zakai(times, weights, domain_width, large_error=large_error, readout=readout)
    union = risk_proxy(times, weights, domain_width, large_error=large_error, readout=readout)
    bound = ziv_zakai(times, weights, domain_width, large_error=large_error, rigorous=True,
                      readout=readout)
    fractions = counts / counts.sum()
    if per_cell_weights:
        total, _ = cells_needed(times, None, worst_gap, power=power, alpha=alpha,
                                fractions=fractions, per_cell_weights=profile, readout=readout)
    else:
        total, _ = cells_needed(times, profile, worst_gap, power=power, alpha=alpha,
                                fractions=fractions, readout=readout)
    return dict(times=times.tolist(), counts=[int(n) for n in counts],
                local_information=effective_information(times, weights, readout=readout),
                certificate=pair_certificate(times, weights, domain_width, readout=readout),
                min_band_kl=worst_psi / 2, worst_gap=worst_gap,
                predicted_large_error=risk.large_error, predicted_mse=union.mse,
                zz_mse=risk.mse,
                bayes_bound_large_error=bound.large_error, bayes_bound_mse=bound.mse,
                cells_for_worst_rival=total)


def _ratio(value, best, objective):
    """Loss relative to the best attainable loss (>= 1); maximin values are negated separations."""
    if objective == "maximin":
        if best == 0:
            return 1.0
        return (-best) / max(-value, 1e-300)
    if objective == "large_error":
        # A floor of 0.1% keeps the ratio meaningful when the best design almost never fails.
        return (value + 1e-3) / (best + 1e-3)
    return value / max(best, 1e-300)


def _integer_counts(target, total, minimum=0):
    """Apportion the specified budget while respecting the integer visit floor."""
    counts = np.maximum(np.floor(target).astype(np.int64), minimum)
    while counts.sum() < total:
        counts[np.argmax(target - counts)] += 1
    while counts.sum() > total:
        excess = np.where(counts > minimum, counts - target, -np.inf)
        counts[np.argmax(excess)] -= 1
    return counts


def _optimize_allocation(times, total, rhos, domain_width, band, objective, large_error,
                         min_fraction, best=None, *, readout="axial", per_cell_weights=False):
    """One allocation for all anisotropy or weight models.

    With a single model (best=None) the loss itself is minimized; with several models
    the worst regret ratio relative to the per-model optima ``best`` is minimized.
    """
    k = len(times)

    def unpack(logits):
        raw = np.exp(logits - logits.max())
        raw /= raw.sum()
        return min_fraction + (1 - k * min_fraction) * raw

    def values(logits):
        counts = total * unpack(logits)
        return [_objective_value(times, counts, rho, domain_width, band, objective, large_error,
                                 readout=readout, per_cell_weights=per_cell_weights)
                for rho in rhos]

    def loss(logits):
        current = values(logits)
        if best is None:
            return current[0]
        return max(_ratio(v, b, objective) for v, b in zip(current, best))

    winner = None
    starts = [np.zeros(k)] + [np.eye(k)[j] * 1.5 for j in range(k)]
    for start in starts:
        result = minimize(loss, start, method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400 * k})
        if winner is None or result.fun < winner.fun:
            winner = result
    counts = _integer_counts(total * unpack(winner.x), total, int(np.ceil(total * min_fraction)))
    return counts, [_objective_value(times, counts, rho, domain_width, band, objective, large_error,
                                     readout=readout, per_cell_weights=per_cell_weights)
                    for rho in rhos]


@dataclass
class Design:
    times: np.ndarray
    counts: np.ndarray
    loss: float
    regret: float
    per_model: list = field(default_factory=list)


def search(candidates, total_cells, anisotropy_models, domain_width, *, objective="mse",
           band=None, large_error=np.pi / 2, allocation="equal", min_fraction=0.1, top=10,
           readout="axial", per_cell_weights=False):
    """Rank candidate schedules.

    objective: 'mse' or 'large-error' (valley-filled Ziv-Zakai risk) or 'maximin'
    (largest smallest separation over ``band``, the targeted PPS criterion).
    anisotropy_models: one callable, or a list for robust planning. Set
    ``per_cell_weights=True`` when the callable returns per-cell precision weights
    directly (for example from ``table_weights`` for directed circadian means).
    allocation: 'equal' or 'optimize' (cells per visit chosen by the criterion).
    readout: 'axial' (180-degree covariance axis, default) or 'directed' (360-degree mean).
    """
    models = anisotropy_models if isinstance(anisotropy_models, (list, tuple)) else [anisotropy_models]
    objective = {"large-error": "large_error"}.get(objective, objective)
    if objective not in ("mse", "large_error", "maximin"):
        raise ValueError("objective must be 'mse', 'large-error' or 'maximin'.")
    band = (large_error, domain_width) if band is None else band
    candidates = [np.asarray(times, float) for times in candidates]
    if allocation not in ("equal", "optimize"):
        raise ValueError("allocation must be 'equal' or 'optimize'.")
    if (not isinstance(total_cells, (int, float, np.integer, np.floating))
            or not np.isfinite(total_cells) or total_cells <= 0 or total_cells != int(total_cells)):
        raise ValueError("total_cells must be a positive integer.")
    total_cells = int(total_cells)
    if not np.isfinite(min_fraction) or not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must lie in [0, 1].")
    if not candidates or any(len(t) == 0 for t in candidates):
        raise ValueError("Supply at least one candidate schedule with one or more times.")
    if allocation == "optimize" and any(len(t) * int(np.ceil(min_fraction * total_cells))
                                         > total_cells for t in candidates):
        raise ValueError("The total budget cannot provide the integer minimum at every visit.")
    rhos = {i: [model(times) for model in models] for i, times in enumerate(candidates)}

    # Best attainable loss under each model separately (its own allocation if optimized).
    best_per_model = []
    for m in range(len(models)):
        values = []
        for i, times in enumerate(candidates):
            if allocation == "optimize":
                _, (value,) = _optimize_allocation(
                    times, total_cells, [rhos[i][m]], domain_width, band, objective, large_error,
                    min_fraction, readout=readout, per_cell_weights=per_cell_weights)
            else:
                counts = _integer_counts(np.full(len(times), total_cells / len(times)), total_cells)
                value = _objective_value(
                    times, counts, rhos[i][m], domain_width, band, objective, large_error,
                    readout=readout, per_cell_weights=per_cell_weights)
            values.append(value)
        best_per_model.append(min(values))

    designs = []
    for i, times in enumerate(candidates):
        if allocation == "optimize":
            counts, values = _optimize_allocation(
                times, total_cells, rhos[i], domain_width, band, objective, large_error,
                min_fraction, best=None if len(models) == 1 else best_per_model,
                readout=readout, per_cell_weights=per_cell_weights)
        else:
            counts = _integer_counts(np.full(len(times), total_cells / len(times)), total_cells)
            values = [_objective_value(
                times, counts, rho, domain_width, band, objective, large_error,
                readout=readout, per_cell_weights=per_cell_weights) for rho in rhos[i]]
        ratios = [_ratio(v, b, objective) for v, b in zip(values, best_per_model)]
        worst = int(np.argmax(ratios))
        designs.append(Design(times, counts, float(values[worst]),
                              float(ratios[worst]), [float(v) for v in values]))
    designs.sort(key=lambda d: (d.regret, d.loss))
    return designs[:top]
