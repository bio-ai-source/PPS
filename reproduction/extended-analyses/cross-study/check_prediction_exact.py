"""Exact finite-population prediction errors for Supplementary Note 12.

Run this file beside source-weights.csv and the external count panels.
No Monte Carlo samples, network calls or writes are required.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def pools(study):
    weights = pd.read_csv(HERE / "source-weights.csv")
    model = json.loads((HERE / "source-model.json").read_text())
    df = pd.read_csv(HERE / (study + "-panel.csv.gz"))
    depth = df.total.to_numpy()[:, None]
    x = np.log1p(1e4 * df[weights.gene].to_numpy() / depth)
    fitted = (weights.depth_intercept.to_numpy()
              + np.log10(depth) * weights.depth_slope.to_numpy())
    residuals = (x - fitted - weights.residual_mean.to_numpy()) / weights.residual_sd.to_numpy()
    loading = weights.pc_real.to_numpy() + 1j * weights.pc_imag.to_numpy()
    z = residuals @ loading - complex(model["centre_real"], model["centre_imag"])
    threshold = .2 * 16**12
    ref = np.array([int(hashlib.sha256(("pps-seq:" + study + ":" + key).encode())
                        .hexdigest()[:12], 16) < threshold for key in df.barcode])
    keep = df.hepatocyte.to_numpy(bool) & ~df.panel_capped.to_numpy(bool)
    time = df.zt.to_numpy()
    grid = np.unique(time)
    targets = np.array([z[ref & keep & (time == t)].mean() for t in grid])
    samples = [z[~ref & keep & (time == t)] for t in grid]
    N = np.array([len(a) for a in samples])
    means = np.array([a.mean() for a in samples])
    variances = np.array([a.var(ddof=1) for a in samples])
    return grid, targets, N, means, variances


def exact_errors(grid, targets, N, means, variances, total):
    """Integrate over independent simple random samples without replacement."""
    n = total // 3
    assert len(grid) == 6 and n * 3 == total and min(N) >= n
    assert np.all(np.diff(grid) == 4)
    errors = np.zeros((6, 4))
    for j in (0, 1):
        fit = np.arange(j, 6, 2)
        test = np.arange(1 - j, 6, 2)
        delta = grid[test, None] - grid[fit][None, :]
        for col, rate in enumerate([0, 15, 30, 105]):
            W = np.full((3, 3), 1 / 3)
            if rate:
                W = (1 + np.exp(1j * np.deg2rad(rate) * delta)) / 3
            squared_bias = np.abs(W @ means[fit] - targets[test])**2
            variance = np.abs(W)**2 @ ((1 / n - 1 / N[fit]) * variances[fit])
            errors[test, col] = squared_bias + variance
    np.testing.assert_allclose(errors[:, 1], errors[:, 3], atol=1e-10, rtol=0)
    return errors


def main():
    draws = pd.read_csv(HERE / "library-predictions.csv")
    for study in ("GSE288579", "GSE292219"):
        data = pools(study)
        for total in (300, 600):
            errors = exact_errors(*data, total)
            mask = ((draws.study == study) & (draws.budget == total)
                    & (draws.population == "Hepatocyte-enriched"))
            reported = draws.loc[mask].sort_values("withheld_zt")
            np.testing.assert_array_equal(data[0], reported.withheld_zt)
            wins = errors[:, 1] < np.minimum(errors[:, 0], errors[:, 2])
            np.testing.assert_array_equal(wins.astype(int), reported.better_than_both)
            ratios = errors[:, 1].mean() / errors[:, [0, 2]].mean(axis=0)
            print(study, total, "24-h wins", int(wins.sum()), "of 6", "MSE ratios", ratios)


if __name__ == "__main__":
    main()
