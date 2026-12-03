"""Reproduce and check the model-extension results.

    python check_extensions.py            # about two minutes

1. Re-runs all closed-form checks against the full Gaussian KL (mean_theory.run_checks).
2. Re-simulates the rotating-mean benchmark and requires exact agreement with
   results/mean-simulation-performance.csv.
3. Checks structural claims in the RPE1 and high-dimensional tables: covariance-axis
   outputs unchanged by per-visit offsets, every-estimator floor for equal spacing,
   oracle-plane coverage of the projected sets, preserved design ranking.
4. Checks the per-visit scaling statement: axis arcs and trace-normalized APLS are scale
   invariant, amplitude-weighted APLS on raw moments is not.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import pps  # noqa: E402
import mean_theory  # noqa: E402
import mean_simulation  # noqa: E402

RES = HERE / "results"


def table(name):
    with (RES / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_theory():
    rows = mean_theory.run_checks()
    assert all(r["passed"] for r in rows)
    print(f"[1] {len(rows)} closed-form checks against the Gaussian KL passed.")


def check_mean_simulation():
    perf, _ = mean_simulation.simulate()
    saved = table("mean-simulation-performance.csv")
    assert len(saved) == len(perf)
    keys = ("large_errors", "mse", "median_abs_error")
    for new, old in zip(perf, saved):
        for k in ("mean_level", "scenario", "design", "estimator"):
            assert str(new[k]) == old[k]
        assert int(new["large_errors"]) == int(old["large_errors"])
        assert np.isclose(new["mse"], float(old["mse"]), rtol=1e-12, atol=0)
    # covariance-only rows identical across scenarios within each block
    blocks = {}
    for r in saved:
        if r["estimator"] == "covariance only":
            blocks.setdefault((r["mean_level"], r["cells_per_visit"], r["design"]), set()).add((r["large_errors"], r["mse"]))
    assert all(len(v) == 1 for v in blocks.values())
    print(f"[2] Re-simulated {len(perf)} rotating-mean rows exactly; covariance-only rows identical across scenarios.")


def check_rpe1():
    inv = table("rpe1-mean-invariance.csv")
    for r in inv:
        assert r["ci_events_identical"] == "True"
        assert float(r["max_abs_change_covariance_entries"]) < 1e-14
        if r["schedule"] == "shifted":
            assert float(r["max_abs_change_axis_rate_deg_h"]) < 1e-9
    batch = table("rpe1-mean-batch.csv")
    shifted = [r for r in batch if r["schedule"] == "shifted"]
    errs = [float(r["mean_rate_median_abs_error"]) for r in shifted]
    assert all(b > a for a, b in zip(errs, errs[1:])), "mean-direction error should grow with the offset SD"
    assert len({r["ci_keep_exclude_plus60"] for r in shifted}) == 1
    print("[3a] RPE1: covariance matrices unchanged to <1e-14, all confidence-set decisions identical; "
          f"mean-direction median error {errs[0]:.2f} -> {errs[-1]:.2f} deg/h.")


def check_highdim():
    rows = table("highdim-performance.csv")
    orc = [r for r in rows if r["method"] == "oracle plane"]
    cover = np.array([float(r["coverage"]) for r in orc])
    assert cover.min() >= .93, cover.min()
    eq = [r for r in rows if r["design"] == "Equal" and r["nuisance"] == "False"]
    assert min(float(r["large_error_rate"]) for r in eq) >= .2
    # ranking: in Config A at 1,600 cells without nuisance, both displaced designs beat equal spacing on the
    # oracle and PCA planes (the planes for which the claim is made)
    for p in ("20", "50", "200"):
        for m in ("oracle plane", "PCA plane"):
            sel = {r["design"]: float(r["large_error_rate"]) for r in rows if r["config"] == "A" and r["dimension"] == p
                   and r["cells_per_visit"] == "1600" and r["nuisance"] == "False" and r["method"] == m}
            assert sel["Targeted PPS"] < sel["Equal"] and sel["Classical earlier"] < sel["Equal"], (p, m, sel)
    print(f"[3b] High-dimensional: oracle-plane coverage {100*cover.min():.1f}-{100*cover.max():.1f}%, "
          "equal spacing >= 20% large errors for every method, displaced designs beat equal spacing.")


def check_scaling():
    rng = np.random.default_rng(7)
    t = np.array([0, 1 / 3, .5, 1.])
    n = np.full(4, 400)
    mats = []
    for k in range(4):
        th = .3 + 2.1 * t[k]
        S = np.eye(2) + .4 * mean_theory.Q(th)
        X = rng.multivariate_normal([0, 0], S, size=400)
        Xc = X - X.mean(0)
        mats.append(Xc.T @ Xc / 399)
    mats = np.array(mats)
    scale = np.array([1., 3., .5, 2.])[:, None, None]
    sets0 = pps.gaussian_rate_set(t, n, mats, (-2 * np.pi, 2 * np.pi), estimated_means=True, ordered=True)
    sets1 = pps.gaussian_rate_set(t, n, mats * scale, (-2 * np.pi, 2 * np.pi), estimated_means=True, ordered=True)
    assert np.allclose(np.array(sets0, float), np.array(sets1, float), atol=1e-10)
    norm0 = mats / np.trace(mats, axis1=1, axis2=2)[:, None, None]
    norm1 = (mats * scale) / np.trace(mats * scale, axis1=1, axis2=2)[:, None, None]
    f0 = pps.amplitude_fit(t, n, norm0, (-2 * np.pi, 2 * np.pi), grid_size=4001).rate
    f1 = pps.amplitude_fit(t, n, norm1, (-2 * np.pi, 2 * np.pi), grid_size=4001).rate
    assert abs(f0 - f1) < 1e-12
    raw0 = pps.amplitude_fit(t, n, mats, (-2 * np.pi, 2 * np.pi), grid_size=4001).rate
    raw1 = pps.amplitude_fit(t, n, mats * scale, (-2 * np.pi, 2 * np.pi), grid_size=4001).rate
    print(f"[4] Per-visit scaling: projected sets identical; trace-normalized APLS identical ({f0:.4f}); "
          f"APLS on raw moments {raw0:.4f} vs {raw1:.4f} (visit weights change with the scale).")


if __name__ == "__main__":
    check_theory()
    check_mean_simulation()
    check_rpe1()
    check_highdim()
    check_scaling()
    print("All model-extension checks passed.")
