"""Check the saved achievability results (no new simulation except small re-checks).

Asserts, from results/*.csv:
  1. the 88 schedules match those regenerated from seed 20261125;
  2. PLR coverage at the truth is within Monte Carlo error of 95% at every schedule
     (two-sided binomial test at level 0.001 per schedule) and pooled;
  3. pathwise invariance deviations are below 1e-8;
  4. the maximin tests have Monte Carlo size close to 5%;
  5. ordering of procedures at every schedule (within 4 Monte Carlo standard errors):
     PLR exclusion <= maximin <= closest-law Neyman-Pearson <= Theorem 2 cap;
  6. the Monte Carlo closest-law power agrees with the exact archived value;
  7. cell counts are ordered cap <= NP <= maximin <= PLR <= gated (within bootstrap CIs);
  8. the KL-for-80% table is reproduced from gap-decomposition.csv;
  9. a fresh small re-simulation of the PLR coverage at the nonuniform schedule.

    python check_achievability.py
"""
import numpy as np
from scipy.stats import binomtest

import common as cm
import gap_decomposition as gd


def main():
    archived = cm.load_schedules()
    rebuilt = cm.reconstruct_schedules()
    assert all(np.allclose(a[1], b[1], atol=1e-15) for a, b in zip(archived, rebuilt))

    rows = cm.read_rows(cm.RESULTS / "plr-validation.csv")
    assert len(rows) == 88
    kept = np.array([int(r["truth_kept"]) for r in rows])
    n = np.array([int(r["experiments"]) for r in rows])
    p_values = [binomtest(int(k), int(m), 1 - cm.ALPHA).pvalue for k, m in zip(kept, n)]
    assert min(p_values) > 1e-3, min(p_values)
    pooled = kept.sum() / n.sum()
    se = np.sqrt(0.95 * 0.05 / n.sum())
    assert abs(pooled - 0.95) < 4 * se, pooled
    assert max(float(r["invariance_max_deviation"]) for r in rows) < 1e-8
    print(f"PLR coverage: per-schedule {kept.min() / n[0]:.4f}-{kept.max() / n[0]:.4f}, "
          f"pooled {pooled:.4f} (SE {se:.4f}); smallest binomial p = {min(p_values):.3f}")

    maximin = cm.read_rows(cm.RESULTS / "maximin-power.csv")
    sizes = np.array([float(r["null_rejection_check"]) for r in maximin])
    assert np.all(np.abs(sizes - cm.ALPHA) < 0.004), (sizes.min(), sizes.max())
    for r in maximin:
        if r["np_power_mc"] not in ("", None):
            exact = next(float(p["simple_pair_power"]) for p in cm.read_rows(
                cm.PAPER / "rival-power" / "gaussian-power.csv")
                if np.isclose(float(p["time_3"]), float(r["time_3"])) and np.isclose(float(p["time_2"]), float(r["time_2"])))
            mc = float(r["np_power_mc"])
            assert abs(mc - exact) < 4 * np.sqrt(max(exact * (1 - exact), 1e-4) / 50_000) + 0.004, (mc, exact)
            print(f"closest-law power {r['schedule']}: Monte Carlo {mc:.4f}, exact {exact:.4f}")

    gaps = cm.read_rows(cm.RESULTS / "gap-decomposition.csv")
    for r in gaps:
        m, p, cap, npw = (float(r[k]) for k in ("maximin", "plr_exclusion", "cap", "neyman_pearson"))
        se_m = np.sqrt(max(m * (1 - m), 1e-4) / int(r["maximin_draws"]))
        se_p = np.sqrt(max(p * (1 - p), 1e-4) / int(r["plr_experiments"]))
        assert p <= m + 4 * np.hypot(se_m, se_p), r
        assert m <= npw + 4 * se_m, r
        assert npw <= cap + 1e-9, r
    print("ordering PLR <= maximin <= Neyman-Pearson <= cap holds at all 88 schedules.")

    counts = cm.read_rows(cm.RESULTS / "cell-counts.csv")
    order = ("cap", "np", "maximin", "plr", "gated")
    for schedule in ("Nonuniform", "Near alias"):
        for target in (0.8, 0.9):
            values = []
            for proc in order:
                hit = next(r for r in counts if r["schedule"] == schedule and r["procedure"] == proc
                           and r["event"] == "exclusion" and float(r["target_power"]) == target)
                low = float(hit["bootstrap_low"]) if hit["bootstrap_low"] not in ("", "nan") else float(hit["cells_per_visit"])
                high = float(hit["bootstrap_high"]) if hit["bootstrap_high"] not in ("", "nan") else float(hit["cells_per_visit"])
                values.append((proc, float(hit["cells_per_visit"]), low, high))
            for (p1, v1, l1, h1), (p2, v2, l2, h2) in zip(values, values[1:]):
                assert l1 <= h2 * 1.000001, (schedule, target, p1, p2, values)
            print(schedule, target, ", ".join(f"{p} {v:,.0f}" for p, v, _, _ in values))

    stored = cm.read_rows(cm.RESULTS / "kl-for-80.csv")
    kl = np.array([float(r["KL"]) for r in gaps])
    for row in stored:
        if row["procedure"] == "cap":
            continue
        y = np.array([float(r[row["procedure"]]) for r in gaps])
        assert np.isclose(gd.crossing(kl, y, float(row["target_power"])), float(row["KL_needed"]), rtol=1e-12)
    print("KL-for-80% table reproduced.")

    # 9. fresh re-simulation of coverage and exclusion at the nonuniform schedule
    t = np.array(cm.NAMED["Nonuniform"])
    counts8000 = [cm.N_CELLS] * 3
    rng = np.random.default_rng(424242)
    critical = next(float(r["critical_value"]) for r in rows if r["schedule"] == "Nonuniform")
    z_tilde, _ = cm.eigenbasis_moments(cm.radii(t), counts8000, rng, 4000)
    z = cm.rotate(z_tilde, t, 0.1, 2.0)        # a different rate and phase
    c = cm.weights(t, counts8000)
    fresh = (cm.plr_statistic(z, t, c, 0.1) <= critical).mean()
    assert abs(fresh - 0.95) < 4 * np.sqrt(0.95 * 0.05 / 4000), fresh
    print(f"fresh coverage at rate 0.1, phase 2.0 (nonuniform): {fresh:.4f}")

    # 10. four-visit benchmark sets: coverage near 95%, point-estimate large errors match archive
    bench = cm.read_rows(cm.RESULTS / "benchmark-sets.csv")
    for r in bench:
        cov = float(r["coverage"])
        assert abs(cov - 0.95) < 4 * np.sqrt(0.95 * 0.05 / int(r["trials"])), r
        assert abs(int(r["point_large_errors"]) - int(r["benchmark_large_errors"])) <= 2, r
    print("four-visit benchmark: coverage", ", ".join(f"{float(r['coverage']):.4f}" for r in bench),
          "| large errors match the four-visit benchmark (difference <= 2)")
    print("All achievability checks passed.")


if __name__ == "__main__":
    main()
