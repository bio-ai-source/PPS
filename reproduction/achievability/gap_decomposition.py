"""Decompose the gap between the Theorem 2 cap and attained rival exclusion (88 schedules).

Inputs: source-data/validation-exclusion.csv (cap, gated and unordered projection sets),
rival-power/gaussian-power.csv (closest-law Neyman-Pearson power), and the new
results/maximin-power.csv and results/plr-validation.csv.

Outputs:
  results/gap-decomposition.csv   one row per schedule with every procedure
  results/kl-for-80.csv           closest-law KL at which each procedure reaches 80%
                                  (and 90%) exclusion, from an isotonic fit of power on
                                  log KL across schedules, with a bootstrap over schedules

    python gap_decomposition.py
"""
import numpy as np

import common as cm

TARGETS = (0.8, 0.9)
BOOTSTRAP = 2000
SEED = 20261204


def pava(y, w=None):
    """Isotonic (non-decreasing) least-squares fit by pool-adjacent-violators."""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    blocks = []                      # (value, weight, length)
    for value, weight in zip(y, w):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, l2 = blocks.pop()
            v1, w1, l1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, l1 + l2])
    return np.concatenate([[v] * l for v, _, l in blocks])


def crossing(kl, power, target):
    """Smallest KL at which the isotonic fit of power on log KL reaches the target."""
    order = np.argsort(kl)
    x, y = np.log(np.asarray(kl)[order]), pava(np.asarray(power)[order])
    above = np.flatnonzero(y >= target)
    if not len(above):
        return np.nan
    j = above[0]
    if j == 0:
        return float(np.exp(x[0]))
    # interpolate between the last fitted value below and the first at or above
    x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
    if y1 == y0:
        return float(np.exp(x1))
    return float(np.exp(x0 + (target - y0) * (x1 - x0) / (y1 - y0)))


def main():
    schedules = cm.load_schedules()
    power = cm.read_rows(cm.PAPER / "rival-power" / "gaussian-power.csv")
    maximin = cm.read_rows(cm.RESULTS / "maximin-power.csv")
    plr = cm.read_rows(cm.RESULTS / "plr-validation.csv")
    rows = []
    for i, (label, times, archived) in enumerate(schedules):
        p, m, l = power[i], maximin[i], plr[i]
        for record in (p, m, l):
            assert np.allclose([float(record[f"time_{k}"]) for k in (1, 2, 3)], times, atol=1e-12)
        draws = int(archived["draws"])
        experiments = int(l["experiments"])
        rows.append(dict(
            index=i, schedule=label, time_1=times[0], time_2=times[1], time_3=times[2],
            KL=float(archived["profiled_KL_to_rival"]),
            cap=float(archived["theorem_cap"]),
            neyman_pearson=float(p["simple_pair_power"]),
            maximin=float(m["maximin_power"]), maximin_draws=int(m["maximin_draws"]),
            plr_exclusion=int(l["rival_excluded"]) / experiments,
            plr_joint=int(l["joint"]) / experiments,
            plr_coverage=int(l["truth_kept"]) / experiments, plr_experiments=experiments,
            gated_joint=int(archived["ordered_joint"]) / draws,
            unordered_joint=int(archived["unordered_joint"]) / draws, projection_draws=draws))
    # Ordering checks (Monte Carlo standard errors where relevant)
    violations = []
    for r in rows:
        se_m = np.sqrt(max(r["maximin"] * (1 - r["maximin"]), 1e-4) / r["maximin_draws"])
        se_p = np.sqrt(max(r["plr_exclusion"] * (1 - r["plr_exclusion"]), 1e-4) / r["plr_experiments"])
        if r["plr_exclusion"] > r["maximin"] + 4 * np.hypot(se_m, se_p):
            violations.append(("plr > maximin", r["index"], r["plr_exclusion"], r["maximin"]))
        if r["maximin"] > r["neyman_pearson"] + 4 * se_m:
            violations.append(("maximin > NP", r["index"], r["maximin"], r["neyman_pearson"]))
        if r["neyman_pearson"] > r["cap"] + 1e-9:
            violations.append(("NP > cap", r["index"], r["neyman_pearson"], r["cap"]))
    print("ordering violations:", violations)
    cm.write_rows(cm.RESULTS / "gap-decomposition.csv", rows)

    kl = np.array([r["KL"] for r in rows])
    procedures = {"cap": "Theorem 2 cap (any honest set)",
                  "neyman_pearson": "Closest-law Neyman-Pearson test (oracle phase)",
                  "maximin": "Maximin invariant test (pre-specified rival)",
                  "plr_exclusion": "Profile-likelihood set: rival excluded",
                  "plr_joint": "Profile-likelihood set: truth kept, rival excluded",
                  "gated_joint": "Gated projection set: truth kept, rival excluded",
                  "unordered_joint": "Unordered projection set: truth kept, rival excluded"}
    rng = np.random.default_rng(SEED)
    out = []
    for key, description in procedures.items():
        y = np.array([r[key] for r in rows])
        for target in TARGETS:
            point = crossing(kl, y, target)
            boots = []
            for _ in range(BOOTSTRAP):
                sample = rng.integers(len(kl), size=len(kl))
                boots.append(crossing(kl[sample], y[sample], target))
            boots = np.array(boots)
            exact = (-2 * np.log1p(-(target - cm.ALPHA)**2)) if key == "cap" else np.nan
            out.append(dict(procedure=key, description=description, target_power=target,
                            KL_needed=point if key != "cap" else exact,
                            bootstrap_low=np.nanpercentile(boots, 2.5) if key != "cap" else exact,
                            bootstrap_high=np.nanpercentile(boots, 97.5) if key != "cap" else exact,
                            bootstrap_missing=int(np.isnan(boots).sum()),
                            ratio_to_cap=(point if key != "cap" else exact) / (-2 * np.log1p(-(target - cm.ALPHA)**2))))
    cm.write_rows(cm.RESULTS / "kl-for-80.csv", out)
    for row in out:
        print(f"{row['procedure']:16s} target {row['target_power']:.1f}: KL {row['KL_needed']:7.3f} "
              f"[{row['bootstrap_low']:.3f}, {row['bootstrap_high']:.3f}]  x cap {row['ratio_to_cap']:.2f}")
    coverage = np.array([r["plr_coverage"] for r in rows])
    print("PLR coverage: min %.4f median %.4f max %.4f; pooled %.4f over %d experiments" % (
        coverage.min(), np.median(coverage), coverage.max(),
        np.mean(coverage), sum(r["plr_experiments"] for r in rows)))


if __name__ == "__main__":
    main()
