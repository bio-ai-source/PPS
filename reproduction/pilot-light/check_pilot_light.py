"""Verify every number quoted in the main text and Supplementary Note 7.

    python pilot-light/check_pilot_light.py

Reads the result tables of pilot-light/, drug-robustness/, and seq-circadian/
and asserts the quoted values (rounded as printed).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
R = HERE / "results"
D = PAPER / "drug-robustness" / "results"
B = PAPER / "design-benchmark" / "results"
failures = []


def check(label, value, expected, tol):
    ok = abs(value - expected) <= tol
    print(f"{'ok ' if ok else 'BAD'} {label}: {value:.4g} (quoted {expected})")
    if not ok:
        failures.append(label)


def main():
    lad = pd.read_csv(R / "ladder-rules.csv", dtype={"acquisition": str})
    x = lad[(lad.origin == 6) & (lad.n == 50) & (lad.tolerance == "historical")]
    for rule, quoted in (("historical", 81.3), ("snapshot pilot", 82.2), ("prior only", 87.55), ("dense pilot", 80.9)):
        check(f"median dual exclusion, {rule}", 100 * x[x.rule == rule].kept_excl_both.median(), quoted, 0.05)
    for rule in ("historical", "snapshot pilot", "prior only"):
        check(f"minimum retention, {rule} (>= 98.9)", 100 * x[x.rule == rule].kept.min(), 99.0, 0.11)
        base = x[x.rule == "equal"].set_index("acquisition").kept_excl_both
        own = x[x.rule == rule].set_index("acquisition").kept_excl_both
        check(f"acquisitions beating equal, {rule}", float((own > base).sum()), 9, 0)
    g0 = lad[(lad.origin == 0) & (lad.n == 50) & (lad.tolerance == "generic 10 deg") &
             lad.rule.isin(["dense pilot", "historical", "snapshot pilot", "prior only", "quarter-early", "quarter-late"])]
    med = g0.groupby("rule").kept.median() * 100
    check("generic 10 deg from mitosis, lowest median retention", med.min(), 77, 0.5)
    check("generic 10 deg from mitosis, highest median retention", med.max(), 93, 0.5)

    scn = pd.read_csv(PAPER / "seq-circadian" / "results" / "collections.csv")
    s = scn[(scn.dataset == "SCN neuron") & (scn.plane == "dynamic")]
    check("SCN held-out information fold range", s.p_cell.max() / s.p_cell.min(), 1278, 1)
    planning = pd.read_csv(PAPER / "seq-circadian" / "results" / "planning-mean-information.csv")
    check("SCN pilot information fold range", planning.p_cell.max() / planning.p_cell.min(), 746.174, 0.001)
    dr = pd.read_csv(PAPER / "seq-circadian" / "results" / "design-replays.csv.gz")
    dr = dr[(dr.signal == "mean") & (dr.tolerance == "declared") & (dr.K == 3) & (dr.n == 200)]
    check("SCN PPS 14-18-54 at 200", 100 * dr[dr.schedule == "14-18-54"]["observed excl all"].iloc[0], 88.8, 0.05)
    check("SCN PPS is best of 220", float(dr["observed excl all"].idxmax() == dr[dr.schedule == "14-18-54"].index[0]), 1, 0)
    check("SCN best equispaced 14-34-54", 100 * dr[dr.schedule == "14-34-54"]["observed excl all"].iloc[0], 17.7, 0.05)
    check("SCN weight-blind 14-22-58", 100 * dr[dr.schedule == "14-22-58"]["observed excl all"].iloc[0], 0.0, 0.0)
    check("SCN mirrored twin 14-50-58", 100 * dr[dr.schedule == "14-50-58"]["observed excl all"].iloc[0], 0.0, 0.0)

    rc = pd.read_csv(R / "rule-comparison.csv")
    rc = rc[rc.plotted_in_6e == 1]
    gaps, twin_gaps, candidate_counts = [], [], []
    for setting, g in rc.groupby("setting", sort=False):
        assert (g.family == "equal").sum() == 1
        candidates = g[g.family.isin(["PPS","Forecast"])].success_percent
        candidate_counts.append(len(candidates))
        twins = g[g.family == "weight-blind twin"]
        assert twins.tie_group.notna().all()
        for _, group in twins.groupby("tie_group"):
            assert len(group) >= 2
            twin_gaps.append(group.success_percent.max() - group.success_percent.min())
        gaps.append(twins.success_percent.max() - candidates.max())
    assert candidate_counts == [4, 1, 1, 1, 2, 2]
    check("settings with at least one design reaching the best displayed tie", sum(x<=1e-9 for x in gaps), 5, 0)
    check("RNA late quarter turn minus forecast (percentage points)", gaps[3], 0.65, 1e-7)
    check("largest spread among ties for the same objective", max(twin_gaps), 83.35, 1e-7)

    ta = pd.read_csv(R / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    t6 = ta[(ta.origin == 6) & (ta.n == 50)]
    check("tolerance-aware history median (86.8)", 100 * t6[t6.rule == "history, tolerance-aware"].kept_excl_both.median(), 86.8, 0.05)
    check("tolerance-aware dense median (84.7)", 100 * t6[t6.rule == "dense pilot, tolerance-aware"].kept_excl_both.median(), 84.7, 0.05)
    check("tolerance-aware history minimum (71.2)", 100 * t6[t6.rule == "history, tolerance-aware"].kept_excl_both.min(), 71.2, 0.05)
    qt = x[x.rule.isin(["quarter-early", "quarter-late"])].groupby("rule").kept_excl_both.min() * 100
    check("quarter-turn minima (52.4)", qt.loc["quarter-early"], 52.4, 0.05)
    check("quarter-turn minima (63.4)", qt.loc["quarter-late"], 63.4, 0.05)
    t0 = ta[(ta.origin == 0) & (ta.n == 50) & (ta.rule == "history, tolerance-aware")]
    late0 = lad[(lad.origin == 0) & (lad.n == 50) & (lad.tolerance == "historical") & (lad.rule == "quarter-late")]
    check("largest tolerance-aware deficit (17)", 100 * (late0.kept_excl_both.median() - t0.kept_excl_both.median()), 17, 0.5)

    pc = pd.read_csv(D / "power-curves.csv")
    boot = pc[pc.arc_method == "angle (studentized bootstrap)"]
    b24 = boot[boot.n == 24].set_index("design")
    plr = pd.read_csv(D / "plr-bootstrap.csv")
    p24 = plr[plr.n == 24].set_index("design")
    for design, quoted in (("PPS, treated weights", 98.0), ("PPS, untreated weights", 76.9), ("Quarter turn, early", 49.4),
                           ("Shifted", 4.6), ("Equal", 0.0), ("Unweighted window", 83.6),
                           ("Unweighted window, tied twin", 59.4), ("Unweighted window, mirrored", 0.2)):
        check(f"palbociclib PLR n=24 {design}", 100 * p24.loc[design, "both_excluded"], quoted, 0.051)
    pt = plr[plr.design == "PPS, treated weights"]
    check("PLR retention, treated PPS, minimum (98)", 100 * pt.kept.min(), 98.0, 0.05)
    check("PLR retention, treated PPS, maximum (99.9)", 100 * pt.kept.max(), 99.9, 0.05)
    for design, quoted in (("PPS, treated weights", 15), ("Unweighted window", 22)):
        s_ = plr[plr.design == design].sort_values("n")
        ys_, ns_ = s_.both_excluded.to_numpy(), s_.n.to_numpy()
        j_ = np.flatnonzero(ys_ >= 0.8)[0]
        c_ = math.exp(math.log(ns_[j_ - 1]) + (0.8 - ys_[j_ - 1]) / (ys_[j_] - ys_[j_ - 1]) * (math.log(ns_[j_]) - math.log(ns_[j_ - 1])))
        check(f"PLR cells for 80%, {design}", c_, quoted, 0.5)
    rho_plr = pd.Series(b24.loc[["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window",
                                 "PPS, untreated weights", "PPS, treated weights"], "psi60_per_cell"].to_numpy()).corr(
        pd.Series(p24.loc[["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window",
                           "PPS, untreated weights", "PPS, treated weights"], "both_excluded"].to_numpy()), method="spearman")
    check("Spearman of separation with PLR success (0.96)", rho_plr, 0.96, 0.005)
    for design, quoted in (("PPS, treated weights", 95.7), ("PPS, untreated weights", 76.1), ("Quarter turn, early", 50.6),
                           ("Shifted", 1.0), ("Equal", 0.0)):
        check(f"palbociclib bootstrap arcs n=24 {design}", 100 * b24.loc[design, "both_excluded"], quoted, 0.05)
    main7 = ["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window", "PPS, untreated weights",
             "PPS, treated weights"]
    rho = pd.Series(b24.loc[main7, "psi60_per_cell"].to_numpy()).corr(pd.Series(b24.loc[main7, "both_excluded"].to_numpy()),
                                                                     method="spearman")
    check("Spearman of separation with success (0.96)", rho, 0.96, 0.005)
    s = boot[boot.design == "PPS, treated weights"].sort_values("n")
    ys, ns = s.both_excluded.to_numpy(), s.n.to_numpy()
    j = np.flatnonzero(ys >= 0.8)[0]
    n80 = math.exp(math.log(ns[j - 1]) + (0.8 - ys[j - 1]) / (ys[j] - ys[j - 1]) * (math.log(ns[j]) - math.log(ns[j - 1])))
    check("palbociclib cells for 80% (about 18)", n80, 18, 0.5)
    tw = pd.read_csv(D / "window-twins.csv")
    t24 = tw[(tw.n == 24) & (tw.arc_method == "angle (studentized bootstrap)")].set_index("design")
    for design, quoted in (("Unweighted window", 88.3), ("Unweighted window, tied twin", 60.8), ("Unweighted window, mirrored", 0.15)):
        check(f"twin {design}", 100 * t24.loc[design, "both_excluded"], quoted, 0.051)
    check("twins share the unweighted score", float(np.ptp(t24.unweighted_band_score) < 1e-9), 1, 0)
    av = pd.read_csv(D / "arc-validity.csv")
    a = av[(av.cohort.str.startswith("treated")) & (av.design == "PPS, treated weights")]
    check("bootstrap-t retention minimum (>= 99)", 100 * a[a.arc_method == "angle (studentized bootstrap)"].kept.min(), 99.1, 0.1)
    check("delta retention at 16 (>= 95)", 100 * a[(a.arc_method == "angle (delta method)") & (a.n == 16)].kept.iloc[0], 95.7, 0.05)
    check("delta retention at 12 (< 95)", 100 * a[(a.arc_method == "angle (delta method)") & (a.n == 12)].kept.iloc[0], 92.4, 0.05)
    check("moment ellipse power max (at most 3)", float(100 * a[a.arc_method == "moment ellipse (Wald)"].both_excluded.max() <= 3), 1, 0)
    cb = pd.read_csv(D / "cohort-bootstrap-valid.csv")
    x = cb[cb.n == 24]
    for key, quoted_share, quoted_median in (("quarter_turn_early", 98.5, 39.8), ("pps_untreated_weights", 98.5, 20.4),
                                             ("unweighted_window", 92.5, 9.3)):
        d = 100 * (x.pps_treated_weights_both - x[f"{key}_both"])
        check(f"bootstrap share vs {key}", 100 * (d > 0).mean(), quoted_share, 0.05)
        check(f"bootstrap median gap vs {key}", d.median(), quoted_median, 0.05)

    cbp = pd.read_csv(D / "cohort-bootstrap-plr.csv")
    for n, key, quoted_share, quoted_median in ((16, "quarter_turn_early", 100.0, 46.5), (16, "pps_untreated_weights", 100.0, 39.4),
                                                (16, "unweighted_window", 93.5, 15.2), (24, "quarter_turn_early", 100.0, 42.0),
                                                (24, "pps_untreated_weights", 98.0, 23.4), (24, "unweighted_window", 94.5, 9.2)):
        x_ = cbp[cbp.n == n]
        d_ = 100 * (x_.pps_treated_weights_both - x_[f"{key}_both"])
        check(f"PLR bootstrap n={n} share vs {key}", 100 * (d_ > 0).mean(), quoted_share, 0.05)
        check(f"PLR bootstrap n={n} median gap vs {key}", d_.median(), quoted_median, 0.051)
    x16 = cbp[cbp.n == 16]
    d16 = 100 * (x16.pps_treated_weights_both - x16.unweighted_window_both)
    check("PLR bootstrap n=16 window 2.5% (-2.2)", d16.quantile(.025), -2.2, 0.05)
    check("PLR bootstrap n=16 window 97.5% (+46.7)", d16.quantile(.975), 46.7, 0.05)

    print("all checks passed" if not failures else f"{len(failures)} check(s) failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
