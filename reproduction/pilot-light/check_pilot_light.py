"""Verify every number quoted in the main text and Supplementary Note 11.

    python pilot-light/check_pilot_light.py

Reads the result tables of pilot-light/, drug-robustness/, design-benchmark-v2/ (robust allocation)
and seq-rpe1/ (time rescaling) and asserts the quoted values (rounded as printed).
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
B = PAPER / "design-benchmark-v2" / "results"
failures = []


def check(label, value, expected, tol):
    ok = abs(value - expected) <= tol
    print(f"{'ok ' if ok else 'BAD'} {label}: {value:.4g} (quoted {expected})")
    if not ok:
        failures.append(label)


def main():
    lad = pd.read_csv(R / "ladder-rules.csv", dtype={"acquisition": str})
    x = lad[(lad.origin == 6) & (lad.n == 50) & (lad.tolerance == "historical")]
    for rule, quoted in (("historical", 81.3), ("snapshot pilot", 82.2), ("prior only", 87.5), ("dense pilot", 80.9)):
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

    h = pd.read_csv(R / "ladder-historical-predictions.csv", dtype={"acquisition": str})
    pub = pd.read_csv(PAPER / "rpe1-destructive" / "results" / "prospective-predictions.csv")
    for n, quoted_h, quoted_d in ((50, 16.1, 13.9), (100, 14.7, 17.4)):
        hs = h[(h.n == n) & h.schedule.isin(["shifted", "quarter-early", "quarter-late", "historical plan"])]
        ps = pub[(pub.n == n) & (pub.schedule != "equal")]
        check(f"history MAE n={n}", 100 * np.mean(np.abs(hs.pred_kept_excl_both - hs.obs_kept_excl_both)), quoted_h, 0.05)
        check(f"dense pilot MAE n={n}", 100 * np.mean(np.abs(ps.pred_kept_excl_both - ps.obs_kept_excl_both_rate)), quoted_d, 0.05)

    c = pd.read_csv(R / "conformal-intervals.csv")
    c = c[(c.predictor == "pilot-bootstrap mean") & c.subset.isin(["n=50, schedules other than equal", "n=100, all schedules"])]
    check("conformal coverage min (89)", 100 * c.conformal_normalized_coverage.min(), 89, 0.5)
    check("conformal coverage max (93)", 100 * c.conformal_normalized_coverage.max(), 93, 0.5)
    b50 = c[c.subset.str.startswith("n=50")].bootstrap_interval_coverage * 100
    b100 = c[c.subset.str.startswith("n=100")].bootstrap_interval_coverage * 100
    check("bootstrap coverage n=50 min (63)", b50.min(), 63, 0.6)
    check("bootstrap coverage n=50 max (69)", b50.max(), 69, 0.5)
    check("bootstrap coverage n=100 min (37)", b100.min(), 37, 0.5)
    check("bootstrap coverage n=100 max (63)", b100.max(), 63, 0.5)
    dec = pd.read_csv(R / "decision-accuracy.csv")
    dd = dec[(dec.event == "kept_excl_both")]
    for predictor, expected in (("plug-in", 0.89737), ("pilot-bootstrap mean", 0.89148),
                                ("pilot replay", 0.90883)):
        check(f"tie-adjusted median Spearman, {predictor}", dd.loc[dd.predictor == predictor, "median_spearman"].item(),
              expected, 1e-5)
    check("share positive (1.0)", dd.share_spearman_positive.min(), 1.0, 0)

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
    sp = pd.read_csv(R / "scn-pilot-size.csv")
    w = sp[(sp.rule == "weighted") & (sp.n == 200)]
    check("SCN 10% pilot neurons per collection (126)", sp[sp.pilot_fraction == 0.10].pilot_cells_per_collection.mean(), 126, 1)
    check("SCN 20% pilot neurons per collection (253)", sp[sp.pilot_fraction == 0.20].pilot_cells_per_collection.mean(), 253, 1)
    check("SCN 2.5-5% pilots fail (max median success)",
          100 * w[w.pilot_fraction <= 0.05].groupby(["pilot_fraction", "K"]).observed_declared_excl_all.median().max(), 0.0, 0.5)

    rc = pd.read_csv(R / "rule-comparison.csv")
    gaps, twin_gaps, best_count = [], [], 0
    for setting, g in rc.groupby("setting", sort=False):
        best = g.success_percent.max()
        pps = g[g.family == "PPS"].success_percent
        best_count += pps.max() >= best - 1e-9
        gaps.append(best - pps.max())
        twins = g[g.family == "weight-blind twin"].success_percent
        twin_gaps.append(twins.max() - twins.min() if len(twins) else 0.0)
    check("settings where PPS is best (5)", float(best_count), 5, 0)
    check("largest shortfall of the best PPS rule (0.7)", max(gaps), 0.65, 0.05)
    check("largest gap between tied weight-blind twins (83)", max(twin_gaps), 83.35, 0.05)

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

    perf = pd.read_csv(B / "robust-allocation-contrasts.csv")
    m = perf[(perf.rule == "Robust PPS-risk (MSE, ZZ) + allocation") & (perf.baseline == "Classical window")]
    check("robust allocation worst MSE ratio (1.17)", m.mse_ratio.max(), 1.17, 0.005)
    check("robust allocation regimes with lower MSE (8)", float((m.mse_ratio < 1).sum()), 8, 0)
    check("robust allocation best MSE gain (2.2)", 1 / m.mse_ratio.min(), 2.2, 0.05)
    check("robust allocation never more large errors", float((m.large_error_difference > 0).sum()), 0, 0)

    t = pd.read_csv(PAPER / "seq-rpe1" / "results" / "time-rescaling.csv")
    w1 = t[t.window == "W1"].set_index("scale").expression_rate_deg_h
    for scale, quoted in ((0.8, -5.4), (1.0, -8.1), (1.5, -10.7), (2.0, -9.6)):
        check(f"transcriptomic W1 rate at s={scale}", w1.loc[scale], quoted, 0.05)
    # tolerance-aware profile-likelihood sets for untreated cells (Supplementary Note 11)
    pt = pd.read_csv(R / "plr-tolerance.csv", dtype={"acquisition": str})
    pt["design"] = pt.designs.str.split(" | ", regex=False)
    pe = pt.explode("design")
    h50 = pe[(pe.n == 50) & (pe.tolerance == "historical")]
    for origin, lo, hi, mn in ((6, 69.9, 90.5, 33.8), (0, 58.5, 88.6, 22.2)):
        y = h50[(h50.origin == origin) & (h50.method == "PLR")]
        med_ = y.groupby("design").kept.median() * 100
        check(f"PL retention median low, origin {origin}", med_.min(), lo, 0.05)
        check(f"PL retention median high, origin {origin}", med_.max(), hi, 0.05)
        check(f"PL retention minimum, origin {origin}", 100 * y.kept.min(), mn, 0.05)
        crit_ = y.groupby("design").median_critical_value.median()
        if origin == 6:
            check("PL median critical value low (0.9)", crit_.min(), 0.9, 0.05)
            check("PL median critical value high (2.2)", crit_.max(), 2.2, 0.05)
        else:
            check("PL median critical value from mitosis (0)", crit_.max(), 0.0, 0.001)
    hs = pt[pt.tolerance == "historical"].drop_duplicates(["acquisition", "origin", "n", "middle_frame", "method"])
    check("PL settings reaching 94% retention (162)", float((hs[hs.method == "PLR"].kept >= 0.94).sum()), 162, 0)
    check("settings in the scan (691)", float((hs.method == "PLR").sum()), 691, 0)
    check("Wald minimum retention over all settings (96.9)", 100 * hs[hs.method == "Wald"].kept.min(), 96.9, 0.05)
    o6 = h50[(h50.origin == 6)].set_index(["design", "method"]).groupby(level=[0, 1]).kept_excl_both.median() * 100
    for design, q_pl, q_w in (("history plan, tolerance-aware", 63.3, 86.7), ("quarter-early", 77.3, 86.8), ("quarter-late", 64.0, 86.4)):
        check(f"PL dual exclusion {design}", o6.loc[(design, "PLR")], q_pl, 0.05)
        check(f"Wald dual exclusion {design}", o6.loc[(design, "Wald")], q_w, 0.05)
    o0 = h50[(h50.origin == 0) & (h50.design == "history plan, tolerance-aware")].groupby("method").kept_excl_both.median() * 100
    check("PL from mitosis, tolerance-aware plan (70.2)", o0.loc["PLR"], 70.2, 0.05)
    check("Wald from mitosis, tolerance-aware plan (25.7)", o0.loc["Wald"], 25.7, 0.05)
    bud = pd.read_csv(R / "plr-tolerance-budget.csv", dtype={"acquisition": str})
    bud["design"] = bud.designs.str.split(" | ", regex=False)
    bud = bud.explode("design")
    b6 = bud[(bud.origin == 6) & bud.design.isin(["quarter-early", "quarter-late", "dense-pilot plan", "history plan",
                                                    "history plan, tolerance-aware"])]
    wmed = b6[b6.method == "Wald"].groupby("design").cells_80.median()
    check("Wald cells for 80% low (38.9)", wmed.min(), 38.9, 0.05)
    check("Wald cells for 80% high (49.3)", wmed.max(), 49.3, 0.05)
    reach = b6[b6.method == "PLR"].groupby("design").cells_80.apply(lambda v: np.isfinite(v).sum())
    check("PL reaches 80% within 50 cells in at most 4 of 9 acquisitions", float(reach.max()), 4, 0)
    nn = pe[(pe.n == 50) & (pe.tolerance == "none") & (pe.origin == 6) & (pe.method == "PLR")]
    nmed = nn.groupby("design").kept.median() * 100
    check("PL without tolerance retention median low (65.8)", nmed.min(), 65.8, 0.05)
    check("PL without tolerance retention median high (77.1)", nmed.max(), 77.1, 0.05)
    check("PL without tolerance median critical value (11.9)", nn.drop_duplicates(["acquisition", "middle_frame"]).median_critical_value.median(), 11.9, 0.05)
    dp = pe[(pe.n == 50) & (pe.tolerance == "dense pilot") & (pe.method == "PLR")]
    check("PL with dense-pilot tolerance also invalid (min retention < 94)", float(dp.kept.min() < 0.94), 1, 0)

    # noise-aware SCN tolerance (Supplementary Note 11)
    st = pd.read_csv(R / "scn-pilot-tolerance.csv")
    pub_cols = list(pd.read_csv(R / "scn-pilot-size.csv").columns)
    check("noise-aware run reproduces baseline SCN pilot columns",
          float(st[pub_cols].equals(pd.read_csv(R / "scn-pilot-size.csv"))), 1, 0)
    w10 = st[(st.rule == "weighted") & (st.pilot_fraction == 0.10)]
    for K, q_common, q_na in ((2, 58.8, 68.9), (3, 34.2, 74.6), (4, 33.4, 89.8)):
        y = w10[(w10.K == K) & (w10.n == 200)]
        check(f"SCN 10% K={K} common median at 200", 100 * y.observed_declared_excl_all.median(), q_common, 0.05)
        check(f"SCN 10% K={K} noise-aware median at 200", 100 * y.observed_noiseaware_excl_all.median(), q_na, 0.05)
    check("SCN 10% schedules with zero noise-aware tolerance (63%)", 100 * (w10.noiseaware_max_deg == 0).mean(), 63, 0.5)
    for n, lo_c, hi_c, lo_n, hi_n in ((200, 95.7, 98.3, 89.3, 92.1), (400, 93.7, 98.1, 75.6, 76.9)):
        kc = w10[w10.n == n].groupby("K").observed_declared_kept.min() * 100
        kn = w10[w10.n == n].groupby("K").observed_noiseaware_kept.min() * 100
        check(f"SCN 10% common min retention low at {n}", kc.min(), lo_c, 0.05)
        check(f"SCN 10% common min retention high at {n}", kc.max(), hi_c, 0.05)
        check(f"SCN 10% noise-aware min retention low at {n}", kn.min(), lo_n, 0.05)
        check(f"SCN 10% noise-aware min retention high at {n}", kn.max(), hi_n, 0.05)
    small = st[(st.rule == "weighted") & (st.pilot_fraction <= 0.05) & (st.n == 200)]
    check("SCN 2.5-5% both rules fail at 200 (max median < 5)",
          100 * small.groupby(["pilot_fraction", "K"])[["observed_declared_excl_all", "observed_noiseaware_excl_all"]].median().max().max(), 4.7, 0.05)
    small4 = st[(st.rule == "weighted") & (st.pilot_fraction <= 0.05) & (st.n == 400)]
    med4 = small4.groupby(["pilot_fraction", "K"]).observed_noiseaware_excl_all.median() * 100
    check("SCN 2.5-5% noise-aware best median at 400 (30.8)", med4.max(), 30.8, 0.05)
    check("SCN 5% noise-aware min retention at 400 for that rule (60.4)",
          100 * small4[small4.pilot_fraction == 0.05].groupby("K").observed_noiseaware_kept.min().min(), 60.4, 0.05)
    w20 = st[(st.pilot_fraction == 0.20)]
    check("SCN 20% noise-aware tolerance zero everywhere", float((w20.noiseaware_max_deg[w20.rule == "weighted"] == 0).all()), 1, 0)
    t20 = w20[(w20.rule == "weighted") & (w20.K == 3)].set_index("n")
    check("SCN 20% K=3 noise-aware at 200 (93.9)", 100 * t20.loc[200, "observed_noiseaware_excl_all"], 93.9, 0.05)
    check("SCN 20% K=3 common at 200 (88.8)", 100 * t20.loc[200, "observed_declared_excl_all"], 88.8, 0.05)
    check("SCN 20% K=3 noise-aware retention at 200 (99.4)", 100 * t20.loc[200, "observed_noiseaware_kept"], 99.4, 0.05)
    check("SCN 20% K=3 noise-aware at 400 (99.6)", 100 * t20.loc[400, "observed_noiseaware_excl_all"], 99.6, 0.05)
    check("SCN 20% K=3 common at 400 (100)", 100 * t20.loc[400, "observed_declared_excl_all"], 100.0, 0.05)
    f4 = w20[(w20.rule == "flat") & (w20.K == 4) & (w20.n == 200)].iloc[0]
    check("SCN weight-blind K=4 common (0.0)", 100 * f4.observed_declared_excl_all, 0.0, 0.0)
    check("SCN weight-blind K=4 noise-aware (90.4)", 100 * f4.observed_noiseaware_excl_all, 90.4, 0.05)

    # reference-matched slowing factor (Supplementary Note 11)
    sf = pd.read_csv(PAPER / "seq-rpe1" / "results" / "slowing-factor.csv")
    sp_ = pd.read_csv(PAPER / "seq-rpe1" / "results" / "slowing-factor-plan.csv").set_index("schedule")
    check("PPS for s visit frames (49 55 61)", float(sp_.loc["PPS for s", "frames"] == "49 55 61"), 1, 0)
    low = sf[sf.true_s < 1.5]
    check("slowing median within 0.06 (s0 = 1, 1.25)", (low.median_s_hat - low.true_s).abs().max(), 0.06, 0.0051)
    check("chi-square coverage min (70)", 100 * sf.coverage.min(), 70, 0.5)
    check("chi-square coverage max (97)", 100 * sf.coverage.max(), 97, 0.5)
    c1 = sf[(sf.true_s == 1.0) & (sf.n <= 100)].boot_coverage * 100
    check("bootstrap coverage s0=1, n<=100 min (93.0)", c1.min(), 93.0, 0.05)
    check("bootstrap coverage s0=1, n<=100 max (97.0)", c1.max(), 97.0, 0.05)
    fx = sf[sf.schedule != "PPS for s"].boot_coverage * 100
    check("bootstrap coverage fixed schedules min (85.2)", fx.min(), 85.2, 0.05)
    check("bootstrap coverage fixed schedules max (99.8)", fx.max(), 99.8, 0.05)
    p50 = sf[(sf.true_s == 1.25) & (sf.n == 50)].set_index("schedule").boot_excludes_one * 100
    for name, quoted in (("equal", 58.0), ("shifted", 88.2), ("quarter-early", 72.8), ("quarter-late", 94.3), ("PPS for s", 97.7)):
        check(f"exclusion of s=1 at s0=1.25, n=50, {name}", p50.loc[name], quoted, 0.051)
    p100 = sf[(sf.true_s == 1.25) & (sf.n == 100)].boot_excludes_one * 100
    check("exclusion of s=1 at s0=1.25, n=100 min (89.7)", p100.min(), 89.7, 0.05)
    check("exclusion of s=1 at s0=1.25, n=100 max (100)", p100.max(), 100.0, 0.05)
    rho_s = pd.Series(sp_.loc[p50.index, "profiled_info_per_cell"].to_numpy()).corr(pd.Series(p50.to_numpy()), method="spearman")
    check("Spearman of information with power for s (0.90)", rho_s, 0.90, 0.005)
    r50 = sf[(sf.true_s == 1.0) & (sf.n == 50)].set_index("schedule").rmse
    check("PPS for s RMSE at s0=1, n=50 (0.041)", r50.loc["PPS for s"], 0.041, 0.0005)
    check("fixed RMSE at s0=1, n=50 min (0.054)", r50.drop("PPS for s").min(), 0.054, 0.0005)
    check("fixed RMSE at s0=1, n=50 max (0.099)", r50.drop("PPS for s").max(), 0.099, 0.0005)
    q15 = sf[(sf.true_s == 1.5) & (sf.n == 50) & (sf.schedule == "PPS for s")].iloc[0]
    check("PPS for s median at s0=1.5, n=50 (1.76)", q15.median_s_hat, 1.76, 0.005)
    check("PPS for s bootstrap coverage at s0=1.5, n=50 (72.7)", 100 * q15.boot_coverage, 72.7, 0.05)
    f200 = sf[(sf.true_s == 1.5) & (sf.n == 200) & (sf.schedule != "PPS for s")]
    check("fixed medians at s0=1.5, n=200 min (1.63)", f200.median_s_hat.min(), 1.63, 0.005)
    check("fixed medians at s0=1.5, n=200 max (1.67)", f200.median_s_hat.max(), 1.67, 0.005)
    check("fixed set widths at s0=1.5, n=200 min (0.46)", f200.boot_median_interval_span.min(), 0.46, 0.005)
    check("fixed set widths at s0=1.5, n=200 max (0.58)", f200.boot_median_interval_span.max(), 0.58, 0.005)
    c200 = sf[(sf.true_s == 1.0) & (sf.n == 200) & (sf.schedule != "PPS for s")].set_index("schedule").boot_coverage * 100
    check("coverage at s0=1, n=200, shifted (88.3)", c200.loc["shifted"], 88.3, 0.05)
    check("coverage at s0=1, n=200, all fixed below 95", float((c200 < 95).all()), 1, 0)
    qt = sf[sf.schedule.isin(["quarter-early", "quarter-late"])].median_readout_rate_deg_h
    check("quarter-turn readout rates max (-7.0)", qt.max(), -7.0, 0.05)
    check("quarter-turn readout rates min (-10.0)", qt.min(), -10.0, 0.05)

    # tolerance-robust middle visits (Supplementary Note 11)
    rb = pd.read_csv(R / "ladder-robust.csv", dtype={"acquisition": str})
    tam = ta.set_index(["acquisition", "origin", "n", "rule"]).middle_frame
    mm = rb[rb.rule == "max-min over tolerances"]
    same = [tam.loc[(r.acquisition, r.origin, r.n, "history, tolerance-aware")] == r.middle_frame for r in mm.itertuples()]
    check("max-min equals tolerance-aware plan (24 of 24)", float(sum(same)), 24, 0)
    mg = rb[rb.rule == "overlap margin"]
    check("margin rule chooses the late quarter turn (22 of 24)", float((mg.middle_frame == 54).sum()), 22, 0)
    lad_h = lad[lad.tolerance == "historical"].set_index(["acquisition", "origin", "n", "rule"]).kept_excl_both
    gaps_ = {}
    for r in mg.itertuples():
        best = max(lad_h.loc[(r.acquisition, r.origin, r.n, "quarter-early")], lad_h.loc[(r.acquisition, r.origin, r.n, "quarter-late")])
        gaps_.setdefault((r.origin, r.n), []).append(100 * (r.kept_excl_both - best))
    check("margin vs better quarter turn, origin 6, n=50 (0.0)", float(np.median(gaps_[6, 50])), 0.0, 0.05)
    check("margin vs better quarter turn, origin 0, n=50 (0.0)", float(np.median(gaps_[0, 50])), 0.0, 0.05)
    check("margin vs better quarter turn, origin 6, n=100 (-1.4)", float(np.median(gaps_[6, 100])), -1.4, 0.05)
    check("margin worst deficit (53.0)", -min(min(v) for v in gaps_.values()), 53.0, 0.05)
    for n, quoted_m, quoted_t in ((50, 42.2, 25.4), (100, 94.0, 82.7)):
        check(f"margin median from mitosis n={n}", 100 * mg[(mg.origin == 0) & (mg.n == n)].kept_excl_both.median(), quoted_m, 0.05)
        t_ = ta[(ta.origin == 0) & (ta.n == n) & (ta.rule == "history, tolerance-aware")]
        check(f"tolerance-aware median from mitosis n={n}", 100 * t_.kept_excl_both.median(), quoted_t, 0.05)

    print("all checks passed" if not failures else f"{len(failures)} check(s) failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
