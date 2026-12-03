"""Equal spacing, weight-blind optima and information-weighted PPS across six validation settings.

    python pilot-light/rule_comparison.py

A weight-blind (unweighted) design criterion scores a schedule only by the phases of its
visits, so it cannot distinguish schedules related by time reversal or translation, nor tell
an informative collection from an uninformative one. In every setting below the weight-blind
optimum therefore comes with tied twins that the criterion scores identically. This script
collects, from the result tables of the individual analyses, the success of equal spacing, of
every tied weight-blind optimum and of information-weighted PPS:

  RPE1 live imaging   nine acquisitions, n = 50, rivals +-60 deg/h, historical tolerance; median
                      (and minimum) over acquisitions of keeping the reference while excluding both
                      rivals (pilot-light/results/ladder-rules.csv)
  RPE1 palbociclib    73 treated tracks, n = 24, bootstrap-calibrated profile-likelihood sets
                      (drug-robustness/results/plr-bootstrap.csv; designs from power-curves.csv, window-twins.csv)
  Mouse SCN Drop-seq  three collections, n = 200 neurons, four rival rhythms, declared tolerance
                      (seq-circadian/results/design-replays.csv.gz)
  RPE1 scEU-seq       cycle-matched emulation, expression plane, 0.5-6.5 h, n = 50, declared tolerance
                      (seq-rpe1/results/replays.csv)
  RPE1-calibrated     continuous rate domain, n = 50; 100 minus the percentage of errors >= 30 deg/h
                      (design-benchmark-v2/results/confirm-config-b-performance.csv)
  Four-visit OU       relaxation 1.6 (planned at 0.9), n = 1,600; 100 minus the percentage of errors
                      >= pi/2 (design-benchmark-v2/results/confirm-performance.csv)

Output: pilot-light/results/rule-comparison.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RESULTS = HERE / "results"


def main():
    rows = []

    def add(setting, family, rule, schedule, success, detail=""):
        rows.append(dict(setting=setting, family=family, rule=rule, schedule=schedule,
                         success_percent=round(100 * success, 2), detail=detail))

    # 1 RPE1 live imaging, nine acquisitions
    lad = pd.read_csv(RESULTS / "ladder-rules.csv", dtype={"acquisition": str})
    lad = lad[(lad.origin == 6) & (lad.n == 50) & (lad.tolerance == "historical")]
    s = "RPE1 live imaging (9 acquisitions, n = 50)"
    for rule, family, label, sched in (("equal", "equal", "Equal spacing", "0, 3, 6 h"),
                                       ("shifted", "weight-blind, continuous band", "Unweighted window (continuous domain)", "0, 2.58, 6 h"),
                                       ("quarter-early", "weight-blind twin", "Quarter turn, early", "0, 1.5, 6 h"),
                                       ("quarter-late", "weight-blind twin", "Quarter turn, late", "0, 4.5, 6 h"),
                                       ("dense pilot", "PPS", "PPS, dense 20% pilot", "pilot-planned"),
                                       ("historical", "PPS", "PPS, other acquisitions only", "planned from history"),
                                       ("snapshot pilot", "PPS", "PPS, 60 fixed pilot cells", "planned from snapshots")):
        v = lad[lad.rule == rule].kept_excl_both
        add(s, family, label, sched, v.median(), f"minimum over acquisitions {100 * v.min():.1f}%")
    ta = pd.read_csv(RESULTS / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    v = ta[(ta.origin == 6) & (ta.n == 50) & (ta.rule == "history, tolerance-aware")].kept_excl_both
    add(s, "PPS", "PPS, other acquisitions only, tolerance-aware", "planned from history", v.median(),
        f"minimum over acquisitions {100 * v.min():.1f}%")

    # 2 RPE1 palbociclib
    pc = pd.read_csv(PAPER / "drug-robustness" / "results" / "power-curves.csv")
    pc = pc[(pc.n == 24) & (pc.arc_method == "angle (studentized bootstrap)")]
    tw = pd.read_csv(PAPER / "drug-robustness" / "results" / "window-twins.csv")
    tw = tw[(tw.n == 24) & (tw.arc_method == "angle (studentized bootstrap)")]
    s = "RPE1 palbociclib (73 tracks, n = 24)"

    def hours(frames):
        return ", ".join(f"{int(f) / 12:.2f}".rstrip("0").rstrip(".") for f in frames.split()) + " h"

    plr = pd.read_csv(PAPER / "drug-robustness" / "results" / "plr-bootstrap.csv")
    plr = plr[plr.n == 24].set_index("design")     # primary inference: bootstrap-calibrated profile likelihood
    for design, family, label in (("Equal", "equal", "Equal spacing"),
                                  ("Shifted", "transfer", "Shifted (untreated plan)"),
                                  ("Quarter turn, early", "weight-blind twin", "Quarter turn, early"),
                                  ("Quarter turn, late", "weight-blind twin", "Quarter turn, late"),
                                  ("PPS, untreated weights", "transfer", "PPS, untreated weights"),
                                  ("PPS, treated weights", "PPS", "PPS, treated weights")):
        r = pc[pc.design == design].iloc[0]
        p = plr.loc[design]
        add(s, family, label, hours(r.frames), p.both_excluded,
            f"retention {100 * p.kept:.1f}%; bootstrap arcs {100 * r.both_excluded:.1f}%")
    for design, label in (("Unweighted window", "Unweighted window (band optimum)"),
                          ("Unweighted window, tied twin", "Unweighted window, tied twin"),
                          ("Unweighted window, mirrored", "Unweighted window, mirrored twin")):
        r = tw[tw.design == design].iloc[0]
        p = plr.loc[design]
        add(s, "weight-blind twin", label, hours(r.frames), p.both_excluded,
            f"unweighted score {r.unweighted_band_score:.4f}; Psi(60)/cell {r.psi60_per_cell:.3f}")

    # 3 mouse SCN Drop-seq
    d = pd.read_csv(PAPER / "seq-circadian" / "results" / "design-replays.csv.gz")
    d = d[(d.signal == "mean") & (d.tolerance == "declared") & (d.n == 200) & (d.K == 3)]
    s = "Mouse SCN Drop-seq (3 collections, n = 200)"
    equi = d[d.schedule.apply(lambda x: len(set(pd.Series([int(v) for v in x.split("-")]).diff().dropna())) == 1)]
    best_equi = equi.sort_values("observed excl all", ascending=False).iloc[0]
    add(s, "equal", "Best equispaced triple", "CT" + best_equi.schedule, best_equi["observed excl all"],
        f"{len(equi)} equispaced triples; median {100 * equi['observed excl all'].median():.1f}%")
    for sched, family, label in (("14-22-58", "weight-blind twin", "Weight-blind optimum"),
                                 ("14-50-58", "weight-blind twin", "Weight-blind optimum, mirrored twin"),
                                 ("14-18-54", "PPS", "PPS, information-weighted")):
        r = d[d.schedule == sched].iloc[0]
        add(s, family, label, "CT" + sched, r["observed excl all"], f"Psi_min per cell {r.psi_min_per_cell:.4f}")

    # 4 RPE1 scEU-seq cycle-matched emulation
    q = pd.read_csv(PAPER / "seq-rpe1" / "results" / "replays.csv")
    q = q[(q.mapping == "era") & (q["pool"] == "all") & (q.window == "W1") & (q.plane == "expression") & (q.n == 50)
          & (q.tolerance == "declared")]
    s = "RPE1 scEU-seq emulation (n = 50)"
    for sched, family, label in (("equal", "equal", "Equal spacing"),
                                 ("shifted", "weight-blind, continuous band", "Unweighted window (continuous domain)"),
                                 ("window-early", "weight-blind twin", "Quarter turn, early"),
                                 ("window-late", "weight-blind twin", "Quarter turn, late"),
                                 ("planned", "PPS", "PPS, pilot-planned")):
        r = q[q.schedule == sched].iloc[0]
        add(s, family, label, f"middle {r.middle_frame / 12:.2f} h", r.obs_kept_excl_both_rate)

    # 5 RPE1-calibrated continuous rate domain
    b = pd.read_csv(PAPER / "design-benchmark-v2" / "results" / "confirm-config-b-performance.csv")
    b = b[b.cells_per_visit == 50]
    s = "RPE1-calibrated continuous domain (n = 50)"
    for rule, family, label in (("Equal visits", "equal", "Equal spacing"),
                                ("Unweighted window", "weight-blind twin", "Unweighted window"),
                                ("Unweighted window mirror", "weight-blind twin", "Unweighted window, mirrored twin"),
                                ("PowerCHORD", "weight-blind twin", "PowerCHORD"),
                                ("PowerCHORD mirror", "weight-blind twin", "PowerCHORD, mirrored twin"),
                                ("Saunders geometric", "weight-blind, geometric", "Geometric spacing"),
                                ("Targeted PPS", "PPS", "PPS, targeted"),
                                ("PPS-risk (MSE, ZZ)", "PPS", "PPS-risk (MSE)")):
        r = b[b.rule == rule].iloc[0]
        add(s, family, label, f"middle {r.middle_time_h:.2f} h", 1 - r.large_error_rate, f"MSE {r.mse_deg2_h2:.3g}")

    # 6 four-visit OU benchmark at fast relaxation
    c = pd.read_csv(PAPER / "design-benchmark-v2" / "results" / "confirm-performance.csv")
    c = c[(c.damping == 1.6) & (c.cells_per_visit == 1600)]
    s = "Four-visit benchmark (relaxation 1.6, n = 1,600)"
    for rule, family, label in (("Equal visits", "equal", "Equal spacing"),
                                ("Classical window", "weight-blind twin", "Unweighted window"),
                                ("Classical mirror", "weight-blind twin", "Unweighted window, mirrored twin"),
                                ("PowerCHORD", "weight-blind, chronobiology", "PowerCHORD"),
                                ("Saunders geometric", "weight-blind, geometric", "Geometric spacing"),
                                ("Equal-6", "equal", "Six equal visits, same cells"),
                                ("PPS-risk (LE) + allocation", "PPS", "PPS-risk with allocation"),
                                ("Robust PPS-risk (MSE, ZZ)", "PPS", "Robust PPS-risk (MSE)")):
        r = c[c.rule == rule].iloc[0]
        add(s, family, label, r.schedule, 1 - r.large_error_rate, f"MSE {r.mse:.3g}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "rule-comparison.csv", index=False)
    summary = []
    for setting, g in out.groupby("setting", sort=False):
        twins = g[g.family == "weight-blind twin"].success_percent
        summary.append(dict(setting=setting, equal=g[g.family == "equal"].success_percent.iloc[0],
                            weight_blind_best=twins.max(), weight_blind_worst=twins.min(),
                            pps_best=g[g.family == "PPS"].success_percent.max(),
                            pps_worst=g[g.family == "PPS"].success_percent.min()))
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
