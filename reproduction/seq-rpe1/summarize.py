"""Step 6. Key numbers (results/key-numbers.md) and LaTeX tables (tables/si-table-*.tex).

    python -I summarize.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import seqcommon as sc  # noqa: E402

PLANE_NAME = {"live FUCCI": "Live FUCCI (imaged tracks)", "seq-FUCCI": "FUCCI of sequenced cells",
              "expression": "Expression plane"}
SCHEDULE_NAME = {"equal": "Equal (0, 3, 6\\,h)", "shifted": "Shifted (0, 2\\,h\\,35, 6\\,h)",
                 "window-early": "Quarter turn (0, 1.5, 6\\,h)", "window-late": "Quarter turn (0, 4.5, 6\\,h)",
                 "planned": "Planned from pilot"}
WINDOW_NAME = {"W1": "0.5--6.5\\,h", "W2": "6.5--12.5\\,h"}


def read(name):
    return pd.read_csv(sc.RESULTS / name)


def fmt_n(v, latex=True):
    if not np.isfinite(v) or v > 12800:
        return "never"
    if v <= 25:
        return "$\\le$25" if latex else "<=25"
    return f"{v:.0f}"


def info_ratio(profiles, window, plane="expression", ref="live FUCCI"):
    p = profiles[(profiles.part == "gold") & (profiles.window == window)]
    a = p[p.plane == plane].sort_values("frame")["info"].to_numpy()
    b = p[p.plane == ref].sort_values("frame")["info"].to_numpy()
    return float(np.median(a / b)), float(np.median(a) / np.median(b))


def main():
    qc = read("qc-summary.csv")
    checks = read("cycle-coordinate-checks.csv").set_index("quantity")["value"]
    agree = read("plane-agreement.csv")
    fits = read("plane-fits.csv").set_index("fit")
    shares = read("plane-variance-shares.csv").set_index("grouping")
    curve = read("plane-angle-by-position.csv")
    summary = read("avatar-summary.csv")
    profiles = read("avatar-profiles.csv")
    needs = read("cells-needed.csv")
    pred = read("predictions.csv")
    rep = read("replays.csv")

    L = ["# Key numbers: RPE1 sequencing (GSE128365) and live-imaged cycles", ""]
    allrow = qc[qc.grouping == "all"].iloc[0]
    L.append(f"- Cells {int(allrow.cells)}; median total UMI {allrow.median_umi:.0f}; median detected genes "
             f"{allrow.median_genes:.0f}; pulse-labeled plates {int(qc[(qc.grouping == 'condition') & qc.value.str.startswith('Pulse')].cells.sum())}, "
             f"chase plates {int(qc[(qc.grouping == 'condition') & qc.value.str.startswith('Chase')].cells.sum())}.")
    L.append(f"- G1/S landmark at published position {checks['G1/S landmark (published position)']:.0f}; share of cells "
             f"before it: pulse plates {checks['sequenced, pulse plates: share before the landmark']:.3f}, chase plates "
             f"{checks['sequenced, chase plates: share before the landmark']:.3f}; balanced growth with the live-imaged "
             f"durations predicts {checks['balanced growth: predicted share before the landmark']:.3f}.")
    L.append(f"- Steady-state cycle fraction at the landmark {checks['era fraction at the landmark']:.3f}; live median "
             f"G1/cycle {checks['live: median G1/cycle']:.3f} (median G1 {checks['live: median G1 (h)']:.2f} h, cycle "
             f"{checks['live: median cycle (h)']:.2f} h, doubling time {checks['live: doubling time ln2/lambda (h)']:.2f} h).")
    m = fits.loc["main"]
    L.append(f"- Plane: PC1 {m.pc1_share:.3f}, PC2 {m.pc2_share:.3f} of standardized variance; mean S loading at "
             f"{m.s_loading_angle_deg:.1f} deg, mean G2/M loading at {m.g2m_loading_angle_deg:.1f} deg.")
    for variant in ("main", "split-sample (held out)", "without 120 and 180 min pulses", "pulse-labeled plates only",
                    "genes centred within plate"):
        for coord in ("published position", "steady-state age fraction"):
            r = agree[(agree.variant == variant) & (agree.coordinate == coord)].iloc[0]
            L.append(f"- Agreement, {variant}, {coord}: Fisher-Lee r {r.circular_correlation:.3f} "
                     f"[{r.circular_correlation_low:.3f}, {r.circular_correlation_high:.3f}], R {r.resultant:.3f} "
                     f"[{r.resultant_low:.3f}, {r.resultant_high:.3f}], median |dev| {r.median_abs_dev_deg:.1f} deg "
                     f"[{r.median_abs_dev_low:.1f}, {r.median_abs_dev_high:.1f}] (n = {int(r.cells)}).")
    per_plate = agree[agree.variant.str.startswith("per plate")]
    L.append(f"- Per-plate R (steady-state fraction): {per_plate.resultant.min():.3f}-{per_plate.resultant.max():.3f}, "
             f"median {per_plate.resultant.median():.3f}.")
    wind = curve[curve.plane == "main"].mean_angle_unwrapped_deg
    L.append(f"- Winding of the binned mean angle over the cycle: {wind.iloc[-1] - wind.iloc[0]:.0f} deg.")
    for g in ("position (30 bins)", "labeling condition", "plate"):
        s = shares.loc[g]
        L.append(f"- Share of expression-plane spread between groups, {g}: {s.eta_squared_expression_plane:.3f}"
                 f" (within position bins {s.eta_squared_within_position:.3f}).")
    gold = summary[summary.part == "gold"]
    for (mapping, pool), part in gold.groupby(["mapping", "pool"], sort=False):
        for _, r in part.iterrows():
            L.append(f"- Dense ({mapping}, {pool}) {r.window} {r.plane}: rate {r.rate_deg_h:.2f} deg/h; |axis - progression| "
                     f"{r.axis_progression_deg:.1f} deg; per-cell information median {r.info_median:.3g} (min {r.info_min:.3g}); "
                     f"eigengap/trace median {r.gap_median:.2f}; matching error {r.match_error_median:.4f}.")
    for w in ("W1", "W2"):
        a, b = info_ratio(profiles, w)
        L.append(f"- {w}: information per sequenced cell (expression) / per imaged cell (live FUCCI): median of frame-wise "
                 f"ratios {a:.2f}; ratio of medians {b:.2f}.")
        a, b = info_ratio(profiles, w, plane="seq-FUCCI")
        L.append(f"- {w}: index-sort FUCCI / live FUCCI information: median ratio {a:.2f}; ratio of medians {b:.2f}.")
    main_need = needs[(needs.mapping == "era") & (needs["pool"] == "all")]
    for _, r in main_need.iterrows():
        L.append(f"- Cells for 80% ({r.window}, {r.plane}, {r.schedule}, middle frame {r.middle_frame_at_400} at n=400): "
                 f"Wald {fmt_n(r.n80_wald, False)}; with declared tolerance {r.declared_tolerance_deg:.1f} deg "
                 f"{fmt_n(r.n80_wald_declared_tolerance, False)}; overlap threshold {r.overlap_threshold_deg:.2f} deg; "
                 f"Neyman-Pearson {r.n80_np:.1f}.")
    sens_need = needs[~((needs.mapping == "era") & (needs["pool"] == "all")) & (needs.plane == "expression")]
    for _, r in sens_need.iterrows():
        L.append(f"- Sensitivity ({r.mapping}, {r['pool']}) cells for 80% {r.window} expression {r.schedule}: Wald "
                 f"{fmt_n(r.n80_wald, False)}; declared tolerance {fmt_n(r.n80_wald_declared_tolerance, False)}.")
    for _, r in rep.iterrows():
        p = pred[(pred.mapping == r.mapping) & (pred["pool"] == r["pool"]) & (pred.window == r.window) &
                 (pred.plane == r.plane) & (pred.schedule == r.schedule) & (pred.n == r.n) &
                 (pred.tolerance == r.tolerance) & (pred.middle_frame == r.middle_frame)]
        pv = float(p.pred_kept_excl_both.iloc[0]) if len(p) else np.nan
        L.append(f"- Replay ({r.mapping}, {r['pool']}) {r.window} {r.plane} {r.schedule} (middle {r.middle_frame}) n={r.n} "
                 f"tol={r.tolerance}: kept {r.obs_kept_rate:.3f}; kept & both excluded {r.obs_kept_excl_both_rate:.3f} "
                 f"[{r.obs_kept_excl_both_low:.3f}, {r.obs_kept_excl_both_high:.3f}] (predicted {pv:.3f}); alias errors "
                 f"{r.alias_error_rate:.3f}; matching error p95 by visit {r.match_error_p95_v1:.4f}/"
                 f"{r.match_error_p95_v2:.4f}/{r.match_error_p95_v3:.4f}.")
    # agreement of predictions with replays where the replays are faithful (n <= 200)
    pairs = []
    for _, r in rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.n <= 200)].iterrows():
        p = pred[(pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == r.window) & (pred.plane == r.plane) &
                 (pred.schedule == r.schedule) & (pred.n == r.n) & (pred.tolerance == r.tolerance) &
                 (pred.middle_frame == r.middle_frame)]
        if len(p) and r.schedule not in ("equal", "shifted"):
            pairs.append((r.window, r.plane, r.tolerance, float(p.pred_kept_excl_both.iloc[0]), r.obs_kept_excl_both_rate))
    pairs = pd.DataFrame(pairs, columns=["window", "plane", "tolerance", "pred", "obs"])
    for (plane, tol), part in pairs.groupby(["plane", "tolerance"]):
        diff = part.obs - part.pred
        L.append(f"- Prediction vs replay ({plane}, tolerance {tol}; {len(part)} settings, n <= 200, quarter-turn and planned "
                 f"schedules): mean |obs - pred| {np.mean(np.abs(diff)):.3f}, max {np.max(np.abs(diff)):.3f}, "
                 f"mean obs - pred {np.mean(diff):+.3f}.")
    zero = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == "W1") & (rep.tolerance == "none") &
               (rep.n <= 200)]
    for plane, schedule in (("expression", "window-early"), ("expression", "window-late"), ("live FUCCI", "planned")):
        part = zero[(zero.plane == plane) & (zero.schedule == schedule)].sort_values("n")
        L.append(f"- Zero tolerance, W1 {plane} {schedule}: truth kept " +
                 ", ".join(f"{k:.2f} (n={n})" for k, n in zip(part.obs_kept_rate, part.n)) + ".")
    (sc.RESULTS / "key-numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- LaTeX tables
    tables = {}
    T = ["% Generated by seq-rpe1/summarize.py. Do not edit."]
    T += [r"\begin{table}[H]", r"\centering\small",
          r"\caption{Agreement of the transcriptome-only plane with the FUCCI order of 5,422 sequenced RPE1 cells "
          r"(95\% bootstrap intervals). $r$, Fisher--Lee circular correlation; $R$, mean resultant length of the angle "
          r"difference after the best common rotation; MAD, median absolute deviation about that rotation.}",
          r"\label{tab:seq-plane}",
          r"\begin{tabular}{llrrr}\toprule",
          r"Plane fit & Cycle coordinate & $r$ & $R$ & MAD (deg)\\\midrule"]
    for variant, label in (("main", "All cells"), ("split-sample (held out)", "Held-out half"),
                           ("without 120 and 180 min pulses", "Without 2--3\\,h pulses"),
                           ("pulse-labeled plates only", "Pulse plates only"),
                           ("genes centred within plate", "Centred within plate")):
        for coord, clabel in (("published position", "FUCCI order"), ("steady-state age fraction", "Steady-state fraction")):
            r = agree[(agree.variant == variant) & (agree.coordinate == coord)].iloc[0]
            T.append(f"{label} & {clabel} & {r.circular_correlation:.2f} [{r.circular_correlation_low:.2f}, "
                     f"{r.circular_correlation_high:.2f}] & {r.resultant:.2f} [{r.resultant_low:.2f}, {r.resultant_high:.2f}]"
                     f" & {r.median_abs_dev_deg:.0f} [{r.median_abs_dev_low:.0f}, {r.median_abs_dev_high:.0f}]\\\\")
    T += [r"\bottomrule\end{tabular}", r"\end{table}", ""]

    tables["plane"] = T
    T = ["% Generated by seq-rpe1/summarize.py. Do not edit."]
    T += [r"\begin{table}[H]", r"\centering\small",
          r"\caption{Dense cohorts of live-imaged tracks (gold-standard part, synchronized at division) and of their "
          r"sequenced avatars. Rate: axial circular regression over the window (degrees per hour); alignment: median "
          r"absolute difference between the covariance axis and the direction of mean progression; information: median "
          r"over the window of the per-cell angular information (sandwich form); $\rho$: median eigengap/trace.}",
          r"\label{tab:seq-geometry}",
          r"\begin{tabular}{lllrrrr}\toprule",
          r"Window & Mapping & Plane & Rate (deg/h) & Alignment (deg) & Information & $\rho$\\\midrule"]
    short = {"live FUCCI": "Live FUCCI", "seq-FUCCI": "Index-sort FUCCI", "expression": "Expression"}
    for w in ("W1", "W2"):
        for (mapping, pool), mlabel in ((("era", "all"), "Steady state"), (("era", "pulse"), "Pulse plates"),
                                        (("published", "all"), "Published order"), (("landmark", "all"), "G1/S landmark")):
            for plane in ("live FUCCI", "seq-FUCCI", "expression"):
                if plane == "live FUCCI" and (mapping, pool) != ("era", "all"):
                    continue
                r = gold[(gold.mapping == mapping) & (gold["pool"] == pool) & (gold.window == w) & (gold.plane == plane)].iloc[0]
                T.append(f"{WINDOW_NAME[w]} & {mlabel if plane != 'live FUCCI' else '--'} & {short[plane]} & "
                         f"{r.rate_deg_h:.1f} & {r.axis_progression_deg:.0f} & {r.info_median:.2f} & "
                         f"{r.gap_median:.2f}\\\\".replace("& -", "& $-$"))
        if w == "W1":
            T.append(r"\addlinespace")
    T += [r"\bottomrule\end{tabular}", r"\end{table}", ""]

    tables["geometry"] = T
    T = ["% Generated by seq-rpe1/summarize.py. Do not edit."]
    T += [r"\begin{table}[H]", r"\centering\small",
          r"\caption{Cells per collection for an 80\% chance that the Bonferroni Wald sets keep the gold-standard rate and "
          r"exclude both rivals ($\pm60$ degrees per hour), from the Gaussian law of snapshot moments of the pilot cohort "
          r"(steady-state mapping, all sequenced cells; 4,000 Monte Carlo draws, interpolated in $\log n$). Never: below "
          r"80\% at 12,800 cells (equal spacing is an exact alias). Wald: arcs as in the analysis; Tol.: arcs widened by "
          r"the tolerance the pilot declares for the schedule. The planned middle visit is chosen for each $n$.}",
          r"\label{tab:seq-cells}",
          r"\begin{tabular}{llrrrrr}\toprule",
          r"Window & Schedule & \multicolumn{2}{c}{Live FUCCI} & \multicolumn{2}{c}{Expression plane} & FUCCI, seq.\\",
          r" & & Wald & Tol. & Wald & Tol. & Wald\\\midrule"]
    for w in ("W1", "W2"):
        for schedule in ("equal", "shifted", "window-early", "window-late", "planned"):
            vals = []
            for plane in ("live FUCCI", "expression"):
                r = main_need[(main_need.window == w) & (main_need.plane == plane) & (main_need.schedule == schedule)].iloc[0]
                vals += [fmt_n(r.n80_wald), fmt_n(r.n80_wald_declared_tolerance)]
            r = main_need[(main_need.window == w) & (main_need.plane == "seq-FUCCI") & (main_need.schedule == schedule)].iloc[0]
            vals.append(fmt_n(r.n80_wald))
            T.append(f"{WINDOW_NAME[w]} & {SCHEDULE_NAME[schedule]} & " + " & ".join(vals) + r"\\")
        if w == "W1":
            T.append(r"\addlinespace")
    T += [r"\bottomrule\end{tabular}", r"\end{table}", ""]

    tables["cells"] = T
    T = ["% Generated by seq-rpe1/summarize.py. Do not edit."]
    T += [r"\begin{table}[H]", r"\centering\small",
          r"\caption{Destructive collections 0.5--6.5\,h after division: percentage of 2,000 replays per entry in "
          r"which the set kept the gold-standard rate and excluded both rivals, with arcs widened by the "
          r"pilot-declared tolerance (no sequenced cell or track used twice within a replay; 95\% Wilson intervals "
          r"within $\pm$2.2 points). The planned middle visit was chosen separately for each plane and $n$. Pred.: "
          r"Gaussian law of the pilot cohort, expression plane. Error: 95th percentile of the difference in cycle "
          r"fraction between a drawn track and its avatar at the first collection.}",
          r"\label{tab:seq-replays}",
          r"\begin{tabular}{lrrrrrr}\toprule",
          r"Schedule & $n$ & Expression & Pred. & FUCCI, seq. & Live FUCCI & Error\\\midrule"]
    sel = rep[(rep.mapping == "era") & (rep["pool"] == "all") & (rep.window == "W1") & (rep.tolerance == "declared")]
    for schedule in ("equal", "shifted", "window-early", "window-late", "planned"):
        for n in (50, 100, 200):
            got = {plane: sel[(sel.schedule == schedule) & (sel.n == n) & (sel.plane == plane)].iloc[0]
                   for plane in ("expression", "seq-FUCCI", "live FUCCI")}
            r = got["expression"]
            p = pred[(pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == "W1") & (pred.plane == "expression")
                     & (pred.schedule == schedule) & (pred.n == n) & (pred.tolerance == "declared") &
                     (pred.middle_frame == r.middle_frame)]
            pv = 100 * float(p.pred_kept_excl_both.iloc[0]) if len(p) else np.nan
            T.append(f"{SCHEDULE_NAME[schedule] if n == 50 else ''} & {n} & {100 * r.obs_kept_excl_both_rate:.1f} & "
                     f"{pv:.1f} & {100 * got['seq-FUCCI'].obs_kept_excl_both_rate:.1f} & "
                     f"{100 * got['live FUCCI'].obs_kept_excl_both_rate:.1f} & {r.match_error_p95_v1:.4f}\\\\")
    T += [r"\bottomrule\end{tabular}", r"\end{table}", ""]
    tables["replays"] = T
    folder = sc.HERE / "tables"
    folder.mkdir(exist_ok=True)
    for name, rows in tables.items():
        (folder / f"si-table-{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
