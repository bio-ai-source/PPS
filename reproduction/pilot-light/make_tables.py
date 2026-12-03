"""LaTeX tables for Supplementary Note 11, written from the result CSVs (pilot-light/tables/*.tex).

    python pilot-light/make_tables.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = HERE / "tables"
R = HERE / "results"
DRUG = PAPER / "drug-robustness" / "results"
BENCH = PAPER / "design-benchmark-v2" / "results"


def pct(x, digits=1):
    value = 100 * x
    return f"{value:.{digits}f}"


def signed(x, digits=1):
    return f"${x:+.{digits}f}$"


def write(name, body):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(body, encoding="utf-8")


def ladder():
    lad = pd.read_csv(R / "ladder-rules.csv", dtype={"acquisition": str})
    rules = [("dense pilot", "Dense 20\\% pilot", "72--354 tracks, 6\\,h"),
             ("historical", "Other eight acquisitions", "none"),
             ("snapshot pilot", "Four fixed snapshots", "60 cells"),
             ("prior only", "Rate domain only", "none"),
             ("quarter-early", "Quarter turn, early (0, 1.5, 6\\,h)", "none"),
             ("quarter-late", "Quarter turn, late (0, 4.5, 6\\,h)", "none"),
             ("shifted", "Shifted (0, 2\\,h\\,35\\,min, 6\\,h)", "none"),
             ("equal", "Equal (0, 3, 6\\,h)", "none")]
    lines = []
    for rule, label, cost in rules:
        row = [label, cost]
        for origin, tol, with_kept in ((6, "none", False), (6, "historical", True), (6, "generic 10 deg", True),
                                       (0, "historical", True)):
            v = lad[(lad.origin == origin) & (lad.n == 50) & (lad.tolerance == tol) & (lad.rule == rule)]
            row.append(f"{pct(v.kept_excl_both.median())} [{pct(v.kept_excl_both.min(), 0)}--{pct(v.kept_excl_both.max(), 0)}]")
            if with_kept:
                row.append(pct(v.kept.median()))
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{llrrrrrrr}\toprule" "\n"
            r" & & \multicolumn{5}{c}{Window from 30\,min after mitosis} & \multicolumn{2}{c}{From mitosis}\\" "\n"
            r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}" "\n"
            r" & & None & \multicolumn{2}{c}{Historical} & \multicolumn{2}{c}{Generic $10\degrees$} & \multicolumn{2}{c}{Historical}\\" "\n"
            r"\cmidrule(lr){3-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
            r"Planning input & Target cells used & Both excl. & Both excl. & Kept & Both excl. & Kept & Both excl. & Kept\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("ladder.tex", body)


def tolerance_aware():
    ta = pd.read_csv(R / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    lad = pd.read_csv(R / "ladder-rules.csv", dtype={"acquisition": str})
    lines = []
    for origin, label in ((6, "30 min after mitosis"), (0, "Mitosis")):
        for n in (50, 100):
            for rule, tol, base_label in (("history, tolerance-aware", "historical", "historical"),
                                          ("dense pilot, tolerance-aware", "dense pilot", "dense pilot")):
                x = ta[(ta.origin == origin) & (ta.n == n) & (ta.rule == rule)]
                if x.empty:
                    continue
                ref = lad[(lad.origin == origin) & (lad.n == n) & (lad.tolerance == tol)]
                row = [label, str(n), rule.replace(", tolerance-aware", ""), f"{len(x)}",
                       f"{pct(x.kept_excl_both.median())} [{pct(x.kept_excl_both.min(), 0)}--{pct(x.kept_excl_both.max(), 0)}]",
                       pct(x.kept.median())]
                for base in ("historical" if rule.startswith("history") else "dense pilot", "quarter-early", "quarter-late"):
                    v = ref[ref.rule == base].set_index("acquisition").kept_excl_both.reindex(x.acquisition)
                    row.append(f"{pct(np.median(v))}")
                lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{llllrrrrr}\toprule" "\n"
            r" & & & & \multicolumn{2}{c}{Tolerance-aware plan} & \multicolumn{3}{c}{Same tolerance: both excl.}\\" "\n"
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}" "\n"
            r"Window start & Cells & Planning source & Acq. & Both excl. & Kept & Plan without tol. & Quarter, early & Quarter, late\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("tolerance-aware.tex", body)


def history_forecasts():
    h = pd.read_csv(R / "ladder-historical-predictions.csv", dtype={"acquisition": str})
    pub = pd.read_csv(PAPER / "rpe1-destructive" / "results" / "prospective-predictions.csv", dtype={"acquisition": str})
    lines = []
    names = {"kept": "Reference kept", "kept_excl_up": "Kept, $+60$ excluded", "kept_excl_lo": "Kept, $-60$ excluded",
             "kept_excl_both": "Kept, both excluded"}
    for n in (50, 100):
        for event, label in names.items():
            hs = h[(h.n == n) & (h.schedule.isin(["shifted", "quarter-early", "quarter-late", "historical plan"]))]
            ps = pub[(pub.n == n) & (pub.schedule != "equal")]
            row = [str(n), label]
            for pred, obs in ((hs[f"pred_{event}"], hs[f"obs_{event}"]), (ps[f"pred_{event}"], ps[f"obs_{event}_rate"])):
                slope = np.polyfit(pred, obs, 1)[0]
                mae = 100 * np.mean(np.abs(pred - obs))
                rho = pd.Series(pred.to_numpy()).corr(pd.Series(obs.to_numpy()), method="spearman")
                row += [f"{slope:.2f}", f"{mae:.1f}", f"{rho:.2f}"]
            lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{llrrrrrr}\toprule" "\n"
            r" & & \multicolumn{3}{c}{Other acquisitions only} & \multicolumn{3}{c}{Dense 20\% target pilot}\\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
            r"Cells & Event & Slope & MAE & Spearman & Slope & MAE & Spearman\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("history-forecasts.tex", body)


def conformal():
    c = pd.read_csv(R / "conformal-intervals.csv")
    c = c[c.predictor == "pilot-bootstrap mean"]
    names = {"kept": "Reference kept", "kept_excl_up": "Kept, $+60$ excluded", "kept_excl_lo": "Kept, $-60$ excluded",
             "kept_excl_both": "Kept, both excluded"}
    lines = []
    for subset, label in (("n=50, schedules other than equal", "50 (72 combinations)"),
                          ("n=100, all schedules", "100 (30 combinations)")):
        for event, name in names.items():
            r = c[(c.subset == subset) & (c.event == event)].iloc[0]
            lines.append(" & ".join([label if event == "kept" else "", name, f"{100 * r.mean_abs_error:.1f}",
                                     pct(r.bootstrap_interval_coverage), pct(r.bootstrap_interval_mean_width),
                                     pct(r.conformal_absolute_coverage), pct(r.conformal_absolute_mean_width),
                                     pct(r.conformal_normalized_coverage), pct(r.conformal_normalized_mean_width)]) + r"\\")
    d = pd.read_csv(R / "decision-accuracy.csv")
    body = (r"\begin{tabular}{llrrrrrrr}\toprule" "\n"
            r" & & & \multicolumn{2}{c}{Pilot bootstrap 5--95\%} & \multicolumn{2}{c}{Residual, absolute} & \multicolumn{2}{c}{Residual, scaled}\\" "\n"
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
            r"Cells per visit & Event & MAE & Coverage & Width & Coverage & Width & Coverage & Width\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("conformal.tex", body)
    lines = []
    for _, r in d.iterrows():
        lines.append(" & ".join(["Kept, both excluded" if r.event == "kept_excl_both" else "Kept, $+60$ excluded",
                                 r.predictor, f"{r.median_spearman:.2f}", pct(r.share_spearman_positive, 0),
                                 pct(r.predicted_best_within_10_points, 0), pct(r.predicted_best_is_observed_best, 0),
                                 pct(r.go_no_go_accuracy_at_50, 0)]) + r"\\")
    body = (r"\begin{tabular}{llrrrrr}\toprule" "\n"
            r"Event & Predictor & Median $\rho$ & $\rho>0$ (\%) & Best within 10 (\%) & Best exact (\%) & Go/no-go (\%)\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("decisions.tex", body)


def scn_pilot():
    s = pd.read_csv(R / "scn-pilot-size.csv")
    lines = []
    for frac in (0.025, 0.05, 0.10, 0.20):
        for K in (2, 3, 4):
            x = s[(s.pilot_fraction == frac) & (s.K == K) & (s.rule == "weighted")]
            cells = x.pilot_cells_per_collection.mean()
            sched = x[x.n == 200].schedule.value_counts()
            top = f"CT{sched.index[0].replace('-', ', ')} ({sched.iloc[0]}/{len(x[x.n == 200])})"
            row = [f"{100 * frac:g}\\%" if K == 2 else "", f"{cells:.0f}" if K == 2 else "", str(K), top]
            for n in (200, 400):
                y = x[x.n == n]
                row.append(pct(y.observed_declared_excl_all.median()))
                row.append(pct(y.observed_none_excl_all.median()))
            lines.append(" & ".join(row) + r"\\")
        lines.append(r"\addlinespace")
    flat = s[(s.pilot_fraction == 0.20) & (s.rule == "flat")]
    for K in (2, 3, 4):
        y = flat[flat.K == K]
        row = ["Weight-blind" if K == 2 else "", "", str(K), f"CT{y.schedule.iloc[0].replace('-', ', ')}"]
        for n in (200, 400):
            z = y[y.n == n].iloc[0]
            row += [pct(z.observed_declared_excl_all), pct(z.observed_none_excl_all)]
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{llllrrrr}\toprule" "\n"
            r" & & & & \multicolumn{2}{c}{200 neurons} & \multicolumn{2}{c}{400 neurons}\\" "\n"
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
            r"Pilot & Neurons per collection & $K$ & Most frequent PPS schedule & Declared & None & Declared & None\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("scn-pilot.tex", body)


def scn_tolerance():
    s = pd.read_csv(R / "scn-pilot-tolerance.csv")
    lines = []
    for frac in (0.025, 0.05, 0.10, 0.20):
        for K in (2, 3, 4):
            x = s[(s.pilot_fraction == frac) & (s.K == K) & (s.rule == "weighted")]
            row = [f"{100 * frac:g}\\%" if K == 2 else "", str(K), f"{x.tolerance_deg.median():.1f}",
                   f"{x.noiseaware_max_deg.median():.1f}"]
            for n in (200, 400):
                y = x[x.n == n]
                row += [f"{pct(y.observed_declared_excl_all.median())} / {pct(y.observed_declared_kept.min())}",
                        f"{pct(y.observed_noiseaware_excl_all.median())} / {pct(y.observed_noiseaware_kept.min())}"]
            lines.append(" & ".join(row) + r"\\")
        lines.append(r"\addlinespace")
    flat = s[(s.pilot_fraction == 0.20) & (s.rule == "flat")]
    for K in (2, 3, 4):
        y = flat[flat.K == K]
        row = ["Weight-blind, 20\\%" if K == 2 else "", str(K), f"{y.tolerance_deg.iloc[0]:.1f}", f"{y.noiseaware_max_deg.iloc[0]:.1f}"]
        for n in (200, 400):
            z = y[y.n == n].iloc[0]
            row += [f"{pct(z.observed_declared_excl_all)} / {pct(z.observed_declared_kept)}",
                    f"{pct(z.observed_noiseaware_excl_all)} / {pct(z.observed_noiseaware_kept)}"]
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{llrrrrrr}\toprule" "\n"
            r" & & \multicolumn{2}{c}{Tolerance ($\degrees$)} & \multicolumn{2}{c}{200 neurons} & \multicolumn{2}{c}{400 neurons}\\" "\n"
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
            r"Pilot & $K$ & Common & Noise-aware (max) & Common & Noise-aware & Common & Noise-aware\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("scn-tolerance.tex", body)


def rule_comparison():
    import re
    r = pd.read_csv(R / "rule-comparison.csv")
    lines = []
    mse_fix = {"MSE 6.02e+03": "MSE 6,022", "MSE 1.07e+03": "MSE 1,069", "MSE 3.6e+03": "MSE 3,596"}
    for setting, g in r.groupby("setting", sort=False):
        first = True
        set_tex = re.sub(r"n\s*=\s*([0-9,]+)", lambda m: f"$n = {m.group(1).replace(',', '{,}')}$", setting.replace("%", "\\%"))
        for _, row in g.iterrows():
            detail = row.detail if isinstance(row.detail, str) else ""
            for k, v in mse_fix.items():
                detail = detail.replace(k, v)
            detail = detail.replace("%", "\\%").replace("Psi(60)/cell", "$\\Psi(60)$/cell").replace("Psi_min", "$\\Psi_{\\min}$")
            lines.append(" & ".join([set_tex if first else "", row.rule.replace("%", "\\%"),
                                     str(row.schedule).replace("%", "\\%"),
                                     f"{row.success_percent:.1f}",
                                     detail]) + r"\\")
            first = False
        lines.append(r"\addlinespace")
    body = (r"\begin{tabular}{p{3.4cm}p{4.1cm}p{2.3cm}rp{3.6cm}}\toprule" "\n"
            r"Setting & Rule & Schedule & Success (\%) & Note\\\midrule" "\n"
            + "\n".join(lines[:-1]) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("rule-comparison.tex", body)


def drug_power():
    p = pd.read_csv(DRUG / "power-curves.csv")
    tw = pd.read_csv(DRUG / "window-twins.csv")
    order = ["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window",
             "PPS, untreated weights", "PPS, treated weights", "PPS, treated weights, rivals from 10 deg/h"]
    boot = "angle (studentized bootstrap)"
    lines = []

    def cells80(ns, ys):
        ys = np.asarray(ys)
        hit = np.flatnonzero(ys >= 0.8)
        if not len(hit):
            return "$>24$"
        j = hit[0]
        if j == 0:
            return f"$\\le{ns[0]}$"
        x0, x1 = math.log(ns[j - 1]), math.log(ns[j])
        return f"{math.exp(x0 + (0.8 - ys[j - 1]) / (ys[j] - ys[j - 1]) * (x1 - x0)):.0f}"

    for name in order:
        s = p[(p.design == name) & (p.arc_method == boot)].sort_values("n")
        d24 = p[(p.design == name) & (p.arc_method == "angle (delta method)") & (p.n == 24)].iloc[0]
        frames = [int(f) for f in s.frames.iloc[0].split()]
        hours = ", ".join(f"{0.5 + f / 12:.2f}" for f in frames)
        psi = s.psi60_per_cell.iloc[0]
        psi_text = "--" if not np.isfinite(psi) else (f"{psi:.2f}" if psi >= 1e-6 else "0.00")
        label = name.replace("10 deg/h", "$10\\degrees\\,\\mathrm{h}^{-1}$")
        lines.append(" & ".join([label, hours, psi_text] + [pct(v) for v in s.both_excluded] +
                                [pct(s[s.n == 24].kept.iloc[0]), pct(d24.both_excluded), pct(d24.kept),
                                 cells80(list(s.n), list(s.both_excluded))]) + r"\\")
    for name in ("Unweighted window, tied twin", "Unweighted window, mirrored"):
        s = tw[(tw.design == name) & (tw.arc_method == boot)].sort_values("n")
        d24 = tw[(tw.design == name) & (tw.arc_method == "angle (delta method)") & (tw.n == 24)].iloc[0]
        frames = [int(f) for f in s.frames.iloc[0].split()]
        hours = ", ".join(f"{0.5 + f / 12:.2f}" for f in frames)
        vals = ["--"] + [pct(v) for v in s.both_excluded]
        lines.append(" & ".join([name, hours, f"{s.psi60_per_cell.iloc[0]:.2f}"] + vals +
                                [pct(s[s.n == 24].kept.iloc[0]), pct(d24.both_excluded), pct(d24.kept), "$>24$"]) + r"\\")
    body = (r"\begin{tabular}{p{3.6cm}lrrrrrrrrrr}\toprule" "\n"
            r" & & & \multicolumn{6}{c}{Studentized-bootstrap arcs} & \multicolumn{2}{c}{Delta method, 24} & \\" "\n"
            r"\cmidrule(lr){4-9}\cmidrule(lr){10-11}" "\n"
            r"Design & Visit ages (h) & $\Psi(60)$/cell & 8 & 12 & 16 & 20 & 24 & Kept 24 & Both & Kept & Cells 80\%\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("drug-power.tex", body)


def cells_for_80(ns, ys):
    ys = np.asarray(ys)
    hit = np.flatnonzero(ys >= 0.8)
    if not len(hit):
        return math.inf
    j = hit[0]
    if j == 0:
        return float(ns[0])
    x0, x1 = math.log(ns[j - 1]), math.log(ns[j])
    return math.exp(x0 + (0.8 - ys[j - 1]) / (ys[j] - ys[j - 1]) * (x1 - x0))


def drug_plr():
    p = pd.read_csv(DRUG / "plr-bootstrap.csv")
    order = ["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window",
             "Unweighted window, tied twin", "Unweighted window, mirrored", "PPS, untreated weights",
             "PPS, treated weights", "PPS, treated weights, rivals from 10 deg/h"]
    lines = []
    for name in order:
        s = p[p.design == name].sort_values("n")
        hours = ", ".join(f"{0.5 + int(f) / 12:.2f}" for f in s.frames.iloc[0].split())
        c = cells_for_80(list(s.n), list(s.both_excluded))
        label = name.replace("10 deg/h", "$10\\degrees\\,\\mathrm{h}^{-1}$")
        lines.append(" & ".join([label, hours] + [pct(v) for v in s.both_excluded] +
                                [pct(s.kept.iloc[-1]), "$>24$" if not np.isfinite(c) else f"{c:.1f}"]) + r"\\")
    ns = sorted(p.n.unique())
    body = (r"\begin{tabular}{p{3.8cm}l" + "r" * (len(ns) + 2) + r"}\toprule" "\n"
            r" & & \multicolumn{" + str(len(ns)) + r"}{c}{Cells per visit} & & \\" "\n"
            r"\cmidrule(lr){3-" + str(2 + len(ns)) + r"}" "\n"
            r"Design & Visit ages (h) & " + " & ".join(str(n) for n in ns) + r" & Kept 24 & Cells 80\%\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("drug-plr.tex", body)


def drug_validity():
    a = pd.read_csv(DRUG / "arc-validity.csv")
    a = a[a.cohort.str.startswith("treated")]
    lines = []
    for design in ("PPS, treated weights", "Unweighted window"):
        for method, label in (("angle (delta method)", "Delta-method angle"),
                              ("angle (studentized bootstrap)", "Studentized bootstrap"),
                              ("direction only (spatial sign)", "Direction only (spatial sign)"),
                              ("moment ellipse (Wald)", "Sandwich moment ellipse")):
            s = a[(a.design == design) & (a.arc_method == method)].sort_values("n")
            lines.append(" & ".join([design if method.startswith("angle (delta") else "", label] +
                                    [f"{pct(k)} / {pct(b)}" for k, b in zip(s.kept, s.both_excluded)]) + r"\\")
        lines.append(r"\addlinespace")
    body = (r"\begin{tabular}{llrrrrr}\toprule" "\n"
            r"Design & Arcs & 6 & 8 & 12 & 16 & 24\\\midrule" "\n" + "\n".join(lines[:-1]) + "\n"
            r"\bottomrule\end{tabular}" "\n")
    write("drug-validity.tex", body)


def drug_bootstrap():
    path = DRUG / "cohort-bootstrap-plr.csv"
    if path.exists():
        bootstrap_table(pd.read_csv(path), "drug-bootstrap-plr.tex")
    bootstrap_table(pd.read_csv(DRUG / "cohort-bootstrap-valid.csv"), "drug-bootstrap.tex")
    crossfit_table(pd.read_csv(DRUG / "crossfit.csv"))


def bootstrap_table(b, name):
    lines = []
    for n in sorted(b.n.unique()):
        x = b[b.n == n]
        lines.append(" & ".join([f"{n}", "PPS, treated weights",
                                 f"{pct(x.pps_treated_weights_both.median())} [{pct(x.pps_treated_weights_both.quantile(.025))}, {pct(x.pps_treated_weights_both.quantile(.975))}]",
                                 "--", "--"]) + r"\\")
        for key, label in (("unweighted_window", "Unweighted window"), ("pps_untreated_weights", "PPS, untreated weights"),
                           ("quarter_turn_early", "Quarter turn, early")):
            d = x.pps_treated_weights_both - x[f"{key}_both"]
            lines.append(" & ".join(["", label,
                                     f"{pct(x[f'{key}_both'].median())} [{pct(x[f'{key}_both'].quantile(.025))}, {pct(x[f'{key}_both'].quantile(.975))}]",
                                     f"{signed(100 * d.median())} [{signed(100 * d.quantile(.025))}, {signed(100 * d.quantile(.975))}]",
                                     pct((d > 0).mean())]) + r"\\")
        lines.append(r"\addlinespace")
    body1 = (r"\begin{tabular}{llrrr}\toprule" "\n"
             r"Cells & Design & Success (\%), median [95\% range] & Treated PPS minus design (points) & Cohorts favouring treated PPS (\%)\\\midrule" "\n"
             + "\n".join(lines[:-1]) + "\n" r"\bottomrule\end{tabular}" "\n")
    write(name, body1)


def crossfit_table(c):
    lines = []
    boot = c[c.arc_method == "angle (studentized bootstrap)"]
    order = ["Equal", "Shifted", "Quarter turn, early", "Quarter turn, late", "Unweighted window", "PPS, untreated weights",
             "PPS, treated weights"]
    for design in order:
        row = [design]
        for fold in (1, 2):
            s = boot[(boot.fold == fold) & (boot.design == design)].sort_values("n")
            row.append(" ".join(f"{int(f) * 5}" for f in s.frames.iloc[0].split()[1:]) if design.startswith("PPS") or design.startswith("Unweighted") else "")
            row += [pct(v) for v in s[s.n.isin([8, 12])].both_excluded]
        lines.append(" & ".join(row) + r"\\")
    rates = boot[boot.n == 12].groupby("fold").reference_rate.agg(["min", "max"])
    body2 = (r"\begin{tabular}{lrrrrrr}\toprule" "\n"
             r" & \multicolumn{3}{c}{Plan on half A (37), replay half B (36)} & \multicolumn{3}{c}{Plan on half B (36), replay half A (37)}\\" "\n"
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
             r"Design & Planned visits (min) & 8 cells & 12 cells & Planned visits (min) & 8 cells & 12 cells\\\midrule" "\n"
             + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("drug-crossfit.tex", body2)


def robust_allocation():
    perf = pd.read_csv(BENCH / "confirm-performance.csv")
    new = pd.read_csv(BENCH / "robust-allocation-performance.csv")
    rules = [("Classical window", "Unweighted window (short gap first)"),
             ("PPS-risk (LE) + allocation", "PPS-risk (LE), allocation at $\\lambda=0.9$"),
             ("PPS-risk (MSE, ZZ) + allocation", "PPS-risk (MSE), allocation at $\\lambda=0.9$"),
             ("Robust PPS-risk (MSE, ZZ) + allocation", "Robust PPS-risk (MSE) + robust allocation"),
             ("Robust PPS-risk (LE) + allocation", "Robust PPS-risk (LE) + robust allocation")]
    lines = []
    for rule, label in rules:
        src = new if rule.startswith("Robust PPS-risk (MSE, ZZ) +") or rule.startswith("Robust PPS-risk (LE) +") else perf
        row = [label]
        for n in (400, 1600, 6400):
            for d in (0.35, 0.9, 1.6):
                r = src[(src.rule == rule) & (src.cells_per_visit == n) & (src.damping == d)].iloc[0]
                row.append(f"{r.mse:#.3g}".rstrip("."))
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{p{4.2cm}rrrrrrrrr}\toprule" "\n"
            r" & \multicolumn{3}{c}{$n=400$} & \multicolumn{3}{c}{$n=1{,}600$} & \multicolumn{3}{c}{$n=6{,}400$}\\" "\n"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
            r"Rule & 0.35 & 0.9 & 1.6 & 0.35 & 0.9 & 1.6 & 0.35 & 0.9 & 1.6\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("robust-allocation-mse.tex", body)
    lines = []
    for rule, label in rules:
        src = new if rule.startswith("Robust PPS-risk (MSE, ZZ) +") or rule.startswith("Robust PPS-risk (LE) +") else perf
        row = [label]
        for n in (400, 1600, 6400):
            for d in (0.35, 0.9, 1.6):
                r = src[(src.rule == rule) & (src.cells_per_visit == n) & (src.damping == d)].iloc[0]
                row.append(f"{100 * r.large_error_rate:.2f}")
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{p{4.2cm}rrrrrrrrr}\toprule" "\n"
            r" & \multicolumn{3}{c}{$n=400$} & \multicolumn{3}{c}{$n=1{,}600$} & \multicolumn{3}{c}{$n=6{,}400$}\\" "\n"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
            r"Rule & 0.35 & 0.9 & 1.6 & 0.35 & 0.9 & 1.6 & 0.35 & 0.9 & 1.6\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("robust-allocation-le.tex", body)


def rescaling():
    t = pd.read_csv(PAPER / "seq-rpe1" / "results" / "time-rescaling.csv")
    lines = []
    for s, g in t.groupby("scale"):
        w1 = g[g.window == "W1"].iloc[0]
        w2 = g[g.window == "W2"].iloc[0]
        lines.append(" & ".join([f"{s:g}", signed(w1.expression_rate_deg_h), signed(w1.live_fucci_rate_deg_h),
                                 signed(w2.expression_rate_deg_h), signed(w2.live_fucci_rate_deg_h)]) + r"\\")
    body = (r"\begin{tabular}{lrrrr}\toprule" "\n"
            r" & \multicolumn{2}{c}{0.5--6.5\,h after division} & \multicolumn{2}{c}{6.5--12.5\,h after division}\\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Cycle-length factor $s$ & Transcriptomic plane & Live FUCCI & Transcriptomic plane & Live FUCCI\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("rescaling.tex", body)


PLR_DESIGNS = [("equal", "Equal (0, 3, 6\\,h)"), ("shifted", "Shifted (0, 2\\,h\\,35\\,min, 6\\,h)"),
               ("quarter-early", "Quarter turn, early"), ("quarter-late", "Quarter turn, late"),
               ("dense-pilot plan", "Dense-pilot plan"), ("history plan", "History plan"),
               ("history plan, tolerance-aware", "History plan, tol.-aware")]


def plr_frame():
    p = pd.read_csv(R / "plr-tolerance.csv", dtype={"acquisition": str})
    p["design"] = p.designs.str.split(" | ", regex=False)
    return p.explode("design")


def plr_tolerance():
    path = R / "plr-tolerance.csv"
    if not path.exists():
        return
    p = plr_frame()
    b = pd.read_csv(R / "plr-tolerance-budget.csv", dtype={"acquisition": str})
    b["design"] = b.designs.str.split(" | ", regex=False)
    b = b.explode("design")

    def both(x):
        return f"{pct(x.kept_excl_both.median())} [{pct(x.kept_excl_both.min(), 0)}--{pct(x.kept_excl_both.max(), 0)}]"

    def cells(x):
        v = np.median(x.cells_80)
        return "$>50$" if not np.isfinite(v) else f"{v:.0f}"

    lines = []
    for design, label in PLR_DESIGNS:
        row = [label]
        for origin in (6, 0):
            x = p[(p.origin == origin) & (p.n == 50) & (p.tolerance == "historical") & (p.design == design)]
            w, l = x[x.method == "Wald"], x[x.method == "PLR"]
            row += [both(w), pct(w.kept.min()), both(l), pct(l.kept.min())]
            if origin == 6:
                y = b[(b.origin == origin) & (b.design == design)]
                row += [cells(y[y.method == "Wald"]), cells(y[y.method == "PLR"])]
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{lrrrrrrrrrr}\toprule" "\n"
            r" & \multicolumn{6}{c}{Window from 30\,min after mitosis} & \multicolumn{4}{c}{From mitosis}\\" "\n"
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-11}" "\n"
            r" & \multicolumn{2}{c}{Wald arcs} & \multicolumn{2}{c}{Profile likelihood} & \multicolumn{2}{c}{Cells for 80\%}"
            r" & \multicolumn{2}{c}{Wald arcs} & \multicolumn{2}{c}{Profile likelihood}\\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}" "\n"
            r"Schedule & Both excl. & Kept (min) & Both excl. & Kept (min) & Wald & PL & Both excl. & Kept (min) & Both excl. & Kept (min)\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("plr-tolerance.tex", body)

    lines = []
    settings = ((6, 50, "dense pilot"), (6, 50, "none"), (0, 50, "dense pilot"), (6, 100, "historical"), (0, 100, "historical"))
    for design, label in PLR_DESIGNS:
        row = [label]
        for origin, n, tol in settings:
            x = p[(p.origin == origin) & (p.n == n) & (p.tolerance == tol) & (p.design == design)]
            w, l = x[x.method == "Wald"], x[x.method == "PLR"]
            row += [f"{pct(w.kept_excl_both.median())} / {pct(l.kept_excl_both.median())}", pct(l.kept.min())]
        lines.append(" & ".join(row) + r"\\")
    body = (r"\begin{tabular}{lrrrrrrrrrr}\toprule" "\n"
            r" & \multicolumn{2}{c}{30\,min, $n=50$, pilot tol.} & \multicolumn{2}{c}{30\,min, $n=50$, none}"
            r" & \multicolumn{2}{c}{Mitosis, $n=50$, pilot tol.} & \multicolumn{2}{c}{30\,min, $n=100$, hist.}"
            r" & \multicolumn{2}{c}{Mitosis, $n=100$, hist.}\\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}" "\n"
            r"Schedule" + r" & Wald / PL & PL kept (min)" * len(settings) + r"\\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("plr-tolerance-sensitivity.tex", body)


def slowing_factor():
    path = PAPER / "seq-rpe1" / "results" / "slowing-factor.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    plan = pd.read_csv(PAPER / "seq-rpe1" / "results" / "slowing-factor-plan.csv").set_index("schedule")
    labels = {"equal": "Equal", "shifted": "Shifted", "quarter-early": "Quarter turn, early",
              "quarter-late": "Quarter turn, late", "PPS for s": "PPS for $s$"}
    lines = []
    for name, label in labels.items():
        frames = [int(f) for f in plan.loc[name, "frames"].split()]
        ages = ", ".join(f"{0.5 + f / 12:.2f}" for f in frames)
        for s0 in (1.0, 1.25, 1.5):
            row = [label if s0 == 1.0 else "", ages if s0 == 1.0 else "",
                   f"{plan.loc[name, 'profiled_info_per_cell']:.3f}" if s0 == 1.0 else "", f"{s0:g}"]
            for n in (50, 200):
                r = s[(s.schedule == name) & (s.true_s == s0) & (s.n == n)].iloc[0]
                row += [f"{r.median_s_hat:.2f}", f"{r.rmse:.3f}", f"{pct(r.coverage, 0)} / {pct(r.boot_coverage, 0)}",
                        pct(r.boot_excludes_one, 0)]
            lines.append(" & ".join(row) + r"\\")
        lines.append(r"\addlinespace")
    body = (r"\begin{tabular}{llrlrrrrrrrr}\toprule" "\n"
            r" & & & & \multicolumn{4}{c}{50 cells per visit} & \multicolumn{4}{c}{200 cells per visit}\\" "\n"
            r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}" "\n"
            r"Schedule & Visit ages (h) & $I_s$/cell & $s_0$ & Median $\widehat s$ & RMSE & Coverage & Excl.\ $s=1$"
            r" & Median $\widehat s$ & RMSE & Coverage & Excl.\ $s=1$\\\midrule" "\n"
            + "\n".join(lines[:-1]) + "\n" r"\bottomrule\end{tabular}" "\n")
    write("slowing-factor.tex", body)


def main():
    ladder()
    tolerance_aware()
    history_forecasts()
    conformal()
    scn_pilot()
    scn_tolerance()
    rule_comparison()
    drug_power()
    drug_plr()
    drug_validity()
    if (DRUG / "cohort-bootstrap-valid.csv").exists():
        drug_bootstrap()
    robust_allocation()
    rescaling()
    plr_tolerance()
    slowing_factor()
    print("tables written:", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    sys.exit(main())
