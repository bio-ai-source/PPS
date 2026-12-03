"""Summaries, LaTeX tables and quoted numbers for tolerance_theory.py (Supplementary Notes 5 and 11).

    python pilot-light/tolerance_theory_summary.py           # writes tables and key-numbers file
    python pilot-light/tolerance_theory_summary.py --check   # recomputes every quoted number and compares

Inputs: pilot-light/results/resolution-condition.csv, pivot-tolerance.csv and plr-tolerance.csv.
Outputs: pilot-light/tables/resolution-condition.tex, pivot-tolerance.tex and
pilot-light/results/tolerance-theory-key-numbers.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TABLES = HERE / "tables"
KEYS = ["acquisition", "origin", "n", "middle_frame", "tolerance"]
ACQ = ("0303", "0403", "0503", "0603", "0607", "0608", "0609", "0610", "0611")


def load():
    res = pd.read_csv(RESULTS / "resolution-condition.csv", dtype={"acquisition": str})
    piv = pd.read_csv(RESULTS / "pivot-tolerance.csv", dtype={"acquisition": str})
    plr = pd.read_csv(RESULTS / "plr-tolerance.csv", dtype={"acquisition": str})
    margin = piv[piv.method == "pivot-sum"][KEYS + ["population_margin_deg", "required_tolerance_deg"]]
    plr = plr[plr.n.isin([50, 100])].merge(margin, on=KEYS, how="inner")
    both = pd.concat([piv[KEYS + ["method", "designs", "kept", "kept_excl_both", "population_margin_deg",
                                  "median_critical_value"]],
                      plr[KEYS + ["method", "designs", "kept", "kept_excl_both", "population_margin_deg",
                                  "median_critical_value"]]], ignore_index=True)
    return res, piv, both


def per_design(frame):
    rows = []
    for r in frame.itertuples(index=False):
        for design in str(r.designs).split(" | "):
            rows.append(dict(r._asdict(), design=design))
    return pd.DataFrame(rows)


def key_numbers():
    res, piv, both = load()
    out = {}
    # ---------------------------------------------------------------- resolution condition
    distinct = res.drop_duplicates(["acquisition", "origin", "n", "middle_frame", "data", "tolerance"])
    out["resolution_settings"] = len(distinct)
    out["resolution_replay_evaluations"] = int(distinct.replays.sum())
    out["resolution_violations"] = int(distinct.violations.sum())
    s = res[(res.design == "shifted") & (res.n == 50) & (res.origin == 6)].set_index(
        ["data", "tolerance", "acquisition"]).sort_index()
    w2 = s.loc[("observed", "none")].median_sampling_w2_deg
    out["shifted_w2_median"] = float(np.median(w2))
    out["shifted_w2_min"] = float(w2.min())
    out["shifted_w2_max"] = float(w2.max())
    out["shifted_w2_above_delta_acq"] = int((w2 > 25).sum())
    for data in ("aligned", "observed"):
        x = s.loc[(data, "none")]
        out[f"shifted_cond_{data}_none_median"] = float(100 * x.condition_met.median())
        out[f"shifted_cond_{data}_none_min"] = float(100 * x.condition_met.min())
        out[f"shifted_cond_{data}_none_max"] = float(100 * x.condition_met.max())
        out[f"shifted_succ_{data}_none_median"] = float(100 * x.kept_excl_both.median())
        out[f"shifted_succ_{data}_none_min"] = float(100 * x.kept_excl_both.min())
        out[f"shifted_succ_{data}_none_max"] = float(100 * x.kept_excl_both.max())
    for tol in ("historical", "dense pilot"):
        x = s.loc[("observed", tol)]
        out[f"shifted_cond_observed_{tol.replace(' ', '_')}_max"] = float(100 * x.condition_met.max())
        out[f"shifted_succ_observed_{tol.replace(' ', '_')}_max"] = float(100 * x.kept_excl_both.max())
    q = res[(res.design.isin(["quarter-early", "quarter-late"])) & (res.n == 50) & (res.origin == 6)
            & (res.data == "observed") & (res.tolerance == "none")]
    out["quarter_w2_median"] = float(np.median(q.median_sampling_w2_deg))
    out["quarter_cond_median"] = float(100 * q.condition_met.median())
    s100 = res[(res.design == "shifted") & (res.n == 100) & (res.origin == 6) & (res.data == "aligned")
               & (res.tolerance == "none")]
    out["shifted_n100_w2_median"] = float(s100.median_sampling_w2_deg.median())
    out["shifted_n100_cond_aligned_median"] = float(100 * s100.condition_met.median())
    # ---------------------------------------------------------------- pivot-calibrated sets
    declared = both[both.tolerance != "none"]
    settings = declared[declared.method == "pivot-sum"]
    out["declared_settings"] = len(settings)
    out["negative_margin_settings"] = int((settings.population_margin_deg < 0).sum())
    for tol in ("historical", "dense pilot"):
        t = settings[settings.tolerance == tol]
        out[f"negative_margin_{tol.replace(' ', '_')}"] = int((t.population_margin_deg < 0).sum())
        out[f"settings_{tol.replace(' ', '_')}"] = len(t)
    for method in ("PLR", "pivot-sum", "pivot-arcs", "pivot-sum-chi2", "Wald"):
        m = declared[declared.method == method]
        for label, sel in (("valid", m.population_margin_deg >= 0), ("invalid", m.population_margin_deg < 0)):
            k = m[sel].kept
            out[f"{method}_{label}_kept_median"] = float(100 * k.median())
            out[f"{method}_{label}_kept_min"] = float(100 * k.min())
            out[f"{method}_{label}_frac94"] = float(100 * np.mean(k >= 0.94))
    plr_valid = declared[(declared.method == "PLR") & (declared.population_margin_deg >= 0)]
    out["PLR_valid_median_critical"] = float(plr_valid.median_critical_value.median())
    piv_declared = piv[piv.tolerance != "none"]
    out["pivot_sum_median_critical"] = float(piv_declared[piv_declared.method == "pivot-sum"].median_critical_value.median())
    out["pivot_arcs_median_critical"] = float(piv_declared[piv_declared.method == "pivot-arcs"].median_critical_value.median())
    out["studentized_median_critical"] = float(piv_declared.median_studentized_critical_value.median())
    out["PLR_margin_spearman"] = float(declared[declared.method == "PLR"][["population_margin_deg", "kept"]]
                                       .corr(method="spearman").iloc[0, 1])
    for method in ("PLR", "pivot-sum", "pivot-arcs", "Wald"):
        m = declared[(declared.method == method) & (declared.tolerance == "historical") & (declared.n == 50)]
        out[f"{method}_hist_n50_origin6_min_kept"] = float(100 * m[m.origin == 6].kept.min())
        out[f"{method}_hist_n50_origin0_min_kept"] = float(100 * m[m.origin == 0].kept.min())
    designs = per_design(declared[(declared.tolerance == "historical") & (declared.n == 50)])
    for origin in (6, 0):
        g = designs[designs.origin == origin].pivot_table(index=["design", "acquisition"], columns="method",
                                                          values="kept_excl_both")
        med = g.groupby(level=0).median()
        for design in ("quarter-early", "quarter-late", "history plan, tolerance-aware", "dense-pilot plan"):
            for method in ("PLR", "pivot-sum", "pivot-arcs", "Wald"):
                out[f"both_{origin}_{design}_{method}"] = float(100 * med.loc[design, method])
            diff = 100 * (g.loc[design, "pivot-sum"] - g.loc[design, "Wald"])
            out[f"gain_{origin}_{design}_median"] = float(diff.median())
            out[f"gain_{origin}_{design}_positive"] = int((diff > 0).sum())
    return out


def fmt(x, digits=1):
    return f"{x:.{digits}f}"


def resolution_table(res):
    s = res[(res.design == "shifted") & (res.n == 50) & (res.origin == 6)]
    lines = [r"\begin{tabular}{lrrrrrrrr}\toprule",
             r" & & & \multicolumn{2}{c}{Aligned, no tolerance} & \multicolumn{2}{c}{Observed, no tolerance}"
             r" & \multicolumn{2}{c}{Observed, historical $\eta$}\\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Acquisition & $\tilde c_2$ ($\degrees$) & $w_2<\delta$ (\%) & Cond.\ (\%) & Success (\%)"
             r" & Cond.\ (\%) & Success (\%) & Cond.\ (\%) & Success (\%)\\\midrule"]
    for a in ACQ:
        x = s[s.acquisition == a].set_index(["data", "tolerance"])
        al, ob, hi = x.loc[("aligned", "none")], x.loc[("observed", "none")], x.loc[("observed", "historical")]
        lines.append(f"{a} & {fmt(ob.median_sampling_w2_deg)} & {fmt(100 * ob.w2_below_delta)} & "
                     f"{fmt(100 * al.condition_met)} & {fmt(100 * al.kept_excl_both)} & "
                     f"{fmt(100 * ob.condition_met)} & {fmt(100 * ob.kept_excl_both)} & "
                     f"{fmt(100 * hi.condition_met)} & {fmt(100 * hi.kept_excl_both)}\\\\")
    q = res[(res.design.isin(["quarter-early", "quarter-late"])) & (res.n == 50) & (res.origin == 6)]
    for design, label in (("quarter-early", "Quarter turn, 1.5 h (median)"), ("quarter-late", "Quarter turn, 4.5 h (median)")):
        x = q[q.design == design].groupby(["data", "tolerance"]).median(numeric_only=True)
        al, ob, hi = x.loc[("aligned", "none")], x.loc[("observed", "none")], x.loc[("observed", "historical")]
        lines.append(r"\addlinespace" if design == "quarter-early" else "")
        lines.append(f"{label} & {fmt(ob.median_sampling_w2_deg)} & {fmt(100 * ob.w2_below_delta)} & "
                     f"{fmt(100 * al.condition_met)} & {fmt(100 * al.kept_excl_both)} & "
                     f"{fmt(100 * ob.condition_met)} & {fmt(100 * ob.kept_excl_both)} & "
                     f"{fmt(100 * hi.condition_met)} & {fmt(100 * hi.kept_excl_both)}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    return "\n".join(line for line in lines if line) + "\n"


def pivot_table(both):
    declared = both[both.tolerance != "none"]
    labels = {"PLR": "Profile likelihood, bootstrap at $\\widehat v$", "pivot-sum": "Pivot-calibrated $S_\\eta$",
              "pivot-arcs": "Pivot-calibrated arcs", "pivot-sum-chi2": "$S_\\eta$, $\\chi^2_2$ quantile",
              "Wald": "Bonferroni Wald arcs"}
    lines = [r"\begin{tabular}{lrrrrrr}\toprule",
             r" & \multicolumn{3}{c}{Declared $\eta$ holds ($\eta\ge m_D(v_{\mathrm{ref}})$)}"
             r" & \multicolumn{3}{c}{Declared $\eta$ too small}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Set & Median & Minimum & $\ge 94\%$ & Median & Minimum & $\ge 94\%$\\\midrule"]
    for method in ("PLR", "pivot-sum", "pivot-arcs", "pivot-sum-chi2", "Wald"):
        m = declared[declared.method == method]
        ok, bad = m[m.population_margin_deg >= 0].kept, m[m.population_margin_deg < 0].kept
        lines.append(f"{labels[method]} & {fmt(100 * ok.median())} & {fmt(100 * ok.min())} & "
                     f"{fmt(100 * np.mean(ok >= 0.94))} & {fmt(100 * bad.median())} & {fmt(100 * bad.min())} & "
                     f"{fmt(100 * np.mean(bad >= 0.94))}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    return "\n".join(lines) + "\n"


def write():
    res, piv, both = load()
    TABLES.mkdir(exist_ok=True)
    (TABLES / "resolution-condition.tex").write_text(resolution_table(res))
    (TABLES / "pivot-tolerance.tex").write_text(pivot_table(both))
    numbers = key_numbers()
    pd.DataFrame(sorted(numbers.items()), columns=["quantity", "value"]).to_csv(
        RESULTS / "tolerance-theory-key-numbers.csv", index=False)
    for k, v in numbers.items():
        print(f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}")


def check():
    stored = pd.read_csv(RESULTS / "tolerance-theory-key-numbers.csv").set_index("quantity").value
    fresh = key_numbers()
    bad = [k for k, v in fresh.items() if not np.isclose(float(stored[k]), float(v), rtol=1e-9, atol=1e-9)]
    if bad:
        sys.exit(f"mismatch: {bad}")
    if fresh["resolution_violations"] != 0:
        sys.exit("a replay succeeded without satisfying the resolution condition")
    print(f"{len(fresh)} quoted quantities reproduced; no replay violated the resolution condition "
          f"({fresh['resolution_replay_evaluations']:,} replay evaluations in {fresh['resolution_settings']} settings)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check() if args.check else write()
