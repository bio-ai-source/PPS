"""Summaries, LaTeX table and quoted numbers for the three-visit resolution condition (Supplementary Note 6).

    python pilot-light/tolerance_theory_summary.py           # writes table and checks resolution summary
    python pilot-light/tolerance_theory_summary.py --check   # recomputes every quoted resolution quantity and compares

Input: pilot-light/results/resolution-condition.csv.
Output: pilot-light/tables/resolution-condition.tex.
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
    return pd.read_csv(RESULTS / "resolution-condition.csv", dtype={"acquisition": str})


def key_numbers():
    res = load()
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


def write():
    res = load()
    TABLES.mkdir(exist_ok=True)
    (TABLES / "resolution-condition.tex").write_text(resolution_table(res))
    numbers = key_numbers()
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
    print(f"{len(fresh)} resolution quantities reproduced; no replay violated the resolution condition "
          f"({fresh['resolution_replay_evaluations']:,} replay evaluations in {fresh['resolution_settings']} settings)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check() if args.check else write()
