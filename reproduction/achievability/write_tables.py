"""Render the Supplementary table and a key-number summary from results/*.csv.

Writes si-table.tex (booktabs) and results/key-numbers.csv.

    python write_tables.py
"""
import numpy as np

import common as cm

NAMES = {"cap": "Theorem 2 cap (bound, any honest set)",
         "np": "Closest-law Neyman--Pearson test (bound)",
         "maximin": "Most powerful invariant test (maximin, named rival)",
         "plr": "Calibrated profile-likelihood set (rival excluded)",
         "plr_joint": "Calibrated profile-likelihood set (truth kept, rival excluded)",
         "gated": "Gated projection set (truth kept, rival excluded)"}
KL_KEYS = {"cap": "cap", "np": "neyman_pearson", "maximin": "maximin", "plr": "plr_exclusion",
           "plr_joint": "plr_joint", "gated": "gated_joint"}


def fmt_count(value, millions=False):
    if value in ("", "nan") or not np.isfinite(float(value)):
        return "--"
    if millions:
        return f"{float(value) / 1e6:.2f}"
    return f"{float(value):,.0f}".replace(",", "{,}")


def main():
    counts = cm.read_rows(cm.RESULTS / "cell-counts.csv")
    kl = cm.read_rows(cm.RESULTS / "kl-for-80.csv")
    plr = cm.read_rows(cm.RESULTS / "plr-validation.csv")
    coverage = np.array([int(r["truth_kept"]) / int(r["experiments"]) for r in plr])
    lines = [r"\begin{table}[htbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Bounds and achievable exclusion of a rival $\pi$ away. KL: closest-law "
             r"divergence at which each procedure reaches 80\% across the 88 schedules of "
             r"main-text Fig.~3 (isotonic fit on log KL; 95\% bootstrap interval over schedules). "
             r"Cells: equal cells per visit for 80\% (95\% bootstrap interval over Monte Carlo draws; millions "
             r"for the near-aliased schedule).}",
             r"\label{tab:achievability}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{lccc}\toprule",
             r" & KL for 80\% (nats) & \multicolumn{2}{c}{Cells per visit for 80\%}\\\cmidrule(lr){3-4}",
             r"Procedure & 88 schedules & $(0,0.29,0.73)$ & $(0,1,1.01)$, millions\\\midrule"]
    keys = []
    for proc in ("cap", "np", "maximin", "plr", "plr_joint", "gated"):
        row = next(r for r in kl if r["procedure"] == KL_KEYS[proc] and float(r["target_power"]) == .8)
        if proc == "cap":
            kl_text = f"{float(row['KL_needed']):.2f}"
        else:
            kl_text = (f"{float(row['KL_needed']):.2f} "
                       f"[{float(row['bootstrap_low']):.2f}, {float(row['bootstrap_high']):.2f}]")
        cells = []
        base_proc = "plr" if proc == "plr_joint" else proc
        ev = "joint" if proc in ("plr_joint", "gated") else "exclusion"
        for schedule in ("Nonuniform", "Near alias"):
            hit = next(r for r in counts if r["schedule"] == schedule and r["procedure"] == base_proc
                       and r["event"] == ev and float(r["target_power"]) == .8)
            m = schedule == "Near alias"
            text = fmt_count(hit["cells_per_visit"], m)
            if hit["bootstrap_low"] not in ("", "nan"):
                # counts are smallest sufficient integers, so round the interpolated ends up
                low, high = (np.ceil(float(hit[k])) for k in ("bootstrap_low", "bootstrap_high"))
                text += f" [{fmt_count(low, m)}, {fmt_count(high, m)}]"
            cells.append(text)
            if proc != "plr_joint":
                keys.append(dict(quantity=f"cells80_{proc}_{schedule}", value=hit["cells_per_visit"],
                                 low=hit["bootstrap_low"], high=hit["bootstrap_high"]))
        if proc != "plr_joint":
            keys.append(dict(quantity=f"kl80_{proc}", value=row["KL_needed"], low=row["bootstrap_low"],
                             high=row["bootstrap_high"]))
        lines.append(f"{NAMES[proc]} & {kl_text} & {cells[0]} & {cells[1]}\\\\")
    lines += [r"\bottomrule\end{tabular}}",
              r"\par\smallskip\raggedright\footnotesize For exclusion alone the variance-gated set required 1,162 and 4,652,553 cells per visit on the two named schedules. Corresponding profile-likelihood counts were 271 and 3,527,840, respectively.",
              r"\end{table}"]
    (cm.HERE / "si-table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    bench = cm.read_rows(cm.RESULTS / "benchmark-sets.csv")
    labels = {"Equal visits": "Equal spacing", "Local information": "Local Fisher information",
              "Classical window": "Unweighted window, earlier optimum",
              "Classical mirror": "Unweighted window, reflected optimum",
              "Weighted window": "Weighted window", "Global kappa": r"Global $\kappa$",
              "PPS": "Targeted PPS"}
    table = [r"\begin{table}[htbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Calibrated profile-likelihood sets in the four-visit benchmark (damping 0.9, "
             r"1,600 cells per visit, 5,000 experiments, rates uniform on $[-2\pi,2\pi]$). Coverage of the "
             r"true rate (95\% Wilson interval); localized: the set excludes every rate at least $\pi/2$ from "
             r"the truth; large errors of the profile-likelihood point estimate, which agree with the "
             r"four-visit benchmark counts; mean total length of the set (radians per unit time). The weighted window and "
             r"targeted PPS select the same visits.}",
             r"\label{tab:benchmark-sets}",
             r"\begin{tabular}{lcccc}\toprule",
             r"Schedule (visits 2 and 3) & Coverage (\%) & Localized (\%) & Large errors & Mean length\\\midrule"]
    for r in bench:
        if r["rule"] == "Weighted window":
            continue
        ticks = f"({int(r['first_tick'])}/24, {int(r['second_tick'])}/24)"
        large = f"{int(r['point_large_errors']):,}".replace(",", "{,}")
        table.append(f"{labels[r['rule']]} {ticks} & {100 * float(r['coverage']):.1f} "
                     f"[{100 * float(r['coverage_low']):.1f}, {100 * float(r['coverage_high']):.1f}] & "
                     f"{100 * int(r['localized']) / int(r['trials']):.1f} & {large} & "
                     f"{float(r['mean_length']):.2f}\\\\")
    table += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (cm.HERE / "si-table-benchmark.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    keys.append(dict(quantity="plr_coverage_min", value=coverage.min(), low="", high=""))
    keys.append(dict(quantity="plr_coverage_max", value=coverage.max(), low="", high=""))
    keys.append(dict(quantity="plr_coverage_pooled", value=coverage.mean(), low="", high=""))
    cm.write_rows(cm.RESULTS / "key-numbers.csv", keys)
    print("\n".join(lines))
    for k in keys:
        print(k)


if __name__ == "__main__":
    main()
