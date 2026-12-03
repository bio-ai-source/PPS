"""LaTeX tables for the Supplementary note (writes results/si-tables.tex).

    python -I seq-circadian/make_tables.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402

LABEL = {"SCN neuron": "SCN neurons", "SCN all": "SCN, all cells", "fly LD": "Fly, LD", "fly DD": "Fly, DD"}
PLANE = {"dynamic": "pilot dynamic", "pca": "label-free PCA", "pca-half": "split-sample PCA"}


def rates_table():
    r = pd.read_csv(cm.RESULTS / "rates.csv")
    lines = [r"\begin{table}[H]", r"\centering\small",
             r"\caption{Rates estimated from all collections (degrees per hour; 95\% intervals from 1,000 resamples of cells "
             r"within collections). Reference: 15.0--15.2 for the mean direction; half of it (7.5--7.6) for the SCN covariance axis "
             r"(see text). Departure: root-mean-square angle of the collections about the fitted uniform rotation; SE: median "
             r"sampling standard error of a collection angle. Information: median per cell ($p$ for the mean, $q$ for the axis; "
             r"moment form). Inference uses the destructive part (pilot plane), half~B (split-sample PCA) or all cells "
             r"(label-free PCA).}\label{tab:seq-rates}",
             r"\begin{tabular}{llrlrrr}\toprule",
             r"Cells & Plane & Signal & Rate [95\% interval] & Departure ($^\circ$) & SE ($^\circ$) & Information \\ \midrule"]
    for dataset in ("SCN neuron", "SCN all", "fly LD", "fly DD"):
        for plane in ("dynamic", "pca", "pca-half"):
            if dataset != "SCN neuron" and plane == "pca-half":
                continue
            for estimator in ("mean", "axis"):
                s = r[(r.dataset == dataset) & (r.plane == plane) & (r.estimator == estimator)].iloc[0]
                lines.append(f"{LABEL[dataset]} & {PLANE[plane]} & {estimator} & {s.estimate:.2f} [{s.boot_low:.2f}, "
                             f"{s.boot_high:.2f}] & {s.rms_residual_fit:.0f} & {s.median_angle_se:.1f} & "
                             f"{s.info_per_cell_median:.2f} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule\end{tabular}"
    lines.append(r"\end{table}")
    return lines


DESIGNS = [(2, "max-min separation", "PPS max--min"), (2, "equal 12 h", "every 12 h"), (2, "equal 24 h", "every 24 h"),
           (3, "max-min separation", "PPS max--min"), (3, "planned (pilot)", "PPS, simulated from pilot"),
           (3, "equal 4 h", "every 4 h"), (3, "equal 8 h", "every 8 h"), (3, "equal 12 h", "every 12 h"),
           (3, "equal 16 h", "every 16 h"), (3, "equal 20 h", "every 20 h"), (3, "all schedules (median)", "median of 220"),
           (4, "max-min separation", "PPS max--min"), (4, "equal 4 h", "every 4 h"), (4, "equal 8 h", "every 8 h"),
           (4, "equal 12 h", "every 12 h"), (4, "all schedules (median)", "median of 495")]


def design_table():
    nm = pd.read_csv(cm.RESULTS / "design-named.csv")
    nm = nm[(nm.signal == "mean") & (nm.tolerance == "declared")]
    lines = [r"\begin{table}[H]", r"\centering\small",
             r"\caption{Destructive replays of SCN neurons (mean direction, sets widened by the pilot-declared tolerance; "
             r"1,000 replays per cell). Percentage of replays that kept the true rate and excluded the far rivals (arrhythmic, "
             r"12-h harmonic) or all four rivals (also periods of 18 and 30\,h), for $n$ neurons per collection. Equal-spacing "
             r"rows average every schedule of that spacing on the 4-h grid; the PPS max--min schedules are, for two, three and "
             r"four collections, CT18--54, CT14--18--54 and CT14--18--50--54; the simulated choice maximizes the predicted "
             r"probability at each $n$.}\label{tab:seq-designs}",
             r"\begin{tabular}{rlrrrrrr}\toprule",
             r" & & \multicolumn{3}{c}{Far rivals excluded (\%)} & \multicolumn{3}{c}{All rivals excluded (\%)} \\ "
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"$K$ & Schedule & $n=100$ & 200 & 400 & 100 & 200 & 400 \\ \midrule"]
    previous = None
    for K, design, label in DESIGNS:
        if previous is not None and K != previous:
            lines.append(r"\addlinespace")
        previous = K
        cells = []
        for event in ("excl far", "excl all"):
            for n in (100, 200, 400):
                s = nm[(nm.K == K) & (nm.design == design) & (nm.event == event) & (nm.n == n)]
                cells.append(f"{100 * s.observed.iloc[0]:.1f}" if len(s) else "--")
        lines.append(f"{K} & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return lines


def calibration_table():
    c = pd.read_csv(cm.RESULTS / "design-calibration.csv")
    names = {"kept": "reference kept", "excl far": "far rivals excluded", "excl near": "near rivals excluded",
             "excl all": "all rivals excluded"}
    lines = [r"\begin{table}[H]", r"\centering\small\setlength{\tabcolsep}{4pt}",
             r"\caption{Pilot predictions against destructive outcomes over every three- and four-collection schedule and "
             r"$n\in\{25,50,100,200,400\}$ (3,575 schedule--budget pairs per row). Slope of observed on predicted with a "
             r"95\% interval from 2,000 resamples of the pairs; MAE, mean absolute error in percentage points.}"
             r"\label{tab:seq-calibration}",
             r"\begin{tabular}{lllrrrlr}\toprule",
             r"Signal & Tolerance & Event & Predicted & Observed & MAE & Slope [95\% interval] & Spearman \\ "
             r" & & & (\%) & (\%) & (points) & & \\ \midrule"]
    for signal in ("mean", "axis"):
        for tolerance in ("none", "declared"):
            for event in ("kept", "excl far", "excl all"):
                s = c[(c.signal == signal) & (c.tolerance == tolerance) & (c.event == event)].iloc[0]
                slope = (f"{s.slope:.2f} [{s.slope_low:.2f}, {s.slope_high:.2f}]" if s.predicted_mean < 0.99 else "--")
                lines.append(f"{signal} & {tolerance} & {names[event]} & {100 * s.predicted_mean:.1f} & "
                             f"{100 * s.observed_mean:.1f} & {100 * s.mae:.1f} & {slope} & {s.spearman:.2f} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule\end{tabular}"
    lines.append(r"\end{table}")
    return lines


def main():
    text = "\n".join(["% Generated by seq-circadian/make_tables.py; do not edit by hand."] + rates_table() + [""]
                     + design_table() + [""] + calibration_table()) + "\n"
    (cm.RESULTS / "si-tables.tex").write_text(text, encoding="utf-8")
    print("wrote results/si-tables.tex")


if __name__ == "__main__":
    main()
