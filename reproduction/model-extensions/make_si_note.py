"""Assemble si-note.tex: the theory text plus protocols and tables generated from results/*.csv."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def rows(name):
    with (RES / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x, d=2):
    return f"{float(x):.{d}f}"


def pct(x, d=2):
    return f"{100 * float(x):.{d}f}"


def gain_table():
    g = rows("channel-gain-axis-error.csv")
    eps = ("0.02", "0.05", "0.1", "0.2")
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Largest change of the covariance axis caused by unequal channel gains at one visit, "
             r"over all axis orientations (degrees). The gain ratio is $e^{\varepsilon}$; a common gain has no effect.}",
             r"\label{tab:gain}", r"\begin{tabular}{l" + "r" * len(eps) + "}", r"\toprule",
             r"$r/a$ & " + " & ".join(rf"$\varepsilon={e}$ ({100*(np.exp(float(e))-1):.1f}\%)" for e in eps) + r"\\",
             r"\midrule"]
    for ra in ("0.18", "0.3", "0.5", "0.7"):
        vals = [next(r for r in g if r["r_over_a"] == ra and r["log_gain_ratio"] == e)["worst_axis_error_deg"] for e in eps]
        lines.append(f"{ra} & " + " & ".join(f(v, 2) for v in vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


SCEN = ("clean", "offsets 0.25", "offsets 0.5", "offsets 1", "centre misspecified")
SCEN_HEAD = ("Clean", r"Offsets $0.25\mu_0$", r"Offsets $0.5\mu_0$", r"Offsets $\mu_0$", r"Centre wrong by $\mu_0$")
EST = ("covariance only", "mean, given centre", "mean, centre estimated", "joint, given centre", "joint, centre estimated")
EST_HEAD = ("Covariance axis only", "Mean, given centre", "Mean, centre estimated", "Joint, given centre",
            "Joint, centre estimated")
DES = ("Equal", "Targeted PPS", "Classical earlier")
DES_HEAD = {"Equal": r"Equal $(0,\tfrac13,\tfrac23,1)$", "Targeted PPS": r"Targeted PPS $(0,\tfrac13,\tfrac12,1)$",
            "Classical earlier": r"Unweighted window, earlier $(0,\tfrac16,\tfrac23,1)$"}


def mean_table(level="matched", n="1600"):
    perf = [r for r in rows("mean-simulation-performance.csv") if r["mean_level"] == level and r["cells_per_visit"] == n]
    mu0 = perf[0]["mu0"]
    lines = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             rf"\caption{{Four-visit benchmark with a rotating mean ($|m_0|={float(mu0):.3f}$, mean and axis with equal local "
             rf"information under targeted PPS; {int(n):,} cells per visit; 5,000 experiments per cell). Entries are the "
             r"percentage of rate errors of at least $\pi/2$ and, in parentheses, the mean squared error. All estimators in a "
             r"row block share draws; covariance-only results are identical across scenarios by construction.}",
             rf"\label{{tab:mean-sim-{level}-{n}}}", r"\begin{tabular}{l" + "r" * len(SCEN) + "}", r"\toprule",
             "Estimator & " + " & ".join(SCEN_HEAD) + r"\\", r"\midrule"]
    for d in DES:
        lines.append(rf"\multicolumn{{{len(SCEN)+1}}}{{l}}{{\emph{{{DES_HEAD[d]}}}}}\\")
        for e, eh in zip(EST, EST_HEAD):
            cells = []
            for s in SCEN:
                r = next(x for x in perf if x["design"] == d and x["estimator"] == e and x["scenario"] == s)
                cells.append(f"{pct(r['large_error_rate'])} ({f(r['mse'], 3)})")
            lines.append(rf"\quad {eh} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def rpe1_table():
    b = rows("rpe1-mean-batch.csv")
    sens = rows("rpe1-mean-centre-sensitivity.csv")
    lines = [r"\begin{table}[H]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Destructive replays of the RPE1 control cohort (window from frame 6; 5,000 replays; 300 distinct tracks "
             r"per replay, 100 per visit) with synthetic per-visit offsets. Axis: APLS rate error relative to the dense axis "
             rf"slope ({f(b[0]['dense_axis_slope_deg_h'])}$\degrees\,$h$^{{-1}}$) and the count of replays in which the nominal "
             r"95\% set kept that slope and excluded the rival $60\degrees\,$h$^{-1}$ above it. Mean: rate of the mean direction "
             rf"about the training-cohort centre, relative to its dense value ({f(b[0]['dense_mean_angle_slope_deg_h'])}$\degrees\,$h$^{{-1}}$). "
             r"Gross errors are at least $30\degrees\,$h$^{-1}$.}", r"\label{tab:rpe1-mean}",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"& & \multicolumn{3}{c}{Covariance axis} & \multicolumn{3}{c}{Mean direction}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Schedule & Offset SD & Median $|$error$|$ & Gross & Keep, exclude $+60$ & Median $|$error$|$ & RMSE & Gross\\",
             r"\midrule"]
    for r in b:
        lines.append(f"{r['schedule']} & {float(r['offset_sd']):.2f} & {f(r['axis_rate_median_abs_error'])} & "
                     f"{int(r['axis_rate_gross_errors']):,} & {int(r['ci_keep_exclude_plus60']):,} & "
                     f"{f(r['mean_rate_median_abs_error'])} & {f(r['mean_rate_rmse_deg_h'])} & {int(r['mean_rate_gross_errors'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lines += ["", r"\begin{table}[H]", r"\centering", r"\small",
              r"\caption{Dense rate of the mean direction in the RPE1 window for different choices of the rotation centre. "
              r"The covariance-axis slope does not depend on the centre.}", r"\label{tab:rpe1-centre}",
              r"\begin{tabular}{lrrr}", r"\toprule",
              r"Centre & $x$ & $y$ & Mean-direction rate ($\degrees\,$h$^{-1}$)\\", r"\midrule"]
    for r in sens:
        lines.append(f"{r['centre']} & {f(r['centre_x'], 3)} & {f(r['centre_y'], 3)} & {f(r['dense_mean_angle_slope_deg_h'])}" + r"\\")
    lines += [r"\midrule", rf"Covariance axis (any centre) & & & {f(sens[0]['dense_axis_slope_deg_h'])}\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


HD_METHODS = ("oracle plane", "PCA plane", "dynamic plane", "cross-fitted dynamic plane",
              "split-sample dynamic plane", "oracle plane, half the cells")
HD_HEAD = ("Oracle", "PCA", "Dynamic", "Cross-fitted", "Split sample", "Oracle, half")


def highdim_table():
    d = rows("highdim-performance.csv")
    settings = [("A", "1600", "False"), ("A", "400", "False"), ("R", "200", "False"), ("R", "50", "False"),
                ("A", "1600", "True"), ("R", "200", "True"), ("R", "50", "True")]
    label = {"A": "Config A", "R": "RPE1-like"}
    lines = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\caption{Rate inference on learned planes (1,000 experiments per row; targeted PPS schedule unless stated). "
             r"Each method column gives the percentage of rate errors of at least $\pi/2$ and, after the slash, the coverage "
             r"(\%) of the projected ordered Gaussian set at nominal 95\%. Equal: large errors of equal spacing on the PCA "
             r"plane. Angle: median largest principal angle (degrees) between the learned and true planes. Split sample: plane "
             r"from half of the cells of each visit, rate from the other half; Oracle, half: true plane with that half. "
             r"Nuisance: three static factors of variance 2 orthogonal to the plane.}", r"\label{tab:highdim}",
             r"\begin{tabular}{llrr" + "c" * len(HD_METHODS) + "rr}", r"\toprule",
             r"Setting & Nuis. & $p$ & Equal & " + " & ".join(HD_HEAD) + r" & \multicolumn{2}{c}{Angle}\\",
             rf"\cmidrule(lr){{{5 + len(HD_METHODS)}-{6 + len(HD_METHODS)}}}",
             r"& & & & " + " & ".join([""] * len(HD_METHODS)) + r" & PCA & Split\\", r"\midrule"]
    for cfg, n, nu in settings:
        for p in ("20", "50", "200"):
            sel = {(r["design"], r["method"]): r for r in d if r["config"] == cfg and r["cells_per_visit"] == n
                   and r["nuisance"] == nu and r["dimension"] == p}
            eq = sel[("Equal", "PCA plane")]
            cells = [f"{pct(sel[('Targeted PPS', m)]['large_error_rate'], 1)}/{pct(sel[('Targeted PPS', m)]['coverage'], 1)}"
                     for m in HD_METHODS]
            angles = [f(sel[("Targeted PPS", m)]["median_principal_angle_deg"], 1)
                      for m in ("PCA plane", "split-sample dynamic plane")]
            lines.append(f"{label[cfg]}, {int(n):,} & {'yes' if nu == 'True' else 'no'} & {p} & {pct(eq['large_error_rate'], 1)} & "
                         + " & ".join(cells) + " & " + " & ".join(angles) + r"\\")
        lines.append(r"\addlinespace")
    lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def mean_summary():
    perf = rows("mean-simulation-performance.csv")

    def get(design, est, scen, level="matched", n="1600"):
        return next(r for r in perf if r["design"] == design and r["estimator"] == est and r["scenario"] == scen
                    and r["mean_level"] == level and r["cells_per_visit"] == n)
    eq_cov = get("Equal", "covariance only", "clean")
    eq_joint = get("Equal", "joint, given centre", "clean")
    off = [get(d, e, "offsets 0.5") for d in DES for e in ("mean, given centre", "mean, centre estimated")]
    joint_off = [get(d, e, "offsets 0.5") for d in DES for e in ("joint, given centre", "joint, centre estimated")]
    pps_cov = get("Targeted PPS", "covariance only", "clean")
    return (r"With a clean mean, equal spacing was no longer aliased: joint inference about the given centre made "
            rf"{pct(eq_joint['large_error_rate'])}\% large errors, against {pct(eq_cov['large_error_rate'])}\% for the axis "
            r"alone (Supplementary Table~\ref{tab:mean-sim-matched-1600}). Offsets of half the mean's radius raised large "
            rf"errors of the mean estimators to {min(100*float(r['large_error_rate']) for r in off):.1f}--"
            rf"{max(100*float(r['large_error_rate']) for r in off):.1f}\% and of joint inference to "
            rf"{min(100*float(r['large_error_rate']) for r in joint_off):.1f}--{max(100*float(r['large_error_rate']) for r in joint_off):.1f}\%, "
            rf"whereas the covariance-only estimator was unchanged ({pct(pps_cov['large_error_rate'])}\% under targeted PPS). "
            r"Profiling the centre protected the mean against a misspecified centre but not against per-visit offsets. "
            r"A clean, calibrated mean is therefore valuable and should be used when available; the axis is the analysis "
            r"that survives per-visit batch effects.")


def rpe1_summary():
    b = rows("rpe1-mean-batch.csv")
    sh = {float(r["offset_sd"]): r for r in b if r["schedule"] == "shifted"}
    eq = {float(r["offset_sd"]): r for r in b if r["schedule"] == "equal"}
    return (r"Without offsets the mean direction was more precise than the axis (median error "
            rf"{f(sh[0.0]['mean_rate_median_abs_error'])} against {f(sh[0.0]['axis_rate_median_abs_error'])}$\degrees\,$h$^{{-1}}$ "
            r"under the shifted schedule), because the archive normalizes each track's fluorescence to its own range, which "
            r"makes intensities comparable across cells in a way that a destructive experiment cannot reproduce. Its error grew "
            rf"to {f(sh[0.1]['mean_rate_median_abs_error'])}$\degrees\,$h$^{{-1}}$ at offsets of 0.1 and "
            rf"{f(sh[0.2]['mean_rate_median_abs_error'])}$\degrees\,$h$^{{-1}}$ at 0.2, when gross errors appeared "
            rf"({int(sh[0.2]['mean_rate_gross_errors'])} and {int(eq[0.2]['mean_rate_gross_errors'])} of 5,000 replays for the "
            r"shifted and equal schedules); every covariance-axis decision was unchanged. The dense mean-direction rate itself "
            r"depended on the chosen centre (Supplementary Table~\ref{tab:rpe1-centre}) and differed from the axis rate.")


def highdim_summary():
    d = rows("highdim-performance.csv")

    def g(cfg, p, n, nu, m, design="Targeted PPS"):
        return next(r for r in d if r["config"] == cfg and r["dimension"] == str(p) and r["cells_per_visit"] == str(n)
                    and r["nuisance"] == nu and r["method"] == m and r["design"] == design)
    a_pca = [g("A", p, 1600, "False", "PCA plane") for p in (20, 50, 200)]
    a_orc = [g("A", p, 1600, "False", "oracle plane") for p in (20, 50, 200)]
    eq = [g("A", p, 1600, "False", m, "Equal") for p in (20, 50, 200) for m in ("oracle plane", "PCA plane")]
    pca_cov = [float(r["coverage"]) for r in d if r["method"] == "PCA plane" and r["nuisance"] == "False"]
    nu_pca = [float(r["large_error_rate"]) for r in d if r["method"] == "PCA plane" and r["nuisance"] == "True"
              and r["design"] == "Targeted PPS"]
    rng = lambda rows_, key: (min(100 * float(r[key]) for r in rows_), max(100 * float(r[key]) for r in rows_))
    lo_p, hi_p = rng(a_pca, "large_error_rate")
    lo_o, hi_o = rng(a_orc, "large_error_rate")
    lo_e, hi_e = rng(eq, "large_error_rate")
    return (r"When the plane carried more variance than the remaining directions, the PCA plane was as good as the true "
            rf"plane: in Config~A with 1,600 cells per visit the targeted PPS schedule made {lo_p:.1f}--{hi_p:.1f}\% large errors "
            rf"for $p=20$--200, against {lo_o:.1f}--{hi_o:.1f}\% with the true plane, equal spacing made {lo_e:.1f}--{hi_e:.1f}\% "
            rf"on either plane, and the projected sets covered the rate in {100*min(pca_cov):.1f}--{100*max(pca_cov):.1f}\% of "
            r"experiments across all settings without nuisance (Supplementary Fig.~\ref{fig:highdim}). The alias structure and "
            r"the ranking of schedules therefore carry over to learned coordinates. Two failure modes are generic. Static "
            r"programmes with larger variance capture the PCA plane "
            rf"({min(nu_pca)*100:.0f}--{max(nu_pca)*100:.0f}\% large errors), and a plane chosen for its apparent time variation "
            r"on the same cells is selected partly on noise, so that sets computed from those cells undercover. With strong "
            r"dynamics (RPE1-like) the split-sample plane restored near-nominal coverage at the cost of half the cells; with "
            r"the weak, decaying anisotropy of Config~A no data-driven dynamic plane recovered the rate. In practice the plane "
            r"should be defined from reporters or genes chosen in advance, or learned on a pilot or a held-out part of the "
            r"cells, and oriented by named features.")


def main():
    theory = (HERE / "si-note-theory.tex").read_text(encoding="utf-8")
    sections = [theory, gain_table(), PROTOCOL_MEAN, mean_summary(), mean_table(), PROTOCOL_RPE1, rpe1_summary(),
                rpe1_table(),
                r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{model-extensions/fig-rotating-mean.pdf}"
                r"\caption{" + CAPTION_MEAN + r"}\label{fig:rotating-mean}\end{figure}",
                PROTOCOL_HD, highdim_summary(), highdim_table(),
                r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{model-extensions/fig-highdim.pdf}"
                r"\caption{" + CAPTION_HD + r"}\label{fig:highdim}\end{figure}"]
    (HERE / "si-note.tex").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("wrote si-note.tex")


PROTOCOL_MEAN = r"""\subsection{Simulation: a rotating mean and per-visit batch effects}
\label{sec:mean-simulation}
We used the four-visit geometry of main-text Fig.~4 (visits at 0 and 1 and two interior visits, rate domain $[-2\pi,2\pi]$, $\epsilon=0.18$, damping 0.9 for planning and truth) and gave the initial state a mean $m_0$ in a uniformly random direction, independent of the initial axis. We chose $|m_0|=0.227$, at which the mean and the axis carry equal local information for the targeted PPS schedule at 1,600 cells per visit, and $|m_0|=0.718$ (ten times the information). Each visit was summarized by its sample mean and centred scatter matrix, drawn exactly from their independent Gaussian and Wishart laws. The covariance-only estimator is the fixed-envelope working likelihood of the main text applied to centred moments. The mean estimators maximize the Gaussian working likelihood of the visit means with known radii $|m_0|e^{-\lambda t_k}$, either about a given centre (the origin) or with the centre profiled out by weighted least squares; the joint estimators add the two profile log likelihoods, which treats the two phases as unrelated. Scenarios added independent isotropic offsets with standard deviation $0.25|m_0|$, $0.5|m_0|$ or $|m_0|$ to all cells of a visit, or placed the true centre at distance $|m_0|$ from the given one. Rates were uniform on the domain; 5,000 experiments per setting used seed 914061 with common draws across schedules, scenarios and estimators. Results for 400 cells and for the mean-dominant level are in \path{model-extensions/results/mean-simulation-performance.csv}."""

PROTOCOL_RPE1 = r"""\subsection{RPE1: the mean direction under per-visit offsets}
\label{sec:rpe1-mean}
We used the 358 untreated control tracks in the six-hour window starting at frame 6 and the schedules $(0,3,6)$\,h and $(0,31/12,6)$\,h of Supplementary Note~4. The centre of rotation for the mean was the centroid of the mean FUCCI loop of the independent 5,188-track training cohort, each track resampled to 100 points of normalized cycle phase. Each replay drew 300 distinct tracks without replacement and assigned 100 to each visit, so that no cell contributed to two visits; 5,000 replays used seed 2026113001, and the same tracks and standardized offsets were used for every schedule and offset level. Offsets were isotropic with standard deviation 0.02--0.2 label units (labels are per-track min--max normalized and log transformed, so 0.1 is a tenth of each track's range). The axis rate was estimated by APLS on the centred moments and the confidence set was the moment-arc projection of Supplementary Note~4; the mean-direction rate maximized $|\sum_k(M_k-c)e^{-\ii\omega t_k}|$ over $[-90,90]\degrees\,$h$^{-1}$ with 0.1$\degrees\,$h$^{-1}$ resolution. Because the gold standard and the replays use the same cohort, this analysis compares the two channels rather than validating either rate.

The centred covariance matrices agreed across offset levels to within $10^{-16}$ and every confidence-set decision was identical. Under the equal schedule the axis rate is an exact alias, and the APLS profile is tied across branches $60\degrees\,$h$^{-1}$ apart; rounding at the $10^{-17}$ level then selects the branch, so its point estimates are not comparable across offset levels. Under the shifted schedule the APLS estimates were identical."""

PROTOCOL_HD = r"""\subsection{Planes learned from high-dimensional cells}
\label{sec:highdim}
Cells were $Y=Ux+Vf+e$ in $p\in\{20,50,200\}$ dimensions, with $U$ a random $p\times2$ orthonormal matrix, $x$ following the planar model, $f$ three optional static factors of variance 2 along an orthonormal $V\perp U$, and $e\sim\gauss(0,0.25I_p)$. Config~A used $a=1$ and $r_k=0.18e^{-1.8t_k}$; the RPE1-like configuration used $r_k/a=0.5$ without decay. Visits followed the three four-visit schedules and rates were uniform on $[-2\pi,2\pi]$. Without using the rate, the plane was estimated from the per-visit centred covariances $\widehat S_k$ by (i) the top two eigenvectors of their average (PCA), (ii) the top two eigenvectors of $\sum_k(\widehat S_k-\bar S)^2$, which removes static structure in expectation but is inflated by sampling noise in high-variance directions, (iii) the top two eigenvectors of the symmetrized $\sum_k(\widehat S_k^{(1)}-\bar S^{(1)})(\widehat S_k^{(2)}-\bar S^{(2)})$ from two disjoint halves of each visit, whose noise term has mean zero, and (iv) a split-sample version of (iii) in which the plane is learned from two quarters of each visit and the rate is inferred from the other half only. Methods (i)--(iii) project the same cells that chose the plane; in (iv) the plane is independent of the moments used for inference, at the price of half the cells, which we separate by also reporting the true plane with that half. A learned basis is determined only up to rotation, which is absorbed by the phase, and reflection, which reverses the sign of the rate; we fixed the handedness by the two coordinates with the largest loadings on $U$, as one would orient a cell-cycle plane by two named reporter genes. Each visit's $p$-dimensional centred scatter was drawn exactly, as two independent half-sample scatters plus the rank-one between-half term (Bartlett decomposition, or cell by cell when a half-sample has at most $p$ cells), so that (iii) uses the same cells as (i) and (ii). The rate was estimated by the working likelihood on the projected centred moments and covered by the ordered projected Gaussian set; 1,000 experiments per setting, with common draws across schedules (seed 551207). All settings are in \path{model-extensions/results/highdim-performance.csv}."""

CAPTION_MEAN = (r"A rotating mean, batch offsets and channel gains. \textbf{a}, closest-law divergence for equally spaced visits "
                r"(1,600 cells per visit, mean and axis with equal local information): the axis aliases at $h=3\pi$, the mean "
                r"direction does not, and the joint lower bound of Proposition~\ref{prop:mean-separation} is positive across the domain. "
                r"\textbf{b,c}, errors of at least $\pi/2$ and mean squared error under the targeted PPS schedule for five estimators "
                r"and five scenarios (Supplementary Table~\ref{tab:mean-sim-matched-1600}); bars are Wilson and Monte Carlo 95\% intervals, "
                r"and the dashed line in b is the axis-only result for equal spacing. \textbf{d}, dense covariance-axis and mean-direction "
                r"angles in the RPE1 control cohort, with their least-squares slopes. \textbf{e}, median rate error in destructive replays "
                r"(100 distinct cells per visit) against the standard deviation of synthetic per-visit offsets; the shading spans the dense "
                r"mean-direction rates obtained with four choices of centre. \textbf{f}, worst axis error caused by unequal channel gains "
                r"at one visit (Proposition~\ref{prop:batch-invariance}).")

CAPTION_HD = (r"Rotation rates on planes learned from high-dimensional cells (1,000 experiments per point; Supplementary "
              r"Table~\ref{tab:highdim}). \textbf{a}, errors of at least $\pi/2$ by schedule on the true and the PCA plane "
              r"(Config~A, 1,600 cells per visit, $p=20$ open and $p=200$ filled); the dotted line is the 25\% floor that equal "
              r"spacing imposes on every estimator. \textbf{b}, mean squared error on the PCA plane relative to the true plane "
              r"(targeted PPS schedule). \textbf{c--e}, three static nuisance factors with larger variance than the plane "
              r"(RPE1-like configuration, 200 cells per visit): median largest principal angle between learned and true planes "
              r"(c), coverage of the projected nominal 95\% sets (d) and large errors (e). Planes chosen for their time variation "
              r"on the same cells covered the rate in only 37--87\% of experiments; learning the plane from half of the cells "
              r"raised coverage to 91--94\%, the remaining shortfall reflecting the misestimated plane. "
              r"\textbf{f}, large errors with 50 cells per visit and no nuisance.")


if __name__ == "__main__":
    main()
