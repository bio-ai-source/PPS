"""Test phase-profiled separation against finite-sample Gaussian simulations.

Three checks across collection schedules in the Gaussian three-schedule benchmark
(lambda = 1, epsilon = 0.20, sigma^2 = 0, 8,000 independent cells per time,
rate domain [-pi, pi]):

a  the closed-form unambiguous-pair certificate never exceeds the rigorous
   enclosure of kappa, which never exceeds the local information I_e;
b  the frequency with which a nominal 95% projected Gaussian set keeps the
   true rate 3pi/4 and excludes the rival -pi/4, against the Kullback-Leibler
   divergence between the closest laws at that rival and the Theorem 2 cap;
c  the squared error of amplitude-profiled least squares (APLS), averaged over
   the two rates +-h*/2 that define the PPS minimax lower bound, against
   that bound.

Run: python validate_pps.py --output-dir check/figure3  (about 5 minutes).
The figure text is typeset by XeLaTeX through the pgf backend (figstyle.apply_latex).
All randomness descends from one documented seed.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import beta

import figstyle as fs
from pps import (amplitude_fit, design_bounds, exclusion_cap, gaussian_rate_set,
                 pair_certificate, risk_lower_bound, separation)

N, EPSILON, DAMPING, DOMAIN = 8000, 0.20, 1.0, (-np.pi, np.pi)
TRUTH, RIVAL, PHASE, ALPHA = 0.75 * np.pi, -0.25 * np.pi, 0.23, 0.05
SEED = 20261125
N_CERTIFICATE, N_SIMULATED = 500, 72
EXCLUSION_REPS, RISK_REPS, GRID = 4000, 500, 1601
NAMED = {"Regular": (0.0, 0.50, 1.00), "Near alias": (0.0, 1.00, 1.01), "Nonuniform": (0.0, 0.29, 0.73)}
# Colour, marker and legend name of the three named schedules, for the three-schedule benchmark.
STYLE = {"Regular": (fs.SLATE, "s", "Regular"), "Near alias": (fs.VERMILLION, "^", "Near-aliased"),
         "Nonuniform": (fs.BLUE, "o", "Nonuniform")}


def radii(times):
    return EPSILON * np.exp(-2 * DAMPING * np.asarray(times))


def covariances(times, rate, phase):
    r, angle = radii(times), 2 * (phase + rate * np.asarray(times))
    return np.array([[[1 + a*np.cos(b), a*np.sin(b)], [a*np.sin(b), 1 - a*np.cos(b)]]
                     for a, b in zip(r, angle)])


def scatter(scale, rng, reps):
    """Raw second-moment matrices of N zero-mean Gaussian cells (Bartlett factor)."""
    factor = np.zeros((reps, 2, 2))
    factor[:, 0, 0] = np.sqrt(rng.chisquare(N, size=reps))
    factor[:, 1, 0] = rng.standard_normal(reps)
    factor[:, 1, 1] = np.sqrt(rng.chisquare(N - 1, size=reps))
    product = np.linalg.cholesky(scale) @ factor
    return product @ product.transpose(0, 2, 1) / N


def exact_interval(hits, draws):
    lower = 0. if hits == 0 else beta.ppf(.025, hits, draws - hits + 1)
    upper = 1. if hits == draws else beta.ppf(.975, hits + 1, draws - hits)
    return float(lower), float(upper)


def schedules(rng):
    drawn = []
    while len(drawn) < N_CERTIFICATE:
        u = np.sort(rng.uniform(0.02, 1.5, 2))
        if u[1] - u[0] >= 0.005:
            drawn.append((0.0, float(u[0]), float(u[1])))
    path = [(0.0, 1.0 - x * 0.71, 1.01 - x * 0.28) for x in np.linspace(0, 1, 15)[1:-1]]
    return drawn, path


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run(output_dir):
    data_dir, figure_dir = output_dir / "source-data", output_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    root = np.random.SeedSequence(SEED)
    design_stream, *streams = root.spawn(1 + 2 * (N_SIMULATED + 13 + 3))
    drawn, path = schedules(np.random.default_rng(design_stream))
    counts = [N] * 3

    # A. Certificates for every drawn schedule and the named ones.
    certificate_rows = []
    for label, times in [*[("random", s) for s in drawn], *NAMED.items()]:
        t = np.asarray(times)
        _, information = separation(0.0, t, counts, radii(t), 1.)
        low, high = design_bounds(t, counts, radii(t), 1., DOMAIN, intervals=4096)
        certificate = pair_certificate(t, counts, radii(t), 1., DOMAIN)
        certificate_rows.append((label, *times, information, low, high, certificate))
    write(data_dir / "validation-certificates.csv",
          ["schedule", "time_1", "time_2", "time_3", "effective_information",
           "kappa_lower", "kappa_upper", "pair_certificate"], certificate_rows)

    # B and C. Simulations on a subset spanning near-aliased to well-separated designs.
    simulated = ([("random", s) for s in drawn[:N_SIMULATED]] +
                 [("path", s) for s in path] + list(NAMED.items()))
    exclusion_rows, risk_rows = [], []
    for index, (label, times) in enumerate(simulated):
        t = np.asarray(times)
        psi_rival, information = separation(TRUTH - RIVAL, t, counts, radii(t), 1.)
        bound, gap = risk_lower_bound(t, counts, radii(t), 1., DOMAIN)
        rng = np.random.default_rng(streams[2 * index])
        batches = [scatter(s, rng, EXCLUSION_REPS) for s in covariances(t, TRUTH, PHASE)]
        record = [label, *times, float(psi_rival) / 2, float(exclusion_cap(psi_rival, ALPHA))]
        for ordered in (True, False):
            kept = joint = 0
            for matrices in zip(*batches):
                accepted = gaussian_rate_set(t, counts, matrices, DOMAIN, alpha=ALPHA, ordered=ordered)
                truth = any(lo <= TRUTH <= hi for lo, hi in accepted)
                rival = any(lo <= RIVAL <= hi for lo, hi in accepted)
                kept += truth
                joint += truth and not rival
            record += [kept, joint, *exact_interval(joint, EXCLUSION_REPS)]
        exclusion_rows.append(record + [EXCLUSION_REPS])
        rng = np.random.default_rng(streams[2 * index + 1])
        errors = []
        for rate in (-gap / 2, gap / 2):
            squared = np.empty(RISK_REPS)
            phases = rng.uniform(0, np.pi, RISK_REPS)
            for rep in range(RISK_REPS):
                matrices = np.array([scatter(s, rng, 1)[0] for s in covariances(t, rate, phases[rep])])
                fit = amplitude_fit(t, counts, matrices, DOMAIN, grid_size=GRID)
                squared[rep] = (fit.rate - rate)**2
            errors.append((squared.mean(), squared.std(ddof=1) / np.sqrt(RISK_REPS)))
        pair_risk = (errors[0][0] + errors[1][0]) / 2
        pair_se = np.hypot(errors[0][1], errors[1][1]) / 2
        risk_rows.append((label, *times, information, bound, gap, errors[0][0], errors[1][0],
                          pair_risk, pair_se, RISK_REPS))
        print(f"{index+1:3d}/{len(simulated)} {label:10s} KL={record[4]:9.4f} "
              f"joint(ordered)={record[7]/EXCLUSION_REPS:.4f} LB={bound:.4g} APLS={pair_risk:.4g}", flush=True)
    write(data_dir / "validation-exclusion.csv",
          ["schedule", "time_1", "time_2", "time_3", "profiled_KL_to_rival", "theorem_cap",
           "ordered_truth_kept", "ordered_joint", "ordered_joint_low", "ordered_joint_high",
           "unordered_truth_kept", "unordered_joint", "unordered_joint_low", "unordered_joint_high",
           "draws"], exclusion_rows)
    write(data_dir / "validation-risk.csv",
          ["schedule", "time_1", "time_2", "time_3", "effective_information", "risk_lower_bound",
           "maximizing_gap", "apls_mse_minus", "apls_mse_plus", "apls_pair_mse", "apls_pair_se",
           "draws_per_rate"], risk_rows)
    plot(certificate_rows, exclusion_rows, risk_rows, figure_dir / "schedule-validation.pdf")
    summarize(certificate_rows, exclusion_rows, risk_rows)


def plot(certificates, exclusion, risk, target):
    fs.apply_latex()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 70 * fs.MM))
    a = fs.place(fig, 13.0, 8.0, 42.5, 42.5)
    b = fs.place(fig, 72.5, 8.0, 44.0, 42.5)
    c = fs.place(fig, 134.5, 8.0, 42.5, 42.5)
    dot = dict(ls="none", marker="o")

    random = [r for r in certificates if r[0] == "random"]
    x = np.array([r[7] / r[4] for r in random])
    y = np.array([r[5] / r[4] for r in random])
    a.plot([0, 1], [0, 1], color=fs.MUTED, lw=.7, ls=(0, (4, 2.2)), zorder=1, label="Identity")
    a.plot(x, y, ms=2.3, color=fs.FAINT, mec=fs.MUTED, mew=.3, zorder=2, **dot)
    for r in certificates:
        if r[0] in STYLE:
            color, marker, _ = STYLE[r[0]]
            a.plot(r[7] / r[4], r[5] / r[4], marker=marker, ms=5.6, color=color, mec="white", mew=.6,
                   ls="none", zorder=4, clip_on=False)
    a.set(xlim=(-.025, 1.0), ylim=(-.025, 1.0), xlabel=r"Certificate, $I_W/I_e$",
          ylabel=r"Lower enclosure of $\kappa$, $\kappa_{\mathrm{lo}}/I_e$", aspect="equal")
    a.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    a.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    a.annotate("Regular and\nnear-aliased", xy=(.012, .0), xytext=(.2, .055), fontsize=fs.SMALL_SIZE + .2,
               va="center", ha="left", linespacing=1.1,
               arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=.5, shrinkA=1.5, shrinkB=3.5))
    identity = a.legend(loc="lower right", bbox_to_anchor=(1.0, .2), handlelength=2.2, borderaxespad=.2)
    a.add_artist(identity)
    a.legend(handles=[Line2D([], [], marker=marker, ls="none", color=color, mec="white", mew=.6, ms=5.6, label=label)
                      for color, marker, label in STYLE.values()],
             loc="upper left", bbox_to_anchor=(.0, 1.0), handletextpad=.2, borderaxespad=.2,
             title="Named schedules", title_fontsize=fs.SMALL_SIZE + .2, alignment="left")
    fs.panel(a, "a", "Closed-form certificate", dx=-30)

    kl = np.array([r[4] for r in exclusion])
    ordered = np.array([r[7] for r in exclusion]) / exclusion[0][-1]
    unordered = np.array([r[11] for r in exclusion]) / exclusion[0][-1]
    grid = np.logspace(-2.4, 2.6, 400)
    cap, = b.plot(grid, 100 * exclusion_cap(2 * grid, ALPHA), color=fs.MUTED, lw=1.5, zorder=1)
    open_dots, = b.plot(kl, 100 * unordered, ms=3.2, mfc="white", mec=fs.SLATE, mew=.6, zorder=2, **dot)
    filled_dots, = b.plot(kl, 100 * ordered, ms=2.9, color=fs.SLATE, mec="white", mew=.3, zorder=3, **dot)
    for r in exclusion:
        if r[0] in STYLE:
            color, marker, _ = STYLE[r[0]]
            b.plot(r[4], 100 * r[11] / r[-1], marker=marker, ms=5.6, mfc="white", mec=color, mew=1.0,
                   ls="none", zorder=4, clip_on=False)
            b.plot(r[4], 100 * r[7] / r[-1], marker=marker, ms=5.6, color=color, mec="white", mew=.6,
                   ls="none", zorder=5, clip_on=False)
    b.set(xscale="log", xlim=(4e-3, 4e2), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
          xlabel="Closest-law KL divergence to the rival (nats)", ylabel="Truth kept and rival excluded (%)")
    b.set_xticks([1e-2, 1e-1, 1, 10, 100])
    b.minorticks_off()
    b.legend([filled_dots, open_dots, cap],
             ["Ordered (gated) set", "Unordered pivot", "Universal cap for 95% sets (Theorem 2)"],
             loc="upper center", bbox_to_anchor=(.44, -.27), ncols=2, handlelength=1.6, borderaxespad=0,
             columnspacing=1.6, labelspacing=.45)
    fs.panel(b, "b", "Exclusion of a rival", dx=-30)

    bound = np.array([r[5] for r in risk])
    realized = np.array([r[9] for r in risk])
    line = np.array([1e-3, 40])
    c.plot(line, line, color=fs.MUTED, lw=.7, ls=(0, (4, 2.2)), zorder=1, label="Lower bound")
    c.plot(line, 10 * line, color=fs.MUTED, lw=.7, ls=(0, (1.1, 1.5)), zorder=1, label="Ten times the bound")
    c.plot(bound, realized, ms=2.9, color=fs.SLATE, mec="white", mew=.3, zorder=2, **dot)
    for r in risk:
        if r[0] in STYLE:
            color, marker, _ = STYLE[r[0]]
            c.plot(r[5], r[9], marker=marker, ms=5.6, color=color, mec="white", mew=.6, ls="none", zorder=4)
    c.set(xscale="log", yscale="log", xlim=(1.5e-3, 30), ylim=(1.5e-3, 60),
          xlabel="Lower bound on squared rate error", ylabel="Mean squared error of APLS")
    c.set_xticks([1e-2, 1e-1, 1, 10])
    c.set_yticks([1e-2, 1e-1, 1, 10])
    c.minorticks_off()
    c.legend(loc="lower right", handlelength=2.2, borderaxespad=.4)
    fs.panel(c, "c", "Attained estimation error", dx=-30)

    fs.save(fig, target, "Validation of phase-profiled separation")
    plt.close(fig)


def summarize(certificates, exclusion, risk):
    print("certificate <= kappa_lower in all", len(certificates), "schedules:",
          all(r[7] <= r[5] * (1 + 1e-9) + 1e-12 for r in certificates),
          "| kappa_upper <= I_e:", all(r[6] <= r[4] * (1 + 1e-12) for r in certificates))
    random = [r for r in certificates if r[0] == "random"]
    positive_kappa = [r for r in random if r[5] > 0]
    if positive_kappa:
        lower = np.median([r[7] / r[6] for r in positive_kappa])
        upper = np.median([r[7] / r[5] for r in positive_kappa])
        print("median certificate/kappa in", (lower, upper), "for", len(positive_kappa),
              "random schedules with certified kappa > 0")
    print("positive certificates among random schedules:", sum(r[7] > 0 for r in random), "/", len(random))
    draws = exclusion[0][-1]
    print("ordered coverage min", min(r[6] for r in exclusion) / draws,
          "unordered coverage min", min(r[10] for r in exclusion) / draws)
    above = [(r[1:4], r[4], r[7] / draws, r[5]) for r in exclusion if r[7] / draws > r[5]]
    print("ordered joint frequency above the cap:", above)
    ratios = np.array([r[9] / r[5] for r in risk])
    print("APLS/LB ratio min, median, max", ratios.min(), np.median(ratios), ratios.max(),
          "| LB range", min(r[5] for r in risk), max(r[5] for r in risk))


def replot(output_dir):
    """Redraw the schedule-validation panels from the stored source data without repeating the simulation."""
    data_dir = output_dir / "source-data"
    if not data_dir.is_dir():
        data_dir = Path(__file__).resolve().parent / "source-data"
    def table(name):
        with (data_dir / name).open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            next(reader)
            return [[row[0], *map(float, row[1:])] for row in reader]
    certificates = table("validation-certificates.csv")
    exclusion = [r[:-1] + [int(r[-1])] for r in table("validation-exclusion.csv")]
    risk = table("validation-risk.csv")
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    plot(certificates, exclusion, risk, output_dir / "figures" / "schedule-validation.pdf")
    summarize(certificates, exclusion, risk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from source-data/validation-*.csv instead of simulating")
    arguments = parser.parse_args()
    (replot if arguments.plot_only else run)(arguments.output_dir)
