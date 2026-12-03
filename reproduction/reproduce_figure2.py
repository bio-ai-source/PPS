"""Recompute Figure 2 (phase-profiled separation for three equal-budget schedules).

Run from any directory with Python >= 3.10, NumPy, SciPy and Matplotlib:
    python reproduce_figure2.py --output-dir check/figure2
The CSV files contain every plotted value and the exact design specification.
All text is typeset by XeLaTeX through the pgf backend (figstyle.apply_latex).
Independent checks compare the closed forms with full 2-by-2 Gaussian divergences.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc
import numpy as np

import figstyle as fs
from pps import design_bounds, pair_certificate, risk_lower_bound, separation, tv_bound

TIMES = {
    "Regular": (0.0, 0.50, 1.00),
    "Near alias": (0.0, 1.00, 1.01),
    "Nonuniform": (0.0, 0.29, 0.73),
}
N_PER_TIME, EPSILON, DAMPING, NOISE_VARIANCE = 8000, 0.20, 1.0, 0.0
DOMAIN = (-np.pi, np.pi)
DIAMETER = DOMAIN[1] - DOMAIN[0]
GRID_SIZE = 16385
# Colour, line pattern, marker and legend name of each schedule.
STYLE = {"Regular": (fs.SLATE, (0, (4, 2)), "s", "Regular"),
         "Near alias": (fs.VERMILLION, (0, (5, 1.6, 1.2, 1.6)), "^", "Near-aliased"),
         "Nonuniform": (fs.BLUE, "-", "o", "Nonuniform")}
PI_TICKS = (np.linspace(0, DIAMETER, 5), ["$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])


def design(times):
    times = np.asarray(times, dtype=float)
    radii = EPSILON * np.exp(-2 * DAMPING * times)
    return times, [N_PER_TIME] * len(times), radii, 1 + NOISE_VARIANCE


def pair_weights(times):
    times, counts, radii, a = design(times)
    q = 4 * np.asarray(counts) * radii**2 / (a**2 - radii**2)
    return times, q


def matrix_divergences(times, h, offset):
    """Independent check: KL and Bhattacharyya distance from full covariance matrices."""
    kl = bhattacharyya = 0.0
    for t in times:
        radius = EPSILON * np.exp(-2 * DAMPING * t)
        a = 1 + NOISE_VARIANCE
        base = np.diag([a + radius, a - radius])
        angle = offset + h * t
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        alternative = rotation @ base @ rotation.T
        logdet = np.linalg.slogdet(alternative)[1] - np.linalg.slogdet(base)[1]
        kl += N_PER_TIME * (np.trace(np.linalg.solve(alternative, base)) - 2 + logdet) / 2
        mean = (base + alternative) / 2
        bhattacharyya += N_PER_TIME * (np.linalg.slogdet(mean)[1]
                                       - (np.linalg.slogdet(base)[1] + np.linalg.slogdet(alternative)[1]) / 2) / 2
    return kl, bhattacharyya


def export_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def create_figure(output_dir):
    data_dir = output_dir / "source-data"
    figure_dir = output_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    gaps = np.linspace(0, DIAMETER, GRID_SIZE)
    plotted = np.arange(0, GRID_SIZE, 16)
    checks = np.r_[np.linspace(0, DIAMETER, 33), .002, np.pi / 3]
    summaries, curves = [], []
    fs.apply_latex()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 112 * fs.MM))
    left = fs.place(fig, 13.5, 8.5, 97.0, 41.5)
    right = fs.place(fig, 130.0, 8.5, 47.0, 41.5)
    sensors = fs.place(fig, 100.0, 67.5, 77.0, 34.5)
    at_pi = {}
    for name, times in TIMES.items():
        t, counts, radii, a = design(times)
        psi, information = separation(gaps, t, counts, radii, a)
        # Independent checks against full-matrix divergences at the profiled phase.
        psi_check, _ = separation(checks, t, counts, radii, a)
        tq, q = pair_weights(times)
        offsets = -np.angle(np.exp(2j * checks[:, None] * tq) @ q) / 2
        for h, value, offset in zip(checks, psi_check, offsets):
            kl, bhatt = matrix_divergences(t, h, offset)
            np.testing.assert_allclose(kl, value / 2, rtol=1e-9, atol=1e-10)
            assert bhatt <= value / 8 + 1e-10, "Bhattacharyya distance must not exceed Psi/8"
        small = 1e-5
        np.testing.assert_allclose(separation(small, t, counts, radii, a)[0] / small**2, information, rtol=1e-9)
        if name == "Regular" and psi[-1] > 1e-20:
            raise AssertionError("The regular schedule must have an exact alias at the domain diameter.")
        sharp, sharp_gap = risk_lower_bound(t, counts, radii, a, DOMAIN, grid_size=GRID_SIZE)
        pinsker = gaps**2 * (1 - np.minimum(1, np.sqrt(psi) / 2)) / 4
        index = int(np.argmax(pinsker))
        kappa_low, kappa_high = design_bounds(t, counts, radii, a, DOMAIN, intervals=4096)
        certificate = pair_certificate(t, counts, radii, a, DOMAIN)
        for i in plotted:
            curves.append((name, gaps[i], psi[i] / 2, float(tv_bound(psi[i]))))
        summaries.append((name, *times, N_PER_TIME, EPSILON, DAMPING, NOISE_VARIANCE, DIAMETER,
                          information, certificate, kappa_low, kappa_high, GRID_SIZE,
                          sharp_gap, sharp, gaps[index], pinsker[index]))
        at_pi[name] = float(separation(np.pi, t, counts, radii, a)[0]) / 2
        color, line, marker, label = STYLE[name]
        positive = psi[plotted] > 0
        left.plot(gaps[plotted][positive], psi[plotted][positive] / 2, lw=1.35, ls=line, color=color,
                  marker=marker, ms=3.6, mec="white", mew=.5, markevery=(96, 256),
                  label=f"{label} ({times[0]:g}, {times[1]:g}, {times[2]:g})")
        right.plot(information, sharp, marker=marker, ms=5.6, color=color, mec="white", mew=.6, ls="none", zorder=4)
        right.plot(information, pinsker[index], marker=marker, ms=5.2, mfc="white", mec=color, mew=1.0,
                   ls="none", zorder=3)
        offset = {"Regular": (0, -9), "Near alias": (0, -9), "Nonuniform": (0, 9)}[name]
        right.annotate(label, xy=(information, sharp), xytext=offset, textcoords="offset points",
                       ha="center", va="center", fontsize=fs.SMALL_SIZE + .2)

    # a: closest-law divergence on a logarithmic scale; exact aliases lie below the axis.
    floor = 2e-3
    left.set(xlabel=r"Rate difference $h$ (rad per time unit)", ylabel=r"Closest-law KL, $\Psi(h)/2$ (nats)",
             xlim=(0, DIAMETER), ylim=(floor, 900), yscale="log")
    left.set_xticks(*PI_TICKS)
    left.set_yticks([1e-2, 1e-1, 1, 10, 100])
    left.minorticks_off()
    left.legend(loc="lower left", bbox_to_anchor=(.085, .03), handlelength=3.4, borderaxespad=0)
    left.annotate("", xy=(np.pi, at_pi["Nonuniform"]), xytext=(np.pi, at_pi["Near alias"]),
                  arrowprops=dict(arrowstyle="<|-|>", color=fs.MUTED, lw=.6, mutation_scale=5, shrinkA=2.5, shrinkB=1.5))
    left.text(np.pi * 1.035, 1.1, f"{round(at_pi['Nonuniform'] / at_pi['Near alias'], -2):,.0f}-fold", va="center",
              fontsize=fs.SMALL_SIZE + .2)
    left.annotate("exact alias,\n" + r"$\Psi=0$", xy=(DIAMETER, floor), xytext=(-10, 17), textcoords="offset points",
                  ha="right", va="center", fontsize=fs.SMALL_SIZE + .2, linespacing=1.1,
                  arrowprops=dict(arrowstyle="-|>", color=fs.SLATE, lw=.6, mutation_scale=5, shrinkA=1, shrinkB=1.5))
    fs.panel(left, "a", "Phase-profiled separation", dx=-30)

    # b: local information against the two risk bounds.
    right.set(xlabel=r"Effective information $I_e$", ylabel="Lower bound on squared rate error",
              yscale="log", xlim=(41, 63), ylim=(6e-4, 60))
    right.set_yticks([1e-3, 1e-2, 1e-1, 1, 10])
    right.minorticks_off()
    keys = [Line2D([], [], marker="o", ms=5, mfc=fc, mec=fs.SLATE, mew=.9, ls="none", label=lbl)
            for fc, lbl in [(fs.SLATE, "Theorem 2"), ("white", "Pinsker-based")]]
    right.legend(handles=keys, loc="center left", bbox_to_anchor=(.03, .47), handletextpad=.2, borderaxespad=0)
    fs.panel(right, "b", "Local information and risk bounds", dx=-30)

    # d: pairwise decomposition of the separation (nonuniform schedule).
    tq, q = pair_weights(TIMES["Nonuniform"])
    pairs_rows = []
    pair_styles = [((0, 1), fs.GREEN, "-", "Times 0 & 0.29", "Visits at 0 and 0.29"),
                   ((1, 2), fs.ORANGE, (0, (3.2, 1.3, 1.1, 1.3)), "Times 0.29 & 0.73", "Visits at 0.29 and 0.73"),
                   ((0, 2), fs.PURPLE, (0, (4, 1.8)), "Times 0 & 0.73", "Visits at 0 and 0.73")]
    fine = gaps[plotted]
    total_lower = np.zeros_like(fine)
    psi_nonuniform, _ = separation(fine, *design(TIMES["Nonuniform"]))
    sensors.plot(fine, psi_nonuniform / 2, color=fs.BLUE, lw=1.35, label=r"$\Psi(h)/2$")
    for (k, l), color, line, label, legend in pair_styles:
        contribution = q[k] * q[l] * np.sin(fine * (tq[l] - tq[k]))**2 / q.sum()
        total_lower += contribution
        sensors.plot(fine, contribution / 2, color=color, ls=line, lw=1.35, label=legend)
        pairs_rows += [(label, h, c / 2) for h, c in zip(fine, contribution)]
    assert np.all(total_lower <= psi_nonuniform + 1e-9), "The pair sum must not exceed Psi."
    sensors.set(xlim=(0, DIAMETER), ylim=(0, 250), xlabel=r"Rate difference $h$ (rad per time unit)",
                ylabel="Contribution to KL (nats)")
    sensors.set_xticks(*PI_TICKS)
    sensors.set_yticks([0, 100, 200])
    handles, labels = sensors.get_legend_handles_labels()
    order = [0, 1, 3, 2]
    sensors.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
                   bbox_to_anchor=(.015, 1.0), handlelength=2.6, borderaxespad=0)
    fs.panel(sensors, "d", "Pairwise decomposition, nonuniform schedule", dx=-30)

    # c: axes of the rates 0 and pi at three times. Only orientation is shown; lengths are common.
    canvas = fig.add_axes([0, 0, 1, 1], zorder=-1)
    canvas.set(xlim=(0, 180), ylim=(112, 0))
    canvas.axis("off")
    canvas.text(2.9, 65.2, "c", fontsize=fs.LABEL_SIZE, fontweight="bold", va="baseline")
    canvas.text(13.5, 65.2, "Axes of two candidate rates", fontsize=fs.TITLE_SIZE, va="baseline")
    geometry_rows = []
    reach = 9.5
    for i, time in enumerate((0.0, .29, 1.0)):
        x, y = 24.0 + 26.0 * i, 86.5
        for omega, color, width, line in [(0, fs.SLATE, 2.6, "-"), (np.pi, fs.VERMILLION, 1.3, (0, (3.2, 1.6)))]:
            angle = omega * time
            dx, dy = reach * np.cos(angle), -reach * np.sin(angle)
            canvas.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=width, ls=line,
                        solid_capstyle="round", dash_capstyle="butt")
            geometry_rows.append((time, omega, angle % np.pi))
        canvas.text(x, 73.5, f"$t={time:g}$", ha="center", va="center", fontsize=fs.BASE_SIZE)
        angle = abs(np.arctan2(np.sin(2 * np.pi * time), np.cos(2 * np.pi * time))) * 90 / np.pi
        if angle > 1e-8:
            canvas.add_patch(Arc((x, y), 9.0, 9.0, angle=0, theta1=-angle, theta2=0, color=fs.MUTED, lw=.6))
        canvas.text(x, 99.5, rf"$\Delta\theta={angle:.1f}^\circ$" if angle > 1e-8 else r"$\Delta\theta=0^\circ$",
                    ha="center", va="center", fontsize=fs.BASE_SIZE)
    proxy = [Line2D([], [], color=fs.SLATE, lw=2.6, label=r"$\omega=0$"),
             Line2D([], [], color=fs.VERMILLION, lw=1.3, ls=(0, (3.2, 1.6)), label=r"$\omega=\pi$")]
    canvas.legend(handles=proxy, loc="center", bbox_to_anchor=(50.0 / 180, 1 - 107.0 / 112), ncols=2,
                  handlelength=2.4, columnspacing=1.8, fontsize=fs.BASE_SIZE)
    export_csv(data_dir / "figure-2-axes.csv", ["time", "rate", "axis_angle_mod_pi_radians"], geometry_rows)
    export_csv(data_dir / "figure-2-pairs.csv", ["pair_of_times", "rate_gap", "pair_contribution_nats"], pairs_rows)
    fs.save(fig, figure_dir / "main-02-separation.pdf",
            "Phase-profiled separation, risk bounds and pairwise decomposition")
    plt.close(fig)
    export_csv(data_dir / "figure-2-curves.csv", ["schedule", "rate_gap", "profiled_KL_nats", "tv_bound"], curves)
    export_csv(data_dir / "figure-2-summary.csv",
               ["schedule", "time_1", "time_2", "time_3", "n_per_time", "epsilon", "lambda", "noise_variance",
                "rate_domain_diameter", "effective_information", "pair_certificate", "kappa_lower",
                "kappa_upper", "risk_grid_points", "theorem2_maximizing_gap", "theorem2_risk_bound",
                "pinsker_maximizing_gap", "pinsker_risk_bound"], summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    for row in create_figure(parser.parse_args().output_dir):
        print(f"{row[0]:10s}  I_e={row[9]:.4f}  I_W={row[10]:.4g}  kappa=[{row[11]:.5g},{row[12]:.5g}]  "
              f"Thm2={row[15]:.6g} at h={row[14]:.4f}  Pinsker={row[17]:.6g} at h={row[16]:.4f}")
