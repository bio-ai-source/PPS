"""RPE1-calibrated three-visit design benchmark (RPE1-calibrated three-visit benchmark, Supplementary Note 5).

The anisotropy at each visit is taken from the 358-track untreated RPE1 cohort
(eigengap/trace of the FUCCI covariance in the six-hour window that starts 30 min
after the cycle origin), so the per-cell information matches the archived data
rather than the r/a = 0.18-0.20 of the OU benchmark. Time unit = 6 h; the first and
last visits are at 0 and 6 h and the middle visit lies on the 5-min lattice; the rate
domain is +-90 deg/h (W = 3 pi rad per unit time). Rules choose the middle visit from
the profile only; the Gaussian trials use a separate seed.

    python design-benchmark/rpe1_calibrated.py
"""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
sys.path.insert(0, str(HERE))
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.lines import Line2D     # noqa: E402
import figstyle as fs                   # noqa: E402
import criteria as cr                   # noqa: E402
from replay import TEST, complex_tracks, dense, load_labels   # noqa: E402

RESULTS = HERE / "results"
SEED_B = 20261129
REPS = 5000
BUDGETS = (25, 50, 100)
FRAMES = 72                              # 5-min frames per 6-h unit
W = 3 * np.pi                            # 90 deg/h in rad per 6-h unit
WIDTH = 2 * W
REMOTE = np.pi                           # 30 deg/h
GRID = 1537                              # same rate spacing as the four-visit benchmark
ZZ_GRID = 9217                           # h grid on [0, 6 pi] that contains 2 Delta = 2 pi exactly
TO_DEG_H = 180 / np.pi / 6
RULES = ("Equal visits", "Shifted (2 h 35 min)", "Unweighted window", "Unweighted window mirror",
         "PowerCHORD", "PowerCHORD mirror", "Saunders geometric", "Targeted PPS",
         "PPS-risk (LE)", "PPS-risk (MSE)")


def profile():
    tracks, _ = load_labels(TEST, "test")
    z = complex_tracks(tracks, sorted(tracks), 85)
    angle, gap = dense(z[:, 6:6 + FRAMES + 1])
    return angle, gap


def visit_times(j):
    return np.array([0.0, j / FRAMES, 1.0])


def per_cell(gap, j):
    r = gap[[0, j, FRAMES]]
    return r, 4 * r**2 / ((1 - r) * (1 + r))


def select(gap):
    js = np.arange(1, FRAMES)
    rows = {}
    peaks = np.array([cr.unweighted_peak(visit_times(j), REMOTE, WIDTH, 4097) for j in js])
    best = js[np.isclose(peaks, peaks.min(), rtol=1e-9, atol=1e-12)]
    first = int(best.min())
    pc = np.array([cr.powerchord_score(visit_times(j), REMOTE / np.pi, WIDTH / np.pi, 6001) for j in js])
    pbest = js[np.isclose(pc, pc.max(), rtol=1e-9, atol=1e-12)]
    pfirst = int(pbest.min())
    x, _, _, _ = cr.saunders_optimal_base(3, REMOTE / np.pi, WIDTH / np.pi)
    t_mid = cr.saunders_times(x, 3)[1]
    minpsi = np.array([cr.remote_min_psi(visit_times(j), per_cell(gap, j)[1], REMOTE, WIDTH)[0] for j in js])
    records = {}
    for j in js:
        q1 = per_cell(gap, j)[1]
        hs, vs = cr.local_minima(visit_times(j), q1, WIDTH, ZZ_GRID)
        zz = dict(zip(BUDGETS, cr.zz_large_error_scales(visit_times(j), q1, WIDTH, REMOTE, BUDGETS, ZZ_GRID)))
        records[j] = (hs, vs, zz, cr.information(visit_times(j), q1))
    for n in BUDGETS:
        le = {j: records[j][2][n] for j in js}
        mse = {j: cr.risk_from_minima(records[j][0], records[j][1], records[j][3], WIDTH, REMOTE, n)[2] for j in js}
        rows[n] = {"Equal visits": 36, "Shifted (2 h 35 min)": 31, "Unweighted window": first,
                   "Unweighted window mirror": FRAMES - first, "PowerCHORD": pfirst,
                   "PowerCHORD mirror": FRAMES - pfirst,
                   "Saunders geometric": int(np.clip(round(FRAMES * t_mid), 1, FRAMES - 1)),
                   "Targeted PPS": int(js[np.argmax(minpsi)]),
                   "PPS-risk (LE)": int(min(js, key=lambda j: (le[j], j))),
                   "PPS-risk (MSE)": int(min(js, key=lambda j: (mse[j], j)))}
    meta = dict(unweighted_tied=[int(j) for j in best], powerchord_tied=[int(j) for j in pbest],
                saunders_base=x, saunders_middle_time=float(t_mid), seed=SEED_B, W=W, remote=REMOTE)
    return rows, records, meta


def fit(z, times, weights):
    rates = np.linspace(-W, W, GRID)
    spacing = rates[1] - rates[0]
    kernel = np.exp(-2j * times[:, None] * rates) * weights[:, None]
    out = []
    for start in range(0, len(z), 150):
        scores = np.abs(z[start:start + 150] @ kernel)
        maxima = scores.max(axis=1)
        ix = (scores >= maxima[:, None] - (1e-12 * maxima)[:, None]).argmax(axis=1)
        est = rates[ix]
        rows = np.flatnonzero((ix > 0) & (ix < GRID - 1))
        cross = ix[rows]
        if len(rows):
            left, center, right = (scores[rows, cross + d] for d in (-1, 0, 1))
            est[rows] += np.clip((left - right) / (2 * (left + right - 2 * center)), -.5, .5) * spacing
        out.extend(est)
    return np.array(out)


def wilson(hits, count):
    p, z = hits / count, norm.ppf(.975)
    denom = 1 + z**2 / count
    middle = (p + z**2 / (2 * count)) / denom
    radius = z / denom * np.sqrt(p * (1 - p) / count + z**2 / (4 * count**2))
    return middle - radius, middle + radius


def simulate(gap, rows):
    seeds = np.random.SeedSequence(SEED_B).spawn(len(BUDGETS))
    aggregate, contrasts, trial_rows = [], [], []
    for b, n in enumerate(BUDGETS):
        rng = np.random.default_rng(seeds[b])
        truth = rng.uniform(-W, W, REPS)
        phase = rng.uniform(0, np.pi, REPS)
        u = np.sqrt(rng.chisquare(n, size=(REPS, 3)))
        v = rng.standard_normal((REPS, 3))
        w = rng.chisquare(n - 1, size=(REPS, 3))
        est, failed = {}, {}
        for rule in RULES:
            j = rows[n][rule]
            times = visit_times(j)
            r, _ = per_cell(gap, j)
            aniso = (((1 + r) * u**2 - (1 - r) * (v**2 + w)) / 2 + 1j * np.sqrt(1 - r**2) * u * v) / n
            z = aniso * np.exp(2j * (phase[:, None] + truth[:, None] * times))
            est[rule] = fit(z, times, r / (1 - r**2))
            error = (est[rule] - truth) * TO_DEG_H
            failed[rule] = (np.abs(error) >= 30 - 1e-9).astype(float)
            hits = int(failed[rule].sum())
            lo, hi = wilson(hits, REPS)
            aggregate.append(dict(cells_per_visit=n, rule=rule, middle_frame=j,
                                  middle_time_h=round(j * 5 / 60, 4), trials=REPS, large_errors=hits,
                                  large_error_rate=hits / REPS, wilson_low=lo, wilson_high=hi,
                                  mse_deg2_h2=float(np.mean(error**2)),
                                  mse_mcse=float(np.std(error**2, ddof=1) / np.sqrt(REPS)),
                                  median_abs_error_deg_h=float(np.median(np.abs(error)))))
        for left in ("Targeted PPS", "PPS-risk (LE)", "PPS-risk (MSE)", "PPS-risk (MSE, ZZ)"):
            if left not in RULES:
                continue
            for right in RULES:
                if right in ("Targeted PPS", "PPS-risk (LE)", "PPS-risk (MSE)", "PPS-risk (MSE, ZZ)"):
                    continue
                d_le = failed[left] - failed[right]
                d_se = ((est[left] - truth) * TO_DEG_H)**2 - ((est[right] - truth) * TO_DEG_H)**2
                contrasts.append(dict(cells_per_visit=n, pps_rule=left, baseline=right,
                                      same_schedule=rows[n][left] == rows[n][right],
                                      large_error_difference=float(d_le.mean()),
                                      large_error_mcse=float(d_le.std(ddof=1) / np.sqrt(REPS)),
                                      mse_difference=float(d_se.mean()),
                                      mse_difference_mcse=float(d_se.std(ddof=1) / np.sqrt(REPS))))
        for i in range(REPS):
            trial_rows.append([n, i, truth[i] * TO_DEG_H] + [est[rule][i] * TO_DEG_H for rule in RULES])
    with gzip.open(RESULTS / "config-b-trials.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cells_per_visit", "replicate", "truth_deg_h", *RULES])
        writer.writerows(trial_rows)
    return aggregate, contrasts


def save_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


STYLES = {"Equal visits": (fs.SLATE, (0, (4, 2)), "s", True),
          "Shifted (2 h 35 min)": (fs.SLATE, "-", "s", False),
          "Unweighted window": (fs.PURPLE, "-", "D", True),
          "Unweighted window mirror": (fs.GREEN, (0, (5, 1.5, 1.2, 1.5)), "D", False),
          "PowerCHORD": (fs.ORANGE, (0, (3, 1.4)), "^", True),
          "PowerCHORD mirror": (fs.ORANGE, (0, (1, 1.2)), "^", False),
          "Saunders geometric": (fs.SKY, (0, (5, 1.5)), "<", True),
          "Targeted PPS": (fs.BLUE, (0, (2.2, 1.2)), "o", False),
          "PPS-risk (LE)": (fs.BLUE, (0, (6, 1.5, 1, 1.5)), "h", True),
          "PPS-risk (MSE)": (fs.BLUE, "-", "o", True)}


def draw(gap, angle, aggregate, rows, target, floor=None):
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 70 * fs.MM))
    a0 = fs.place(fig, 12, 8, 44, 34)
    a1 = fs.place(fig, 72, 8, 44, 34)
    a2 = fs.place(fig, 132, 8, 44, 34)
    hours = np.arange(FRAMES + 1) * 5 / 60
    a0.plot(hours, gap, color=fs.INK, lw=1)
    a0.set_xlabel("Hours after window start")
    a0.set_ylabel("Covariance anisotropy r/a")
    a0.set_ylim(0, 1)
    a0.set_xlim(0, 6)
    a0.set_xticks([0, 2, 4, 6])
    used = {}
    for rule in RULES:
        j = rows[100][rule]
        used.setdefault(j, []).append(rule)
    for k, (j, rules) in enumerate(sorted(used.items())):
        color, _, marker, filled = STYLES[rules[0]]
        a0.plot(j * 5 / 60, gap[j], marker=marker, color=color, mfc=color if filled else "white",
                mec=color, ms=3.6, ls="none", zorder=4)
    fs.panel(a0, "a", "Anisotropy profile; middle visits", dx=-24, dy=6)
    x = np.arange(len(BUDGETS))
    offsets = np.linspace(-.28, .28, len(RULES))
    for ax, metric in ((a1, "large_error_rate"), (a2, "mse_deg2_h2")):
        if floor:
            key = "floor_large_error" if metric == "large_error_rate" else "floor_mse_deg2_h2"
            yf = np.array([f[key] for f in sorted(floor, key=lambda f: f["cells_per_visit"])])
            yf = yf * (100 if metric == "large_error_rate" else 1)
            ax.fill_between(x, -10 if metric == "large_error_rate" else 1e-6, yf, color=fs.WASH, lw=0, zorder=0)
            ax.plot(x, yf, color=fs.FAINT, lw=.8, zorder=1)
        for j, rule in enumerate(RULES):
            sel = sorted((a for a in aggregate if a["rule"] == rule), key=lambda a: a["cells_per_visit"])
            y = np.array([a[metric] for a in sel])
            color, pattern, marker, filled = STYLES[rule]
            if metric == "large_error_rate":
                y = y * 100
                lo = np.array([a["wilson_low"] for a in sel]) * 100
                hi = np.array([a["wilson_high"] for a in sel]) * 100
                ax.errorbar(x + offsets[j], y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], ls="none",
                            color=color, elinewidth=.6, capsize=1.2, capthick=.6)
            ax.plot(x + offsets[j], y, ls=pattern, marker=marker, color=color, lw=.9, ms=3.2,
                    mfc=color if filled else "white", mec=color if not filled else "white",
                    mew=.7 if not filled else .4, clip_on=False, zorder=4)
        ax.set_xticks(x, [str(n) for n in BUDGETS])
        ax.set_xlim(-.45, len(BUDGETS) - .55)
        ax.set_xlabel("Cells per visit")
    a1.set_ylabel("Rate errors >= 30 deg/h (%)")
    a1.set_ylim(-1.5, 70)
    a2.set_yscale("log")
    a2.set_ylabel("Mean squared error (deg/h)^2")
    fs.panel(a1, "b", "Large errors", dx=-26, dy=6)
    fs.panel(a2, "c", "Mean squared error", dx=-26, dy=6)
    handles = [Line2D([], [], ls=STYLES[r][1], marker=STYLES[r][2], color=STYLES[r][0], lw=.9, ms=3.2,
                      mfc=STYLES[r][0] if STYLES[r][3] else "white",
                      mec=STYLES[r][0] if not STYLES[r][3] else "white", label=r) for r in RULES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .0), ncols=5, columnspacing=1.2,
               fontsize=fs.SMALL_SIZE)
    fs.save(fig, target.with_suffix(".pdf"), "RPE1-calibrated design benchmark")
    fig.savefig(target.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    angle, gap = profile()
    rows, records, meta = select(gap)
    selection = []
    for n in BUDGETS:
        for rule in RULES:
            j = rows[n][rule]
            r, c = per_cell(gap, j)
            q = n * c
            times = visit_times(j)
            ple = float(np.exp(records[j][2][n]))
            ple_int, _, mse = cr.risk_from_minima(records[j][0], records[j][1], records[j][3], WIDTH, REMOTE, n)
            bound_le, _ = cr.zz_large_error(times, q, WIDTH, REMOTE, 1.0, ZZ_GRID, rigorous=True)
            selection.append(dict(rule=rule, cells_per_visit=n, middle_frame=j, middle_time_h=j * 5 / 60,
                                  r_over_a=json.dumps([round(float(x), 4) for x in r]),
                                  min_remote_psi=cr.remote_min_psi(times, q, REMOTE, WIDTH)[0],
                                  psi_at_60deg_h=float(cr.psi_curves(np.array([2 * np.pi]), times, q)[0]),
                                  local_information=float(cr.information(times, q)),
                                  predicted_P_LE=ple, predicted_P_LE_interior=ple_int,
                                  predicted_mse_deg2_h2=mse * TO_DEG_H**2,
                                  bound_P_LE=bound_le,
                                  bound_mse_deg2_h2=cr.zz_mse_bound(times, q, WIDTH, 1.0, ZZ_GRID) * TO_DEG_H**2,
                                  unweighted_peak=cr.unweighted_peak(times, REMOTE, WIDTH)))
    save_rows(RESULTS / "config-b-selected.csv", selection)
    floor = []
    for n in BUDGETS:
        bounds = []
        for j in range(1, FRAMES):
            q = n * per_cell(gap, j)[1]
            bounds.append((cr.zz_large_error(visit_times(j), q, WIDTH, REMOTE, 1.0, ZZ_GRID, rigorous=True)[0],
                           cr.zz_mse_bound(visit_times(j), q, WIDTH, 1.0, ZZ_GRID) * TO_DEG_H**2, j))
        le_best = min(bounds, key=lambda b: b[0])
        ms_best = min(bounds, key=lambda b: b[1])
        floor.append(dict(cells_per_visit=n, floor_large_error=le_best[0], floor_large_error_frame=le_best[2],
                          floor_mse_deg2_h2=ms_best[1], floor_mse_frame=ms_best[2]))
    save_rows(RESULTS / "config-b-lower-bound-floor.csv", floor)
    aggregate, contrasts = simulate(gap, rows)
    save_rows(RESULTS / "config-b-performance.csv", aggregate)
    save_rows(RESULTS / "config-b-paired-contrasts.csv", contrasts)
    # Proxy calibration across distinct middle visits.
    proxy = []
    for n in BUDGETS:
        sub = {}
        for s in selection:
            if s["cells_per_visit"] == n:
                sub.setdefault(s["middle_frame"], s)
        sims = {a["middle_frame"]: a for a in aggregate if a["cells_per_visit"] == n}
        xs = list(sub.values())
        proxy.append(dict(cells_per_visit=n, schedules=len(xs),
                          spearman_large_error=spearmanr([s["predicted_P_LE"] for s in xs],
                                                         [sims[s["middle_frame"]]["large_error_rate"] for s in xs]).statistic,
                          spearman_mse=spearmanr([s["predicted_mse_deg2_h2"] for s in xs],
                                                 [sims[s["middle_frame"]]["mse_deg2_h2"] for s in xs]).statistic))
    save_rows(RESULTS / "config-b-proxy-rank-correlation.csv", proxy)
    # Per-cell information relative to the four-visit OU benchmark (planning values).
    t_a = np.array([0, 1, 2, 3]) / 3
    r_a = cr.ou_radii(t_a, .18, .9)
    c_a = 4 * r_a**2 / (1 - r_a**2)
    _, c_b = per_cell(gap, 36)
    def unit(x):
        return 4 * x**2 / (1 - x**2)
    meta.update(gap_profile=[float(g) for g in gap], axis_deg=[float(a) for a in angle],
                config_a_equal_r=[float(x) for x in r_a], config_b_equal_r=[float(x) for x in gap[[0, 36, 72]]],
                mean_info_per_cell_config_a=float(c_a.mean()), mean_info_per_cell_config_b=float(c_b.mean()),
                info_ratio_b_over_a=float(c_b.mean() / c_a.mean()),
                min_gap_config_b=float(gap.min()), info_ratio_r05_vs_r020=float(unit(.5) / unit(.2)),
                info_ratio_r05_vs_r018=float(unit(.5) / unit(.18)), selected={str(n): rows[n] for n in BUDGETS})
    (RESULTS / "config-b-meta.json").write_text(json.dumps(meta, indent=1))
    draw(gap, angle, aggregate, rows, RESULTS / "fig-config-b", floor)
    print(json.dumps({str(n): rows[n] for n in BUDGETS}, indent=1))
    for a in aggregate:
        print(f"n={a['cells_per_visit']:3d} {a['rule']:26s} j={a['middle_frame']:2d} LE={a['large_error_rate']*100:6.2f}% "
              f"MSE={a['mse_deg2_h2']:9.2f}")
    print("info ratio B/A:", meta["info_ratio_b_over_a"])


if __name__ == "__main__":
    main()
