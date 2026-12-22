"""What the RPE1 covariance axis reports, and how its rotation relates to G1 and cycle duration.

B0  channel identity from the trajectories (component 1 = Cdt1, component 0 = Geminin)
B1  covariance axis versus the direction of mean progression; variance along that direction;
    a common-path (time-warping) model in which cells differ only in pace
B2  dense axis slopes, G1 and cycle durations in the 9 untreated acquisitions;
    across-acquisition association, within-acquisition strata, template-versus-pace
    counterfactuals and the time-rescaling calibration

Run from the reproduction directory:  python rpe1-biology/biology.py
Outputs are written to rpe1-biology/results/. Seeds are fixed below.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from common import (RESULTS, UNTREATED, FRAMES_PER_HOUR, axial_slope, bootstrap_counts, cdt1_drop, cdt1_peak,
                    complex_matrix, cycle_hours, dense_axes, geminin_onset, load_groups,
                    ols_slope, weighted_moments, wrap180, write_csv)

SEED = 20261201
BOOT = 2000
WINDOW = 73                       # six hours at 5-min frames, as in the replays
STARTS = (0, 6, 12, 24)           # window origins (frames): 0, 30, 60 and 120 min
THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
B1_FRAMES = np.arange(12, 121)    # ages 1-10 h
B1_MIN_FRAMES = 124               # tracks long enough for ages 0-10 h plus the velocity stencil
VELOCITY_HALF = 3                 # +-15 min central difference for the mean velocity
SERIES = {g: ("early" if g <= "0603" else "late") for g in UNTREATED}
S_GRID = np.linspace(0, 2, 801)


# --------------------------------------------------------------------------- B0
def channel_identity(groups):
    """Mean of each component on normalized cycle time (20 bins) in the untreated cohort."""
    rows = []
    tracks = [t for g in UNTREATED for t in groups[g].values()]
    bins = 20
    sums = np.zeros((bins, 2))
    for t in tracks:
        phase = np.minimum((np.arange(len(t)) / len(t) * bins).astype(int), bins - 1)
        for b in range(bins):
            sums[b] += t[phase == b].mean(axis=0)
    means = sums / len(tracks)
    for b in range(bins):
        rows.append(dict(cycle_fraction_low=b / bins, cycle_fraction_high=(b + 1) / bins,
                         component0_mean=means[b, 0], component1_mean=means[b, 1]))
    # Cdt1 is high in G1 and degraded at S entry; Geminin accumulates from S to M.
    peak1 = (np.argmax(means[:, 1]) + .5) / bins
    rise0 = np.flatnonzero(means[:, 0] > .5)[0] / bins
    late0 = means[-4:, 0].mean()
    late1 = means[-6:-1, 1].mean()
    summary = dict(component1_peak_cycle_fraction=peak1, component0_half_rise_cycle_fraction=rise0,
                   component0_mean_last_20pct=late0, component1_mean_late=late1, tracks=len(tracks))
    return rows, summary


# --------------------------------------------------------------------------- B1
def axis_tangent_curves(z):
    """Axis angle, tangent angle, their difference, eigengap/trace and tangent variance share."""
    mean = z.mean(axis=0)
    centred = z - mean
    moment = np.mean(centred**2, axis=0)
    spread = np.mean(np.abs(centred)**2, axis=0)
    frames = B1_FRAMES
    axis = np.degrees(np.angle(moment[frames]) / 2)
    velocity = mean[frames + VELOCITY_HALF] - mean[frames - VELOCITY_HALF]
    tangent = np.degrees(np.angle(velocity))
    # Variance along the unit tangent u: (|c|^2 + Re(c^2 conj(u)^2)) / 2 averaged over cells.
    u2 = np.exp(-2j * np.angle(velocity))
    along = (spread[frames] + np.real(moment[frames] * u2)) / 2
    return dict(axis=axis, tangent=tangent, difference=wrap180(axis - tangent),
                gap=np.abs(moment[frames]) / spread[frames], tangent_share=along / spread[frames],
                speed=np.abs(velocity) / (2 * VELOCITY_HALF / FRAMES_PER_HOUR))


def bootstrap_alignment(z, rng):
    counts = bootstrap_counts(rng, len(z), BOOT)
    moment, spread = weighted_moments(z, counts)
    mean = (counts @ z) / counts.sum(axis=1, keepdims=True)
    frames = B1_FRAMES
    axis = np.degrees(np.angle(moment[:, frames]) / 2)
    velocity = mean[:, frames + VELOCITY_HALF] - mean[:, frames - VELOCITY_HALF]
    tangent = np.degrees(np.angle(velocity))
    difference = np.abs(wrap180(axis - tangent))
    u2 = np.exp(-2j * np.angle(velocity))
    share = (spread[:, frames] + np.real(moment[:, frames] * u2)) / 2 / spread[:, frames]
    return np.median(difference, axis=1), np.median(share, axis=1)


def phase_of_age(age, g1, cycle):
    """Two-segment pace: age/G1 during G1, then 1 + (age - G1)/(cycle - G1)."""
    age = np.asarray(age, float)
    return np.where(age <= g1, age / g1, 1 + (age - g1) / np.maximum(cycle - g1, 1e-6))


def common_path(tracks, g1s, cycles):
    """Mean reporter path on the two-segment phase grid (the template of the warping model)."""
    total = np.zeros((len(S_GRID), 2))
    for t, g, c in zip(tracks, g1s, cycles):
        phase = phase_of_age(np.arange(len(t)) / FRAMES_PER_HOUR, g, c)
        total[:, 0] += np.interp(S_GRID, phase, t[:, 0])
        total[:, 1] += np.interp(S_GRID, phase, t[:, 1])
    return total / len(tracks)


def warped_population(path, g1s, cycles, ages):
    phase = phase_of_age(ages[None, :], np.asarray(g1s)[:, None], np.asarray(cycles)[:, None])
    return np.interp(phase, S_GRID, path[:, 0]) + 1j * np.interp(phase, S_GRID, path[:, 1])


# --------------------------------------------------------------------------- B2
def markers(track):
    values = {f"geminin_onset_{thr:.1f}": geminin_onset(track, thr) for thr in THRESHOLDS}
    values["cdt1_peak"] = cdt1_peak(track)
    values["cdt1_drop"] = cdt1_drop(track)
    values["cycle"] = cycle_hours(track)
    return values


def slope_bootstrap(z, rng, resamples=BOOT):
    """Branch-free axial-regression rate of the dense axis and its whole-track bootstrap.

    Returns (rate, bootstrap rates, eigengap/trace by frame, OLS slope of unwrapped angles).
    """
    theta, gap = dense_axes(z)
    centred = z - z.mean(axis=0)
    rate = axial_slope(np.mean(centred**2, axis=0), np.mean(np.abs(centred)**2, axis=0))
    counts = bootstrap_counts(rng, len(z), resamples)
    moment, spread = weighted_moments(z, counts)
    rates = axial_slope(moment, spread)
    return rate, rates, gap, ols_slope(theta)


_PERMUTATIONS = {}


def permutations(n):
    if n not in _PERMUTATIONS:
        _PERMUTATIONS[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    return _PERMUTATIONS[n]


def ranks(values):
    """Average ranks (ties share their mean rank)."""
    from scipy.stats import rankdata
    return rankdata(values)


def permutation_correlation(x, y):
    """Pearson and Spearman correlation with exact two-sided permutation p values (n <= 9)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rx = ranks(x)
    ry = ranks(y)
    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float(a @ b / math.sqrt((a @ a) * (b @ b)))
    pearson, spearman = corr(x, y), corr(rx, ry)
    perms = permutations(len(x))
    yc = y - y.mean(); xc = x - x.mean()
    ryc = ry - ry.mean(); rxc = rx - rx.mean()
    p_all = yc[perms] @ xc / math.sqrt((xc @ xc) * (yc @ yc))
    s_all = ryc[perms] @ rxc / math.sqrt((rxc @ rxc) * (ryc @ ryc))
    tol = 1e-12
    return dict(pearson=pearson, pearson_p=float(np.mean(np.abs(p_all) >= abs(pearson) - tol)),
                spearman=spearman, spearman_p=float(np.mean(np.abs(s_all) >= abs(spearman) - tol)))


def regression(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    xc = x - x.mean()
    beta = float(xc @ (y - y.mean()) / (xc @ xc))
    alpha = float(y.mean() - beta * x.mean())
    residual = y - alpha - beta * x
    se = math.sqrt(residual @ residual / (n - 2) / (xc @ xc))
    from scipy.stats import t as student
    q = student.ppf(.975, n - 2)
    return dict(intercept=alpha, slope=beta, slope_se=se, slope_low=beta - q * se, slope_high=beta + q * se)


def rescaled_rate(moment, spread, scale, start=6, frames=WINDOW):
    """Window rate of a population whose cells all progress `scale` times slower.

    Stretching every trajectory in time by `scale` maps the population at age t onto the
    original population at age t/scale, so its moments are those at t/scale exactly; the
    moments between 5-min frames are interpolated linearly. moment, spread: (..., F).
    """
    ages = (start + np.arange(frames)) / FRAMES_PER_HOUR
    original = np.arange(np.shape(moment)[-1]) / FRAMES_PER_HOUR
    def interp(values):
        values = np.atleast_2d(values)
        return np.array([np.interp(ages / scale, original, row) for row in values])
    m = interp(np.real(moment)) + 1j * interp(np.imag(moment))
    s = interp(spread)
    rates = axial_slope(m, s)
    return float(rates[0]) if np.ndim(moment) == 1 else rates


def population_rate(z):
    centred = z - z.mean(axis=0)
    return axial_slope(np.mean(centred**2, axis=0), np.mean(np.abs(centred)**2, axis=0))


def main():
    rng = np.random.default_rng(SEED)
    groups = load_groups()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # B0 ------------------------------------------------------------------
    identity_rows, identity = channel_identity(groups)
    write_csv(RESULTS / "channel-identity.csv", identity_rows)
    print("Channel identity:", {k: round(v, 3) for k, v in identity.items()})

    # Per-track markers ----------------------------------------------------
    marker_rows = []
    per_group_markers = {}
    for g in (*UNTREATED, "drug"):
        values = []
        for track_id, t in groups[g].items():
            m = markers(t)
            values.append(m)
            marker_rows.append(dict(group=g, track=track_id, frames=len(t), **m))
        per_group_markers[g] = values
    write_csv(RESULTS / "track-markers.csv", marker_rows)

    # B1 ------------------------------------------------------------------
    b1_rows, b1_curves = [], []
    for g in (*UNTREATED, "drug"):
        tracks = [t for t in groups[g].values() if len(t) >= B1_MIN_FRAMES]
        z = complex_matrix(tracks, B1_MIN_FRAMES)
        curves = axis_tangent_curves(z)
        med_diff, med_share = bootstrap_alignment(z, rng)
        early = (B1_FRAMES <= 72)
        b1_rows.append(dict(group=g, tracks=len(z), excluded_short=len(groups[g]) - len(z),
                            median_abs_axis_minus_tangent_deg=float(np.median(np.abs(curves["difference"]))),
                            ci_low=float(np.quantile(med_diff, .025)), ci_high=float(np.quantile(med_diff, .975)),
                            median_abs_difference_1_6h=float(np.median(np.abs(curves["difference"][early]))),
                            median_abs_difference_6_10h=float(np.median(np.abs(curves["difference"][~early]))),
                            median_tangent_variance_share=float(np.median(curves["tangent_share"])),
                            share_ci_low=float(np.quantile(med_share, .025)),
                            share_ci_high=float(np.quantile(med_share, .975)),
                            median_major_axis_share=float(np.median((1 + curves["gap"]) / 2))))
        for i, f in enumerate(B1_FRAMES):
            b1_curves.append(dict(group=g, frame=int(f), age_h=f / FRAMES_PER_HOUR,
                                  axis_deg=curves["axis"][i], tangent_deg=curves["tangent"][i],
                                  axis_minus_tangent_deg=curves["difference"][i], gap=curves["gap"][i],
                                  tangent_variance_share=curves["tangent_share"][i],
                                  mean_speed_per_h=curves["speed"][i]))
    write_csv(RESULTS / "axis-tangent-summary.csv", b1_rows)
    write_csv(RESULTS / "axis-tangent-curves.csv", b1_curves)

    # B2: dense slopes per acquisition and window --------------------------
    slope_rows, dense_rows = [], []
    boot_store = {}
    for g in (*UNTREATED, "drug"):
        tracks = list(groups[g].values())
        for start in STARTS:
            z = complex_matrix(tracks, WINDOW, start=start)
            slope, boots, gap, ols = slope_bootstrap(z, rng)
            theta, _ = dense_axes(z)
            boot_store[g, start] = boots
            slope_rows.append(dict(group=g, series=SERIES.get(g, "drug"), start_frame=start,
                                   tracks=len(z), excluded_short=len(tracks) - len(z), slope_deg_h=slope,
                                   ci_low=float(np.quantile(boots, .025)), ci_high=float(np.quantile(boots, .975)),
                                   ols_unwrapped_slope_deg_h=ols,
                                   boot_sd=float(boots.std(ddof=1)), min_gap=float(gap.min()),
                                   mean_gap=float(gap.mean()),
                                   max_abs_residual_deg=float(np.max(np.abs(
                                       theta - np.polyval(np.polyfit(np.arange(WINDOW) / 12, theta, 1),
                                                          np.arange(WINDOW) / 12))))))
        # Dense 5-min axis over 0-10 h for figures and the rescaling calibration.
        z = complex_matrix(tracks, B1_MIN_FRAMES)
        theta, gap = dense_axes(z)
        for f in range(B1_MIN_FRAMES):
            dense_rows.append(dict(group=g, frame=f, age_h=f / FRAMES_PER_HOUR, axis_unwrapped_deg=theta[f], gap=gap[f]))
    write_csv(RESULTS / "dense-slopes.csv", slope_rows)
    write_csv(RESULTS / "dense-axes.csv", dense_rows)

    # B2: acquisition summaries and correlations ---------------------------
    acq_rows = []
    for g in (*UNTREATED, "drug"):
        values = per_group_markers[g]
        row = dict(group=g, series=SERIES.get(g, "drug"), tracks=len(values))
        for key in values[0]:
            arr = np.array([v[key] for v in values], float)
            arr = arr[np.isfinite(arr)]
            row[f"{key}_median"] = float(np.median(arr))
            row[f"{key}_iqr"] = float(np.subtract(*np.quantile(arr, [.75, .25])))
            row[f"{key}_cv"] = float(arr.std(ddof=1) / arr.mean())
            row[f"{key}_missing"] = len(values) - len(arr)
        main = next(r for r in slope_rows if r["group"] == g and r["start_frame"] == 6)
        row.update(slope_from_frame6=main["slope_deg_h"], slope_ci_low=main["ci_low"], slope_ci_high=main["ci_high"])
        acq_rows.append(row)
    write_csv(RESULTS / "acquisition-summary.csv", acq_rows)

    corr_rows = []
    untreated = [r for r in acq_rows if r["group"] in UNTREATED]
    for start in STARTS:
        slopes = [next(r["slope_deg_h"] for r in slope_rows if r["group"] == g and r["start_frame"] == start)
                  for g in UNTREATED]
        for key in [f"geminin_onset_{thr:.1f}" for thr in THRESHOLDS] + ["cdt1_peak", "cdt1_drop", "cycle"]:
            for stat in ("median", "cv"):
                x = [r[f"{key}_{stat}"] for r in untreated]
                res = permutation_correlation(x, slopes)
                reg = regression(x, slopes)
                corr_rows.append(dict(start_frame=start, marker=key, statistic=stat, n_acquisitions=9, **res,
                                      regression_slope_deg_h_per_unit=reg["slope"], regression_se=reg["slope_se"],
                                      regression_low=reg["slope_low"], regression_high=reg["slope_high"]))
    # Within each acquisition series (early: 0303-0603; late: 0607-0611)
    for series in ("early", "late"):
        members = [g for g in UNTREATED if SERIES[g] == series]
        slopes = [next(r["slope_deg_h"] for r in slope_rows if r["group"] == g and r["start_frame"] == 6) for g in members]
        x = [next(r["geminin_onset_0.3_median"] for r in acq_rows if r["group"] == g) for g in members]
        res = permutation_correlation(x, slopes)
        corr_rows.append(dict(start_frame=6, marker=f"geminin_onset_0.3 within {series} series", statistic="median",
                              n_acquisitions=len(members), **res, regression_slope_deg_h_per_unit=np.nan,
                              regression_se=np.nan, regression_low=np.nan, regression_high=np.nan))
    write_csv(RESULTS / "acquisition-correlations.csv", corr_rows)

    # Series contrast with track-bootstrap uncertainty ---------------------
    contrast = {}
    for series in ("early", "late"):
        members = [g for g in UNTREATED if SERIES[g] == series]
        contrast[series] = np.mean([boot_store[g, 6] for g in members], axis=0)
    diff = contrast["early"] - contrast["late"]
    point_early = np.mean([next(r["slope_deg_h"] for r in slope_rows if r["group"] == g and r["start_frame"] == 6)
                           for g in UNTREATED if SERIES[g] == "early"])
    point_late = np.mean([next(r["slope_deg_h"] for r in slope_rows if r["group"] == g and r["start_frame"] == 6)
                          for g in UNTREATED if SERIES[g] == "late"])
    g1_early = np.mean([r["geminin_onset_0.3_median"] for r in untreated if r["series"] == "early"])
    g1_late = np.mean([r["geminin_onset_0.3_median"] for r in untreated if r["series"] == "late"])

    # Within-acquisition G1 strata --------------------------------------------
    strata_rows = []
    for g in UNTREATED:
        tracks = list(groups[g].values())
        g1 = np.array([geminin_onset(t) for t in tracks])
        cuts = np.nanquantile(g1, [0, 1 / 3, 2 / 3, 1])
        # Tertile membership uses half-open bins so that no track is counted twice.
        tertile = np.digitize(g1, cuts[1:3], right=True)
        for j in range(3):
            chosen = [t for t, x, k in zip(tracks, g1, tertile) if np.isfinite(x) and k == j]
            chosen_g1 = np.array([x for x, k in zip(g1, tertile) if np.isfinite(x) and k == j])
            z = complex_matrix(chosen, WINDOW, start=6)
            slope, boots, gap, ols = slope_bootstrap(z, rng)
            zz = complex_matrix(chosen, B1_MIN_FRAMES)
            curves = axis_tangent_curves(zz)
            strata_rows.append(dict(group=g, series=SERIES[g], g1_tertile=j + 1, g1_low=cuts[j], g1_high=cuts[j + 1],
                                    tracks=len(z), mean_g1=float(chosen_g1.mean()), median_g1=float(np.median(chosen_g1)),
                                    slope_deg_h=slope, ols_unwrapped_slope_deg_h=ols, ci_low=float(np.quantile(boots, .025)),
                                    ci_high=float(np.quantile(boots, .975)), mean_gap=float(gap.mean()),
                                    median_tangent_variance_share=float(np.median(curves["tangent_share"][B1_FRAMES <= 78])),
                                    median_abs_axis_minus_tangent_deg=float(np.median(np.abs(curves["difference"][B1_FRAMES <= 78])))))
    write_csv(RESULTS / "within-acquisition-strata.csv", strata_rows)
    # Within-acquisition association: per acquisition, OLS of stratum slope on stratum mean G1.
    within_rows = []
    for g in UNTREATED:
        rows = [r for r in strata_rows if r["group"] == g]
        x = np.array([r["mean_g1"] for r in rows]); y = np.array([r["slope_deg_h"] for r in rows])
        coefficient = float(np.polyfit(x, y, 1)[0])
        within_rows.append(dict(group=g, series=SERIES[g], coefficient_deg_h_per_h_g1=coefficient,
                                fastest_minus_slowest_tertile=float(y[0] - y[2]),
                                g1_difference_h=float(x[2] - x[0])))
    coefficients = np.array([r["coefficient_deg_h_per_h_g1"] for r in within_rows])
    from scipy.stats import t as student
    half = student.ppf(.975, len(coefficients) - 1) * coefficients.std(ddof=1) / math.sqrt(len(coefficients))
    within_rows.append(dict(group="mean over 9 acquisitions", series="", coefficient_deg_h_per_h_g1=float(coefficients.mean()),
                            fastest_minus_slowest_tertile=float(np.mean([r["fastest_minus_slowest_tertile"] for r in within_rows])),
                            g1_difference_h=float(np.mean([r["g1_difference_h"] for r in within_rows]))))
    within_rows.append(dict(group="95% t interval (8 df)", series="", coefficient_deg_h_per_h_g1=f"{coefficients.mean() - half:.3f} to {coefficients.mean() + half:.3f}",
                            fastest_minus_slowest_tertile=f"{int(np.sum(coefficients > 0))} of 9 positive",
                            g1_difference_h=""))
    write_csv(RESULTS / "within-acquisition-association.csv", within_rows)

    # Template (common path) model and counterfactuals ------------------------
    ages = (6 + np.arange(WINDOW)) / FRAMES_PER_HOUR
    model = {}
    template_rows = []
    for g in (*UNTREATED, "drug"):
        tracks = [t for t in groups[g].values() if len(t) >= WINDOW + 6]
        g1 = np.array([geminin_onset(t) for t in tracks])
        cyc = np.array([cycle_hours(t) for t in tracks])
        keep = np.isfinite(g1) & (g1 < cyc)
        tracks = [t for t, k in zip(tracks, keep) if k]
        g1, cyc = g1[keep], cyc[keep]
        path = common_path(tracks, g1, cyc)
        observed_z = complex_matrix(tracks, WINDOW, start=6)
        warped_z = warped_population(path, g1, cyc, ages)
        observed, gap = dense_axes(observed_z)
        warped, wgap = dense_axes(warped_z)
        model[g] = dict(path=path, g1=g1, cycle=cyc)
        template_rows.append(dict(group=g, tracks=len(tracks), excluded_no_onset=int((~keep).sum()),
                                  observed_slope=population_rate(observed_z), warp_only_slope=population_rate(warped_z),
                                  median_abs_observed_minus_warp_deg=float(np.median(np.abs(wrap180(observed - warped)))),
                                  observed_mean_gap=float(gap.mean()), warp_mean_gap=float(wgap.mean())))
    write_csv(RESULTS / "common-path-model.csv", template_rows)

    cf_rows = []
    matrix = np.zeros((len(UNTREATED), len(UNTREATED)))
    for i, a in enumerate(UNTREATED):
        for j, b in enumerate(UNTREATED):
            matrix[i, j] = population_rate(warped_population(model[a]["path"], model[b]["g1"], model[b]["cycle"], ages))
            cf_rows.append(dict(path_from=a, pace_from=b, warp_only_slope=matrix[i, j]))
    write_csv(RESULTS / "path-pace-counterfactuals.csv", cf_rows)
    grand = matrix.mean()
    path_effect = matrix.mean(axis=1) - grand
    pace_effect = matrix.mean(axis=0) - grand
    interaction = matrix - grand - path_effect[:, None] - pace_effect[None, :]
    ss = dict(path=len(UNTREATED) * float(path_effect @ path_effect),
              pace=len(UNTREATED) * float(pace_effect @ pace_effect),
              interaction=float(np.sum(interaction**2)))
    # Series-level decomposition of the observed early-late slope gap within the model.
    early = [UNTREATED.index(g) for g in UNTREATED if SERIES[g] == "early"]
    late = [UNTREATED.index(g) for g in UNTREATED if SERIES[g] == "late"]
    path_gap = float(matrix[np.ix_(early, early + late)].mean() - matrix[np.ix_(late, early + late)].mean())
    pace_gap = float(matrix[np.ix_(early + late, early)].mean() - matrix[np.ix_(early + late, late)].mean())

    # Time-rescaling calibration from the pooled untreated dense axis -----------
    calib_rows = []
    # Ages up to 10.3 h cover every rescaled window with scale >= 0.65.
    references = {"pooled untreated": [t for g in UNTREATED for t in groups[g].values()],
                  "0303 control": list(groups["0303"].values())}
    # A slower population (scale >= 1) needs each track only up to age 6.5 h; a faster one needs
    # it up to 6.5/scale h. Each scale uses every track long enough for it, because the few
    # fastest-cycling cells move the population axis appreciably (in 0303 the four tracks shorter
    # than 10.3 h shift the 0.5-6.5 h rate by about 1 deg/h).
    for reference, chosen in references.items():
        for scale in (0.8, 0.9, 1.0, 1.1, 1.25, 1.33, 1.5, 1.9, 2.0):
            frames_needed = int(math.ceil((6 + WINDOW - 1) / min(scale, 1.0) - 1e-9)) + 2
            z = complex_matrix(chosen, frames_needed)
            centred = z - z.mean(axis=0)
            point_moment, point_spread = np.mean(centred**2, axis=0), np.mean(np.abs(centred)**2, axis=0)
            counts = bootstrap_counts(rng, len(z), 500)
            moment, spread = weighted_moments(z, counts)
            values = rescaled_rate(moment, spread, scale)
            calib_rows.append(dict(reference=reference, pace_scale=scale, tracks=len(z),
                                   excluded_short=len(chosen) - len(z),
                                   predicted_slope_deg_h=rescaled_rate(point_moment, point_spread, scale),
                                   ci_low=float(np.quantile(values, .025)), ci_high=float(np.quantile(values, .975))))
    write_csv(RESULTS / "time-rescaling-calibration.csv", calib_rows)

    summary = dict(identity=identity, series_slope_early=point_early, series_slope_late=point_late,
                   series_difference=point_early - point_late,
                   series_difference_ci=(float(np.quantile(diff, .025)), float(np.quantile(diff, .975))),
                   g1_early=g1_early, g1_late=g1_late, ss=ss, path_gap=path_gap, pace_gap=pace_gap,
                   within_coefficient_mean=float(coefficients.mean()),
                   within_coefficient_ci=(float(coefficients.mean() - half), float(coefficients.mean() + half)),
                   within_coefficient_positive=int(np.sum(coefficients > 0)))
    import json
    (RESULTS / "biology-summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
