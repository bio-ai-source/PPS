"""Drug-treated RPE1 cohort: what the covariance axis shows, and which snapshot design can tell.

D1  cycle and G1 markers, drug versus untreated control (acquisition 0303, the adjacent date)
D2  dense axis angle and anisotropy, axial-regression rates over several windows
D3  time-rescaling prediction for a uniform slowing of the control
D4  planning: per-cell angular information by age, phase-profiled separation (PPS) per cell
    for equal, shifted, unweighted-window, PPS-control and PPS-drug three-visit designs,
    and the cells per visit that the TV cap and the Neyman-Pearson oracle require
D5  simulated achievable cells (moment-arc rate sets on resampled drug tracks)
D6  destructive replay with disjoint draws from the 73 drug tracks (24 cells per visit)
D7  two-condition comparison: set of rate differences, drug minus control

Run from the reproduction directory: python rpe1-biology/drug.py
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.stats import mannwhitneyu, norm

from common import (PAPER, RESULTS, FRAMES_PER_HOUR, axial_slope, bootstrap_counts, cdt1_drop, cdt1_peak,
                    complex_matrix, cycle_hours, dense_axes, gaussian_information, geminin_onset,
                    load_groups, per_cell_information, weighted_moments, write_csv)

sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
from replay import accepts, moment_arcs  # noqa: E402  (read-only reuse of the archived replay)

SEED = 20261202
ALPHA = 0.05
START = 6                                  # window origin: frame 6, 30 min after division
SPAN = 72                                  # six-hour window
RIVAL = 60.0                               # equal-visit alias (deg/h) for visits 3 h apart
BAND = np.arange(30.0, 180.0 + 1e-9, 0.25) # rival gaps for the alias question (deg/h)
SIGN_BAND = np.arange(10.0, 180.0 + 1e-9, 0.25)  # rival gaps for the sign question (deg/h)
CANDIDATES = np.arange(-90.0, 90.0 + 1e-9, 0.25)
TV_TARGET = -4 * math.log(1 - (0.8 - ALPHA)**2)      # Psi giving alpha + d(h) = 0.8
NP_TARGET = (norm.ppf(1 - ALPHA) + norm.ppf(0.8))**2   # Psi giving NP power 0.8 (Gaussian approx.)
FIXED = {"Equal (0, 3, 6 h)": (0, 36, 72), "Shifted (0, 2 h 35, 6 h)": (0, 31, 72)}


# --------------------------------------------------------------------------- helpers
def psi_per_cell(frames, q1, gaps_deg):
    """Phase-profiled separation per cell, Psi(h)/n, for visit frames and per-cell q at those frames."""
    t = np.asarray(frames, float) / FRAMES_PER_HOUR
    q = np.asarray(q1, float)
    h = np.deg2rad(np.atleast_1d(gaps_deg))[:, None]
    numerator = np.zeros(len(h))
    for k in range(len(t)):
        for l in range(k):
            numerator += 2 * q[k] * q[l] * np.sin(h[:, 0] * (t[k] - t[l]))**2
    modulus = np.abs(np.exp(2j * h * t[None, :]) @ q)
    return numerator / (q.sum() + modulus)


def local_information(frames, q1):
    t = np.asarray(frames, float) / FRAMES_PER_HOUR
    q = np.asarray(q1, float)
    centre = np.dot(q, t) / q.sum()
    return float(np.dot(q, (t - centre)**2))        # rad^-2 h^2 per cell; I_e = n times this


def design_search(q_profile, weighted=True, band=None):
    """Best (0, f2, f3) on the 5-min grid for the band criterion; q_profile indexed by window frame."""
    best, best_score = None, -np.inf
    t_all = np.arange(SPAN + 1) / FRAMES_PER_HOUR
    h = np.deg2rad(BAND if band is None else band)
    phasors = np.exp(2j * h[:, None] * t_all[None, :])        # (band, frames)
    for f2 in range(2, SPAN - 1):
        f3 = np.arange(f2 + 2, SPAN + 1)
        if weighted:
            q = np.stack([np.full(len(f3), q_profile[0]), np.full(len(f3), q_profile[f2]), q_profile[f3]], axis=1)
            # Psi(h) = (q+ - |sum q e^{2iht}|)/2 is fine here (no cancellation at |h| >= 30 deg/h).
            z = (q[:, 0][None, :] * phasors[:, [0]] + q[:, 1][None, :] * phasors[:, [f2]]
                 + q[:, 2][None, :] * phasors[:, f3])
            score = np.min((q.sum(axis=1)[None, :] - np.abs(z)) / 2, axis=0)
        else:
            z = (phasors[:, [0]] + phasors[:, [f2]] + phasors[:, f3]) / 3
            score = np.min(1 - np.abs(z), axis=0)
        j = int(np.argmax(score))
        if score[j] > best_score + 1e-12:
            best_score, best = score[j], (0, f2, int(f3[j]))
    return best, float(best_score)


def angle_arcs(values, alpha):
    """Delta-method arcs for the axis angle of each row of complex coordinates.

    With m the centred complex second moment and o_i = Im(c_i^2 exp(-i arg m)), the axis
    estimate arg(m)/2 has standard error sd(o)/(2 |m| sqrt(n)). The arc is the estimate
    +- z_{1-alpha/2} times that error, or the whole axial circle if this reaches pi/2.
    Unlike the Wald ellipse of the archived replay (`moment_arcs`), which also uses the
    variance of |m| and covers the whole circle when the moment's magnitude is uncertain,
    this uses only the angular component.
    """
    centred = values - values.mean(axis=1, keepdims=True)
    square = centred**2
    moment = square.mean(axis=1)
    orthogonal = np.imag(square * np.exp(-1j * np.angle(moment))[:, None])
    n = values.shape[1]
    se = orthogonal.std(axis=1, ddof=1) / (2 * np.abs(moment) * math.sqrt(n))
    half = norm.ppf(1 - alpha / 2) * se
    return np.angle(moment) / 2, np.where(half >= np.pi / 2, np.pi / 2, half)


ARCS = {"moment ellipse (Wald)": moment_arcs, "angle delta method": angle_arcs}


def simulate_sets(z_by_frame, frames, n, trials, rng, replace=True, method="moment ellipse (Wald)"):
    """Rate-set inclusion of the candidate grid for repeated three-visit snapshot experiments.

    z_by_frame: (tracks, frames) complex coordinates indexed by absolute frame. With replace
    the n cells of each visit are drawn with replacement, independently across visits; without
    replacement each trial partitions 3n distinct tracks among the visits (destructive sampling).
    Each visit's arc has level alpha/3 (Bonferroni) and the rate set is the exact projection of
    the archived replay over an unknown common phase. Returns a boolean array (trials, candidates).
    """
    tracks = len(z_by_frame)
    times = np.asarray(frames, float) / FRAMES_PER_HOUR
    out = np.zeros((trials, len(CANDIDATES)), dtype=bool)
    rates = np.deg2rad(CANDIDATES)
    arcs = ARCS[method]
    for lo in range(0, trials, 256):
        size = min(256, trials - lo)
        if replace:
            ids = rng.integers(tracks, size=(size, 3, n))
        else:
            order = np.argsort(rng.random((size, tracks)), axis=1)[:, :3 * n]
            ids = order.reshape(size, 3, n)
        centres, radii = [], []
        for slot, frame in enumerate(frames):
            c, r = arcs(z_by_frame[ids[:, slot], START + frame], ALPHA / 3)
            centres.append(c); radii.append(r)
        centres = np.column_stack(centres); radii = np.column_stack(radii)
        out[lo:lo + size] = accepts(centres, radii, times, rates)
    return out


def span_rate(tracks, frames):
    """Dense axial-regression rate of a cohort over the span of a design (window frames)."""
    z = complex_matrix(tracks, START + frames[-1] + 1)[:, START + frames[0]:START + frames[-1] + 1]
    centred = z - z.mean(axis=0)
    return axial_slope(np.mean(centred**2, 0), np.mean(np.abs(centred)**2, 0))


def set_bounds(sets):
    """Smallest and largest candidate rate in each set (nan for an empty set)."""
    any_rate = sets.any(axis=1)
    low = np.where(any_rate, CANDIDATES[np.argmax(sets, axis=1)], np.nan)
    high = np.where(any_rate, CANDIDATES[len(CANDIDATES) - 1 - np.argmax(sets[:, ::-1], axis=1)], np.nan)
    return low, high


def index_of(rate):
    return int(np.argmin(np.abs(CANDIDATES - rate)))


def contains_difference(drug_sets, control_sets, difference):
    """True where some control rate v has v + difference in the drug set (grid arithmetic)."""
    shift = int(round(difference / 0.25))
    out = np.zeros(len(drug_sets), dtype=bool)
    m = len(CANDIDATES)
    if abs(shift) >= m:
        return out
    if shift >= 0:
        out = np.any(control_sets[:, :m - shift] & drug_sets[:, shift:], axis=1)
    else:
        out = np.any(control_sets[:, -shift:] & drug_sets[:, :m + shift], axis=1)
    return out


def main():
    rng = np.random.default_rng(SEED)
    groups = load_groups()
    RESULTS.mkdir(parents=True, exist_ok=True)
    drug = list(groups["drug"].values())
    control = list(groups["0303"].values())
    early_series = [t for g in ("0303", "0403", "0503", "0603") for t in groups[g].values()]
    summary = {}

    # D1 markers ------------------------------------------------------------
    marker_rows = []
    for name, fn in (("cycle_h", cycle_hours), ("geminin_onset_0.3_h", geminin_onset),
                     ("cdt1_peak_h", cdt1_peak), ("cdt1_drop_h", cdt1_drop)):
        values = {}
        for label, tracks in (("drug", drug), ("0303 control", control), ("early series", early_series)):
            arr = np.array([fn(t) for t in tracks], float)
            values[label] = arr[np.isfinite(arr)]
        boots = {k: np.median(rng.choice(v, size=(4000, len(v))), axis=1) for k, v in values.items()}
        for label in ("0303 control", "early series"):
            ratio = boots["drug"] / boots[label]
            marker_rows.append(dict(marker=name, comparison=f"drug vs {label}",
                                    drug_median=float(np.median(values["drug"])),
                                    drug_ci_low=float(np.quantile(boots["drug"], .025)),
                                    drug_ci_high=float(np.quantile(boots["drug"], .975)),
                                    reference_median=float(np.median(values[label])),
                                    reference_ci_low=float(np.quantile(boots[label], .025)),
                                    reference_ci_high=float(np.quantile(boots[label], .975)),
                                    median_ratio=float(np.median(values["drug"]) / np.median(values[label])),
                                    ratio_ci_low=float(np.quantile(ratio, .025)), ratio_ci_high=float(np.quantile(ratio, .975)),
                                    mann_whitney_p=float(mannwhitneyu(values["drug"], values[label]).pvalue),
                                    n_drug=len(values["drug"]), n_reference=len(values[label])))
    write_csv(RESULTS / "drug-markers.csv", marker_rows)

    # D2 dense axis and anisotropy -----------------------------------------
    frames_10h = 124
    zd = complex_matrix(drug, frames_10h)
    zc = complex_matrix(control, frames_10h)
    curve_rows = []
    bands = {}
    for label, z in (("drug", zd), ("0303 control", zc)):
        theta, gap = dense_axes(z)
        counts = bootstrap_counts(rng, len(z), 2000)
        moment, spread = weighted_moments(z, counts)
        boot_theta = np.degrees(np.unwrap(np.angle(moment), axis=1) / 2)
        boot_theta += 180 * np.round((theta[None, 12] - boot_theta[:, [12]]) / 180)   # common branch at 1 h
        boot_gap = np.abs(moment) / spread
        bands[label] = (theta, gap, boot_theta, boot_gap)
        for f in range(frames_10h):
            curve_rows.append(dict(group=label, frame=f, age_h=f / FRAMES_PER_HOUR, axis_deg=theta[f],
                                   axis_ci_low=float(np.quantile(boot_theta[:, f], .025)),
                                   axis_ci_high=float(np.quantile(boot_theta[:, f], .975)),
                                   gap=gap[f], gap_ci_low=float(np.quantile(boot_gap[:, f], .025)),
                                   gap_ci_high=float(np.quantile(boot_gap[:, f], .975))))
    write_csv(RESULTS / "drug-dense-curves.csv", curve_rows)

    rate_rows = []
    rate_boots = {}
    for (a, b) in ((6, 78), (6, 54), (12, 60), (0, 72)):
        for label, tracks in (("drug", drug), ("0303 control", control)):
            z = complex_matrix(tracks, b + 1)[:, a:b + 1]
            centred = z - z.mean(axis=0)
            point = axial_slope(np.mean(centred**2, 0), np.mean(np.abs(centred)**2, 0))
            counts = bootstrap_counts(rng, len(z), 2000)
            moment, spread = weighted_moments(z, counts)
            boots = axial_slope(moment, spread)
            rate_boots[label, a, b] = boots
            _, gap = dense_axes(z)
            rate_rows.append(dict(group=label, start_h=a / 12, end_h=b / 12, tracks=len(z), rate_deg_h=point,
                                  ci_low=float(np.quantile(boots, .025)), ci_high=float(np.quantile(boots, .975)),
                                  q25=float(np.quantile(boots, .25)), q75=float(np.quantile(boots, .75)),
                                  min_gap=float(gap.min()), mean_gap=float(gap.mean())))
    write_csv(RESULTS / "drug-rates.csv", rate_rows)

    # D3 uniform-slowing prediction (exact time rescaling of the control population) ---------
    # All 358 control tracks have at least 85 frames (7 h), enough for every scale >= 1 below.
    zc85 = complex_matrix(control, 85)
    centred = zc85 - zc85.mean(axis=0)
    moment_c, spread_c = np.mean(centred**2, 0), np.mean(np.abs(centred)**2, 0)
    counts = bootstrap_counts(rng, len(zc85), 1000)
    bm, bs = weighted_moments(zc85, counts)
    ratios = {"cycle": next(r for r in marker_rows if r["marker"] == "cycle_h" and r["comparison"] == "drug vs 0303 control")["median_ratio"],
              "G1": next(r for r in marker_rows if r["marker"] == "geminin_onset_0.3_h" and r["comparison"] == "drug vs 0303 control")["median_ratio"]}
    original = np.arange(85) / FRAMES_PER_HOUR
    def rescaled(m, s, scale, a, b):
        ages = np.arange(a, b + 1) / FRAMES_PER_HOUR
        mm = np.interp(ages / scale, original, m.real) + 1j * np.interp(ages / scale, original, m.imag)
        ss = np.interp(ages / scale, original, s)
        return axial_slope(mm, ss)
    pred_rows = []
    for basis, scale in ratios.items():
        for (a, b) in ((6, 78), (12, 60)):
            point = rescaled(moment_c, spread_c, scale, a, b)
            boots = np.array([rescaled(m, s, scale, a, b) for m, s in zip(bm, bs)])
            observed = next(r for r in rate_rows if r["group"] == "drug" and r["start_h"] == a / 12 and r["end_h"] == b / 12)
            drug_boots = rate_boots["drug", a, b]
            pred_rows.append(dict(basis=basis, scale=scale, start_h=a / 12, end_h=b / 12,
                                  predicted_rate_deg_h=point, ci_low=float(np.quantile(boots, .025)),
                                  ci_high=float(np.quantile(boots, .975)), observed_drug_rate=observed["rate_deg_h"],
                                  observed_ci_low=observed["ci_low"], observed_ci_high=observed["ci_high"],
                                  bootstrap_fraction_drug_above_prediction=float(np.mean(drug_boots > point))))
    write_csv(RESULTS / "drug-uniform-slowing.csv", pred_rows)

    # D4 information profiles and designs -------------------------------------------
    window = START + np.arange(SPAN + 1)
    zdw = complex_matrix(drug, START + SPAN + 1)
    zcw = complex_matrix(control, START + SPAN + 1)
    profiles = {}
    info_rows = []
    for label, z in (("drug", zdw), ("0303 control", zcw)):
        q_emp = per_cell_information(z[:, window])
        _, gap = dense_axes(z[:, window])
        q_gauss = gaussian_information(gap)
        boots = []
        for _ in range(300):
            pick = rng.integers(len(z), size=len(z))
            boots.append(per_cell_information(z[pick][:, window]))
        boots = np.array(boots)
        profiles[label] = q_emp
        for i, f in enumerate(window):
            info_rows.append(dict(group=label, frame=int(f), age_h=f / 12, window_time_h=i / 12,
                                  per_cell_information=q_emp[i], ci_low=float(np.quantile(boots[:, i], .025)),
                                  ci_high=float(np.quantile(boots[:, i], .975)), gaussian_equivalent=q_gauss[i], gap=gap[i]))
    write_csv(RESULTS / "information-profiles.csv", info_rows)


    designs = dict(FIXED)
    window_best, _ = design_search(profiles["drug"], weighted=False)
    pps_control, _ = design_search(profiles["0303 control"], weighted=True)
    pps_drug, _ = design_search(profiles["drug"], weighted=True)
    designs["Unweighted window"] = window_best
    designs["PPS, control weights"] = pps_control
    designs["PPS, drug weights"] = pps_drug
    # The sign question (does the treatment turn more slowly than control?) is local: its rival
    # lies about 10-20 deg/h away, so the band must start at the effect size, not at 30 deg/h.
    pps_sign, _ = design_search(profiles["drug"], weighted=True, band=SIGN_BAND)
    designs["PPS, drug weights, rivals from 10 deg/h"] = pps_sign
    summary["designs"] = {k: list(v) for k, v in designs.items()}

    # Dense references over each design's own span (the estimand of that design).
    spans = {name: dict(drug=span_rate(drug, frames), control=span_rate(control, frames))
             for name, frames in designs.items()}
    span_rows = []
    for name, frames in designs.items():
        boots = {}
        for label, tracks in (("drug", drug), ("control", control)):
            z = complex_matrix(tracks, START + frames[-1] + 1)[:, START + frames[0]:START + frames[-1] + 1]
            counts = bootstrap_counts(rng, len(z), 2000)
            moment, spread = weighted_moments(z, counts)
            boots[label] = axial_slope(moment, spread)
        difference = boots["drug"] - boots["control"]
        span_rows.append(dict(design=name, span_start_age_h=(START + frames[0]) / 12, span_end_age_h=(START + frames[-1]) / 12,
                              drug_rate=spans[name]["drug"], drug_ci_low=float(np.quantile(boots["drug"], .025)),
                              drug_ci_high=float(np.quantile(boots["drug"], .975)),
                              control_rate=spans[name]["control"], control_ci_low=float(np.quantile(boots["control"], .025)),
                              control_ci_high=float(np.quantile(boots["control"], .975)),
                              difference=spans[name]["drug"] - spans[name]["control"],
                              difference_ci_low=float(np.quantile(difference, .025)),
                              difference_ci_high=float(np.quantile(difference, .975)),
                              bootstrap_fraction_difference_positive=float(np.mean(difference > 0))))
    write_csv(RESULTS / "drug-span-rates.csv", span_rows)

    def cells_for(target, value):
        return math.inf if value <= 1e-9 else math.ceil(target / value)

    design_rows = []
    for name, frames in designs.items():
        q = profiles["drug"][list(frames)]
        at_rival = float(psi_per_cell(frames, q, RIVAL)[0])
        band = psi_per_cell(frames, q, BAND)
        qc = profiles["0303 control"][list(frames)]
        design_rows.append(dict(design=name, visit_1_h=frames[0] / 12, visit_2_h=frames[1] / 12, visit_3_h=frames[2] / 12,
                                visit_ages_h=" ".join(f"{(START + f) / 12:.2f}" for f in frames),
                                drug_q_visit1=q[0], drug_q_visit2=q[1], drug_q_visit3=q[2],
                                drug_psi_per_cell_at_60=at_rival, drug_band_min_psi_per_cell=float(band.min()),
                                drug_band_argmin_deg_h=float(BAND[np.argmin(band)]),
                                drug_local_information_per_cell=local_information(frames, q),
                                control_psi_per_cell_at_60=float(psi_per_cell(frames, qc, RIVAL)[0]),
                                control_band_min_psi_per_cell=float(psi_per_cell(frames, qc, BAND).min()),
                                cells_tv_cap_80=cells_for(TV_TARGET, at_rival),
                                cells_np_oracle_80=cells_for(NP_TARGET, at_rival),
                                cells_np_oracle_80_band=cells_for(NP_TARGET, float(band.min())),
                                drug_span_rate=spans[name]["drug"], control_span_rate=spans[name]["control"]))

    zdrug = complex_matrix(drug, START + SPAN + 1)
    zctrl = complex_matrix(control, START + SPAN + 1)

    def events(sets, drug_rate, control_rate):
        keep = sets[:, index_of(drug_rate)]
        minus = sets[:, index_of(drug_rate - RIVAL)]
        plus = sets[:, index_of(drug_rate + RIVAL)]
        low, _ = set_bounds(sets)
        slower = keep & (low > control_rate)           # every compatible rate turns more slowly than control
        return dict(reference_retained=float(keep.mean()),
                    retain_and_exclude_minus60=float((keep & ~minus).mean()),
                    retain_and_exclude_plus60=float((keep & ~plus).mean()),
                    retain_and_exclude_both=float((keep & ~minus & ~plus).mean()),
                    retain_and_all_rates_above_control=float(slower.mean()),
                    median_set_width_deg_h=float(np.median(sets.sum(axis=1) * 0.25)),
                    full_domain_sets=float(np.mean(sets.all(axis=1))),
                    empty_sets=float(np.mean(~sets.any(axis=1))))

    # D5 simulated achievable counts (cells drawn with replacement from the 73 drug tracks) -----
    budgets = (6, 12, 24, 48, 96, 192, 384, 768)
    achievable_rows = []
    for method in ARCS:
        for name, frames in designs.items():
            curve = []
            for n in budgets:
                sets = simulate_sets(zdrug, frames, n, 2000, rng, replace=True, method=method)
                result = events(sets, spans[name]["drug"], spans[name]["control"])
                curve.append(result["retain_and_exclude_minus60"])
                achievable_rows.append(dict(arc_method=method, design=name, cells_per_visit=n, trials=2000,
                                            drug_span_rate=spans[name]["drug"], **result))
            curve = np.array(curve)
            hit = np.flatnonzero(curve >= 0.8)
            if len(hit) == 0:
                cells = math.inf
            elif hit[0] == 0:
                cells = budgets[0]
            else:
                j = hit[0]
                x0, x1 = math.log(budgets[j - 1]), math.log(budgets[j])
                cells = math.exp(x0 + (0.8 - curve[j - 1]) / (curve[j] - curve[j - 1]) * (x1 - x0))
            key = "cells_simulated_80_" + ("moment_ellipse" if method.startswith("moment") else "angle_delta")
            for row in design_rows:
                if row["design"] == name:
                    row[key] = cells
    write_csv(RESULTS / "drug-design-achievable.csv", achievable_rows)
    write_csv(RESULTS / "drug-designs.csv", design_rows)

    # D6 destructive replay: each trial partitions 72 of the 73 drug tracks among three visits -----
    replay_rows = []
    destructive = {}
    for method in ARCS:
        for name, frames in designs.items():
            sets = simulate_sets(zdrug, frames, 24, 5000, rng, replace=False, method=method)
            destructive[method, name] = sets
            replay_rows.append(dict(arc_method=method, design=name, cells_per_visit=24, trials=5000,
                                    distinct_tracks_per_trial=72, drug_span_rate=spans[name]["drug"],
                                    control_span_rate=spans[name]["control"],
                                    **events(sets, spans[name]["drug"], spans[name]["control"])))
    write_csv(RESULTS / "drug-destructive-replay.csv", replay_rows)

    # D7 two-condition comparison with snapshots of both conditions ---------------------------------
    two_rows = []
    for method in ARCS:
        for name, frames in designs.items():
            control_sets = simulate_sets(zctrl, frames, 100, 5000, rng, replace=False, method=method)
            drug_sets = destructive[method, name]
            delta = spans[name]["drug"] - spans[name]["control"]
            true_d = contains_difference(drug_sets, control_sets, delta)
            accel = contains_difference(drug_sets, control_sets, delta - RIVAL)
            other = contains_difference(drug_sets, control_sets, delta + RIVAL)
            d_low, _ = set_bounds(drug_sets)
            _, c_high = set_bounds(control_sets)
            sign = true_d & (d_low > c_high)            # every compatible difference is positive
            two_rows.append(dict(arc_method=method, design=name, control_cells_per_visit=100, drug_cells_per_visit=24,
                                 trials=5000, control_span_rate=spans[name]["control"], drug_span_rate=spans[name]["drug"],
                                 true_difference=delta, control_reference_retained=float(control_sets[:, index_of(spans[name]["control"])].mean()),
                                 difference_retained=float(true_d.mean()),
                                 retained_and_minus60_excluded=float((true_d & ~accel).mean()),
                                 retained_and_both_aliases_excluded=float((true_d & ~accel & ~other).mean()),
                                 retained_and_sign_determined=float(sign.mean())))
    write_csv(RESULTS / "drug-two-condition.csv", two_rows)

    summary.update(spans=spans, tv_target_psi=TV_TARGET, np_target_psi=NP_TARGET)
    (RESULTS / "drug-summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
