"""Part 3. Out-of-sample pilot prediction across nine independent acquisitions.

For every acquisition the tracks are split by hashed identifier into a pilot P (20%),
a gold-standard part G (30%) and a destructive part D (50%). Everything used for
planning and prediction comes from P alone:

  * the dense pilot axis trajectory, its least-squares slope v_P and the pilot's own
    required tolerance at the planned visits (half the shortest covering arc);
  * at every frame of the window, the pilot complex moment m_P and the per-cell
    sandwich covariance of its real and imaginary parts, which give the Gaussian
    sampling law N(m_P, V/n) of a snapshot moment from n new cells;
  * the pilot slope's standard error from 200 whole-track resamples, scaled to |G|.

The predicted success probability of a schedule simulates snapshot moments from this
law, forms the same projected Wald arcs as the analysis, and tests the gold slope
v_G ~ N(v_P, s_G^2) and its two rivals v_G +- 60 deg/h. The planned schedule places the
middle visit where the predicted probability of keeping the truth and excluding both
rivals is largest. A pilot bootstrap of all inputs gives a predictive interval.

The prediction is then checked against destructive replays on D, with the gold slope
fitted densely on G. The nine acquisitions are independent experimental units.

    python prospective_prediction.py
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

import numpy as np

import common as cm

TRIALS = 5000
MC = 4000                 # Gaussian draws for the plug-in prediction
PILOT_BOOT = 200          # pilot resamples for the predictive interval
BOOT_MC = 1000
MIDDLE = tuple(range(6, 67))
FRACTIONS = (0.2, 0.3, 0.5)
BUDGET_LIMIT = 300        # n = 100 only when the destructive part has >= 300 tracks
# The unweighted spectral window |1 + exp(2iht) + exp(12ih)| / 3 at the rival gap h = 60 deg/h
# is minimized by a quarter-turn offset of the middle axis, at 1.5 h or 4.5 h: two tied optima
# related by time reversal. They isolate alias geometry from pilot information.
WINDOW_OPTIMA = {"window-early": (0, 18, 72), "window-late": (0, 54, 72)}


class Pilot:
    """Planning quantities from pilot tracks z (tracks, frames) at one origin."""

    def __init__(self, z, origin):
        line = cm.dense_line(z, origin)
        self.slope, self.intercept, self.angle, self.gap = line["slope"], line["intercept"], line["angle"], line["gap"]
        window = z[:, origin:origin + cm.WINDOW]
        c = window - window.mean(axis=0)
        self.moment = np.mean(c**2, axis=0)                                  # (73,)
        w = c**2 - self.moment
        parts = np.stack([w.real, w.imag], axis=-1)                           # (tracks, 73, 2)
        parts = parts - parts.mean(axis=0)
        self.cell_cov = np.einsum("tfi,tfj->fij", parts, parts) / (len(z) - 1)  # (73, 2, 2)
        self.tracks = len(z)

    def tolerance(self, frames):
        return cm.required_tolerance(self.angle, frames, self.slope)

    def psi_min(self, frames, n):
        return cm.psi(cm.RIVAL, frames, self.gap[list(frames)], n)


def gaussian_prediction(pilot, frames, n, slope_sd, normals, shifts):
    """Monte Carlo probabilities of the four events under the pilot Gaussian moment model.

    normals: (draws, 3, 2) standard normal; shifts: (draws,) standard normal for v_G.
    """
    f = list(frames)
    cov = pilot.cell_cov[f] / n                                               # (3, 2, 2)
    chol = np.linalg.cholesky(cov + 1e-18 * np.eye(2))
    noise = np.einsum("kij,dkj->dki", chol, normals)
    draws = pilot.moment[f][None, :] + noise[..., 0] + 1j * noise[..., 1]
    centres, radii = cm.gaussian_moment_arcs(draws, cov[None, :, :, :])
    times = np.asarray(frames) / 12
    delta = np.deg2rad(slope_sd * shifts)                                     # v_G - v_P, rad/h
    centres = centres - delta[:, None] * times[None, :]
    events = cm.evaluate(centres, radii, frames, pilot.slope)
    return events.mean(axis=0)


def empirical_prediction(zp, origin, frames, n, pilot_slope, slope_sd, rng, reps=2000):
    """Pilot replay: resample n pilot cells per visit and apply the identical Wald analysis.

    Unlike the Gaussian model this inherits the pilot's tails and the behaviour of the
    per-replay sandwich variance. The truth is the pilot slope, perturbed by the
    gold-slope uncertainty, and the rivals are +-60 deg/h around it.
    """
    idx = rng.integers(len(zp), size=(reps, 3, n))
    centres, radii = [], []
    for slot, frame in enumerate(frames):
        c, r = cm.wald_arcs(zp[idx[:, slot], origin + frame])
        centres.append(c)
        radii.append(r)
    times = np.asarray(frames) / 12
    delta = np.deg2rad(slope_sd * rng.standard_normal(reps))
    centres = np.column_stack(centres) - delta[:, None] * times[None, :]
    return cm.evaluate(centres, np.column_stack(radii), frames, pilot_slope).mean(axis=0)


def plan(pilot, n, normals, shifts, slope_sd):
    """Predicted event probabilities for every middle visit; returns the planned frame."""
    scan = []
    for middle in MIDDLE:
        frames = (0, middle, 72)
        p = gaussian_prediction(pilot, frames, n, slope_sd, normals, shifts)
        scan.append(dict(middle=middle, **{f"pred_{e}": float(v) for e, v in zip(cm.EVENTS, p)},
                         psi_min=pilot.psi_min(frames, n), pilot_tolerance_deg=pilot.tolerance(frames),
                         overlap_threshold_deg=cm.overlap_threshold(frames)))
    best = max(scan, key=lambda r: (round(r["pred_kept_excl_both"], 6), r["psi_min"]))
    return best["middle"], scan


def destructive_events(zd, idx, origin, frames, gold_slope):
    centres, radii, zk = [], [], []
    for slot, frame in enumerate(frames):
        values = zd[idx[:, slot], origin + frame]
        c, r = cm.wald_arcs(values)
        centres.append(c)
        radii.append(r)
        zk.append(cm.moments(values))
    events = cm.evaluate(np.column_stack(centres), np.column_stack(radii), frames, gold_slope)
    estimate = cm.periodogram_rate(np.column_stack(zk), frames)
    return events, estimate


def run_acquisition(item):
    acq_index, name = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    rows, scans, replays = [], [], []
    for origin in cm.ORIGINS:
        pilot = Pilot(zp, origin)
        gold = cm.dense_line(zg, origin)
        rng = np.random.default_rng(cm.seed(3, acq_index, origin))
        boot_ids = rng.integers(len(zp), size=(PILOT_BOOT, len(zp)))
        boot_pilots = [Pilot(zp[ids], origin) for ids in boot_ids]
        slope_sd_pilot = float(np.std([b.slope for b in boot_pilots], ddof=1))
        slope_sd_gold = slope_sd_pilot * np.sqrt(len(pilot_ids) / len(gold_ids))
        normals = rng.standard_normal((MC, 3, 2))
        shifts = rng.standard_normal(MC)
        boot_normals = rng.standard_normal((BOOT_MC, 3, 2))
        boot_shifts = rng.standard_normal(BOOT_MC)
        for n in ((50, 100) if len(dest_ids) >= BUDGET_LIMIT else (50,)):
            middle, scan = plan(pilot, n, normals, shifts, slope_sd_gold)
            for r in scan:
                scans.append(dict(acquisition=name, origin=origin, n=n, **r))
            schedules = dict(cm.SCHEDULES, **WINDOW_OPTIMA, planned=(0, middle, 72))
            draw_rng = np.random.default_rng(cm.seed(3, acq_index, origin, n, 1))
            idx = cm.destructive_draws(draw_rng, len(dest_ids), TRIALS, n)
            for schedule, frames in schedules.items():
                predicted = gaussian_prediction(pilot, frames, n, slope_sd_gold, normals, shifts)
                boot = np.array([gaussian_prediction(b, frames, n, slope_sd_gold, boot_normals, boot_shifts)
                                 for b in boot_pilots])
                empirical = empirical_prediction(zp, origin, frames, n, pilot.slope, slope_sd_gold,
                                                 np.random.default_rng(cm.seed(3, acq_index, origin, n, 2)))
                events, estimate = destructive_events(zd, idx, origin, frames, gold["slope"])
                observed = events.sum(axis=0)
                row = dict(acquisition=name, tracks=len(tracks), pilot_tracks=len(pilot_ids),
                           gold_tracks=len(gold_ids), destructive_tracks=len(dest_ids), origin=origin, n=n,
                           schedule=schedule, middle_frame=frames[1], pilot_slope_deg_h=pilot.slope,
                           gold_slope_deg_h=gold["slope"], pilot_slope_se_deg_h=slope_sd_pilot,
                           pilot_tolerance_deg=pilot.tolerance(frames),
                           overlap_threshold_deg=cm.overlap_threshold(frames),
                           pilot_psi_min=pilot.psi_min(frames, n), trials=TRIALS)
                for e, p, b, o, emp in zip(cm.EVENTS, predicted, boot.T, observed, empirical):
                    lo, hi = cm.wilson(o, TRIALS)
                    row.update({f"pred_{e}": float(p), f"pred_{e}_boot_mean": float(np.mean(b)),
                                f"pred_{e}_empirical": float(emp),
                                f"pred_{e}_p05": float(np.quantile(b, .05)),
                                f"pred_{e}_p95": float(np.quantile(b, .95)), f"obs_{e}": int(o),
                                f"obs_{e}_rate": o / TRIALS, f"obs_{e}_low": float(lo), f"obs_{e}_high": float(hi)})
                alias = np.abs(estimate - gold["slope"]) >= 30
                row.update(obs_alias_errors=int(alias.sum()), obs_alias_rate=float(alias.mean()))
                rows.append(row)
                for i in range(TRIALS):
                    replays.append(dict(acquisition=name, origin=origin, n=n, schedule=schedule,
                                        middle_frame=frames[1], replay=i,
                                        **{e: int(v) for e, v in zip(cm.EVENTS, events[i])},
                                        estimate_deg_h=f"{estimate[i]:.4f}"))
    return name, rows, scans, replays


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def exact_permutation_p(x, y):
    """Two-sided exact permutation p-value of the Spearman correlation (n <= 9)."""
    observed = abs(spearman(x, y))
    ry = np.argsort(np.argsort(y))
    hits = total = 0
    for perm in permutations(range(len(x))):
        total += 1
        hits += abs(spearman(x, ry[list(perm)])) >= observed - 1e-12
    return hits / total


def calibration(rows, event, predictor="plug-in"):
    """Least-squares calibration of observed on predicted probabilities, with acquisition bootstrap."""
    suffix = {"plug-in": "", "pilot-bootstrap mean": "_boot_mean", "pilot replay": "_empirical"}[predictor]
    pred = np.array([r[f"pred_{event}{suffix}"] for r in rows])
    obs = np.array([r[f"obs_{event}_rate"] for r in rows])
    groups = np.array([r["acquisition"] for r in rows])
    slope, intercept = np.polyfit(pred, obs, 1)
    rng = np.random.default_rng(cm.seed(3, 77))
    names = np.unique(groups)
    boots = []
    for _ in range(2000):
        pick = rng.choice(names, size=len(names))
        sel = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        if np.ptp(pred[sel]) > 0:
            boots.append(np.polyfit(pred[sel], obs[sel], 1))
    boots = np.array(boots)
    inside = np.mean([(r[f"pred_{event}_p05"] - 1e-9 <= r[f"obs_{event}_rate"] <= r[f"pred_{event}_p95"] + 1e-9)
                      for r in rows])
    return dict(event=event, predictor=predictor, points=len(rows), calibration_slope=float(slope),
                slope_low=float(np.quantile(boots[:, 0], .025)), slope_high=float(np.quantile(boots[:, 0], .975)),
                calibration_intercept=float(intercept), mean_abs_error=float(np.mean(np.abs(obs - pred))),
                max_abs_error=float(np.max(np.abs(obs - pred))), within_predictive_interval=float(inside))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.time()
    rows, scans, replays = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, r, s, rep in pool.map(run_acquisition, list(enumerate(cm.ACQUISITIONS))):
            rows += r
            scans += s
            replays += rep
            print(f"{name} done ({time.time() - start:.0f} s)", flush=True)
    cm.write_csv(cm.RESULTS / "prospective-predictions.csv", rows)
    cm.write_csv(cm.RESULTS / "prospective-middle-scan.csv", scans)
    cm.write_csv(cm.RESULTS / "prospective-replays.csv.gz", replays)

    calib = []
    for subset, sel in (("all n=50", lambda r: r["n"] == 50),
                        ("n=50, schedules other than equal", lambda r: r["n"] == 50 and r["schedule"] != "equal"),
                        ("origin 6, n=50", lambda r: r["n"] == 50 and r["origin"] == 6),
                        ("origin 0, n=50", lambda r: r["n"] == 50 and r["origin"] == 0),
                        ("n=100", lambda r: r["n"] == 100)):
        chosen = [r for r in rows if sel(r)]
        for event in cm.EVENTS:
            for predictor in ("plug-in", "pilot-bootstrap mean", "pilot replay"):
                calib.append(dict(subset=subset, **calibration(chosen, event, predictor)))
    cm.write_csv(cm.RESULTS / "prospective-calibration.csv", calib)

    # Paired comparison of schedules on matched draws, across the nine independent acquisitions.
    contrasts = []
    for origin in cm.ORIGINS:
        for event in ("kept_excl_up", "kept_excl_both", "kept"):
            base = {r["acquisition"]: r for r in rows if r["n"] == 50 and r["origin"] == origin and r["schedule"] == "planned"}
            for other in ("equal", "shifted", "window-early", "window-late"):
                comp = {r["acquisition"]: r for r in rows if r["n"] == 50 and r["origin"] == origin
                        and r["schedule"] == other}
                diff = np.array([base[a][f"obs_{event}_rate"] - comp[a][f"obs_{event}_rate"] for a in cm.ACQUISITIONS])
                wins = int(np.sum(diff > 0))
                # Exact two-sided sign test across the nine acquisitions (ties dropped).
                from math import comb
                nonzero = int(np.sum(diff != 0))
                k = min(wins, nonzero - wins)
                p = min(1.0, 2 * sum(comb(nonzero, j) for j in range(k + 1)) / 2**nonzero) if nonzero else 1.0
                contrasts.append(dict(origin=origin, event=event, planned_minus=other, acquisitions=9,
                                      median_difference=float(np.median(diff)), min_difference=float(diff.min()),
                                      max_difference=float(diff.max()), planned_better=wins,
                                      sign_test_p=p))
    cm.write_csv(cm.RESULTS / "prospective-schedule-contrasts.csv", contrasts)

    tol = []
    for origin in cm.ORIGINS:
        for schedule in ("shifted", "planned"):
            chosen = sorted((r for r in rows if r["n"] == 50 and r["origin"] == origin and r["schedule"] == schedule),
                            key=lambda r: r["acquisition"])
            margin = np.array([r["overlap_threshold_deg"] - r["pilot_tolerance_deg"] for r in chosen])
            for event in ("kept_excl_up", "kept_excl_both"):
                success = np.array([r[f"obs_{event}_rate"] for r in chosen])
                below = margin > 0
                tol.append(dict(origin=origin, schedule=schedule, event=event, acquisitions=len(chosen),
                                spearman_margin_vs_success=spearman(margin, success),
                                exact_permutation_p=exact_permutation_p(margin, success),
                                n_pilot_within_threshold=int(below.sum()),
                                median_success_within=float(np.median(success[below])) if below.any() else "",
                                median_success_outside=float(np.median(success[~below])) if (~below).any() else ""))
    cm.write_csv(cm.RESULTS / "prospective-tolerance-logic.csv", tol)
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
