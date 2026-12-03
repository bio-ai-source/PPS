"""Step 4. Dense avatar cohorts: rotation, alignment and information in three planes, and
the cells a sequencing design needs.

For live-imaged tracks synchronized at division (pilot 20%, gold standard 30% of the
5,546 untreated tracks, split by hashed identifier as in Supplementary Note 5) the
cohort at every 5-min frame of a six-hour window is represented in

  * the live FUCCI plane (the tracks themselves),
  * the expression plane and the index-sort FUCCI plane of their avatars
    (avatar_core.py; K = 5 nearest sequenced cells per track).

Windows: W1 = 0.5-6.5 h after division (the window of the paper), W2 = 6.5-12.5 h
(spanning the G1/S transition). Main analysis: steady-state (ERA) mapping, all
sequenced cells. Sensitivity: published fraction, landmark-aligned mapping, and the
pulse-labeled plates only.

Per plane and window: dense rotation rate (axial circular regression over 73 frames),
median |axis - direction of mean progression|, per-cell angular information profile,
eigengap/trace. From the PILOT cohort: the Gaussian law of a snapshot moment N(m, V/n)
at every frame gives the predicted probability that the analysis' Bonferroni Wald sets
keep the truth and exclude both rivals (+-60 deg/h) for the schedules equal (0, 3, 6 h),
shifted (0, 2 h 35, 6 h), the two quarter-turn window optima (0, 1.5, 6 h; 0, 4.5, 6 h)
and the planned schedule: the middle visit that maximizes that probability for the given
n when the arcs are widened by the tolerance the pilot declares for that schedule (half
the shortest arc covering the pilot axis minus the pilot rate at the visits); ties are
broken by the larger separation per cell;
cells per collection for 80% follow by interpolation in log n. Separation per cell at
the rival gap gives the Neyman-Pearson count n = Psi_80 / Psi_cell.

    python -I avatars.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time

import numpy as np

import avatar_core as ac
import seqcommon as sc

N_GRID = (25, 35, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1120, 1600, 2240, 3200, 4480, 6400, 9000, 12800)
MIDDLE = tuple(range(6, 67))
MC = 4000
PLANES = ("expression", "seq-FUCCI", "live FUCCI")
VARIANTS = (("era", "all"), ("era", "pulse"), ("published", "all"), ("landmark", "all"))


def psi_needed():
    import sys
    sys.path.insert(0, str(sc.PAPER.parent / "src"))
    from ppsdesign.core import psi_needed as _psi_needed
    return float(_psi_needed(0.8, 0.05, "np"))


def n_for(probabilities, target=0.8):
    p = np.asarray(probabilities)
    above = np.flatnonzero(p >= target)
    if len(above) == 0:
        return np.inf
    i = above[0]
    if i == 0:
        return float(N_GRID[0])
    x0, x1 = np.log(N_GRID[i - 1]), np.log(N_GRID[i])
    y0, y1 = p[i - 1], p[i]
    return float(np.exp(x0 + (target - y0) * (x1 - x0) / (y1 - y0)))


def main():
    start = time.time()
    parts = ac.load_tracks()
    psi80 = psi_needed()
    summary, profiles, predictions, needs = [], [], [], []
    for v_index, (mapping, subset) in enumerate(VARIANTS):
        pool = ac.Pool(mapping, subset)
        for w_index, (window, origin) in enumerate(sc.WINDOWS.items()):
            stacked = {}
            for part in ("pilot", "gold"):
                tracks = parts[part]
                tracks = tracks.subset(tracks.frames >= origin + sc.WINDOW)
                prof, err = ac.cohort_profiles(tracks, pool, origin, mapping=mapping)
                for plane in PLANES:
                    s = ac.stack(prof[plane])
                    stacked[(part, plane)] = s
                    summary.append(dict(
                        mapping=mapping, pool=subset, window=window, part=part, plane=plane, tracks=len(tracks.ids),
                        pool_cells=len(pool), rate_deg_h=ac.dense_rate(s), axis_progression_deg=ac.alignment(s),
                        info_median=float(np.median(s["info"])), info_visit0=float(s["info"][0]),
                        info_visit36=float(s["info"][36]), info_visit72=float(s["info"][72]),
                        info_min=float(s["info"].min()), gap_median=float(np.median(s["gap"])),
                        match_error_median=float(np.median(err)) if plane != "live FUCCI" else 0.0))
                    if mapping == "era" and subset == "all":
                        for f in range(sc.WINDOW):
                            profiles.append(dict(window=window, part=part, plane=plane, frame=f,
                                                 age_h=(origin + f) / sc.FRAMES_PER_HOUR, axis_deg=s["axis"][f],
                                                 gap=s["gap"][f], info=s["info"][f], mean_x=s["mean"][f].real,
                                                 mean_y=s["mean"][f].imag, moment_re=s["moment"][f].real,
                                                 moment_im=s["moment"][f].imag, spread=s["spread"][f]))
            # planning from the pilot
            dest = sc.dest()
            for p_index, plane in enumerate(PLANES):
                if (mapping, subset) != ("era", "all") and plane == "live FUCCI":
                    continue
                pilot = stacked[("pilot", plane)]
                truth = ac.dense_rate(pilot)
                rng = np.random.default_rng(sc.seed(4, v_index, w_index, p_index))
                normals = rng.standard_normal((MC, 3, 2))
                scan = {}
                declared = {m: dest.required_tolerance(pilot["axis"], (0, m, 72), truth) for m in MIDDLE}
                psi_cell = {m: ac.psi_per_cell(pilot["info"], (0, m, 72)) for m in MIDDLE}
                for n in N_GRID:
                    score = {m: (round(float(ac.gaussian_events(pilot["moment"], pilot["cov"], (0, m, 72), n, truth,
                                                                normals, declared[m])[3]), 3), psi_cell[m])
                             for m in MIDDLE}
                    scan[n] = max(MIDDLE, key=lambda m: score[m])
                schedules = dict(sc.SCHEDULES)
                for schedule, frames in list(schedules.items()) + [("planned", None)]:
                    probs = {0: [], 1: []}
                    for n in N_GRID:
                        fr = (0, scan[n], 72) if frames is None else frames
                        tol = dest.required_tolerance(pilot["axis"], fr, truth)
                        for k, tolerance in ((0, 0.0), (1, tol)):
                            ev = ac.gaussian_events(pilot["moment"], pilot["cov"], fr, n, truth, normals, tolerance)
                            probs[k].append(ev[3])
                            predictions.append(dict(mapping=mapping, pool=subset, window=window, plane=plane,
                                                    schedule=schedule, middle_frame=fr[1], n=n,
                                                    tolerance="declared" if k else "none", tolerance_deg=tolerance if k else 0.0,
                                                    pred_kept=ev[0], pred_kept_excl_up=ev[1], pred_kept_excl_lo=ev[2],
                                                    pred_kept_excl_both=ev[3]))
                    fr_fixed = (0, scan[400], 72) if frames is None else frames
                    psi_cell = ac.psi_per_cell(pilot["info"], fr_fixed)
                    needs.append(dict(mapping=mapping, pool=subset, window=window, plane=plane, schedule=schedule,
                                      middle_frame_at_400=fr_fixed[1], pilot_rate_deg_h=truth,
                                      n80_wald=n_for(probs[0]), n80_wald_declared_tolerance=n_for(probs[1]),
                                      declared_tolerance_deg=dest.required_tolerance(pilot["axis"], fr_fixed, truth),
                                      overlap_threshold_deg=dest.overlap_threshold(fr_fixed),
                                      psi_per_cell=psi_cell, n80_np=psi80 / psi_cell if psi_cell > 0 else np.inf))
            print(f"{mapping}/{subset} {window} done ({time.time() - start:.0f} s)", flush=True)
    sc.write_csv(sc.RESULTS / "avatar-summary.csv", summary)
    sc.write_csv(sc.RESULTS / "avatar-profiles.csv", profiles)
    sc.write_csv(sc.RESULTS / "predictions.csv", predictions)
    sc.write_csv(sc.RESULTS / "cells-needed.csv", needs)
    for r in summary:
        if r["part"] == "gold":
            print(f"{r['mapping']:9s} {r['pool']:5s} {r['window']} {r['plane']:10s} rate {r['rate_deg_h']:7.2f} "
                  f"align {r['axis_progression_deg']:5.1f} info med {r['info_median']:.3g} min {r['info_min']:.3g} "
                  f"gap {r['gap_median']:.2f} match {r['match_error_median']:.4f}")
    for r in needs:
        if r["mapping"] == "era" and r["pool"] == "all":
            print(f"{r['window']} {r['plane']:10s} {r['schedule']:12s} mid {r['middle_frame_at_400']:2d} "
                  f"n80 {r['n80_wald']:8.0f} (tol {r['n80_wald_declared_tolerance']:8.0f}; {r['declared_tolerance_deg']:.1f} deg "
                  f"vs {r['overlap_threshold_deg']:.2f}) NP {r['n80_np']:8.0f}")


if __name__ == "__main__":
    main()
