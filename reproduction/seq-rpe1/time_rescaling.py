"""Does the transcriptomic plane read out progression speed? Exact time rescaling of cycle-matched cohorts.

    python seq-rpe1/time_rescaling.py

Sequenced avatars are matched to live-imaged tracks by normalized cycle age a/T. A uniform
s-fold slowing of progression (every cycle duration T -> s T) therefore maps the avatar
cohort at age a onto the unperturbed avatar cohort at age a / s, in any readout. This script
evaluates, for the dense gold-standard cohort (1,664 tracks, steady-state mapping), the
expression-plane and live-FUCCI covariance-axis rotation rates over the two six-hour windows
(0.5-6.5 h and 6.5-12.5 h after division) for slowing factors s = 0.8-2.0, and the
instantaneous rotation rate as a function of cycle fraction.

Live FUCCI under slowing uses the same exact rescaling, implemented by linear interpolation of
each track at age a / s (as in rpe1-biology/biology.py). Output: seq-rpe1/results/time-rescaling.csv,
time-rescaling-instantaneous.csv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import avatar_core as ac  # noqa: E402
import seqcommon as sc  # noqa: E402

SCALES = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)


def slowed(tracks, s):
    out = object.__new__(ac.Tracks)
    out.ids, out.points = tracks.ids, tracks.points
    out.cycle, out.g1, out.frames = tracks.cycle * s, tracks.g1 * s, tracks.frames
    return out


def live_moments(tracks, frame, s):
    age = frame / sc.FRAMES_PER_HOUR / s * sc.FRAMES_PER_HOUR      # original fractional frame
    values = []
    for p in tracks.points:
        i = int(np.floor(age))
        w = age - i
        x = (1 - w) * p[i] + w * p[min(i + 1, len(p) - 1)]
        values.append(x[0] + 1j * x[1])
    return sc.moments(np.array(values))


def main():
    parts = ac.load_tracks()
    pool = ac.Pool("era")
    gold = parts["gold"]
    rows, inst = [], []
    for s in SCALES:
        for window, origin in sc.WINDOWS.items():
            need = int(np.ceil((origin + sc.WINDOW) / s)) + 2
            tr = gold.subset(gold.frames >= max(need, origin + sc.WINDOW))
            tr_s = slowed(tr, s)
            prof, err = ac.cohort_profiles(tr_s, pool, origin, mapping="era")
            expr = ac.stack(prof["expression"])
            live = ac.stack([live_moments(tr, f, s) for f in range(origin, origin + sc.WINDOW)])
            rows.append(dict(scale=s, window=window, start_h=origin / 12, end_h=(origin + sc.WINDOW - 1) / 12,
                             tracks=len(tr.ids), expression_rate_deg_h=ac.dense_rate(expr),
                             live_fucci_rate_deg_h=ac.dense_rate(live),
                             expression_median_gap=float(np.median(expr["gap"])),
                             median_match_error=float(np.median(err))))
            print(rows[-1], flush=True)
    # instantaneous expression-plane rotation versus cycle fraction (unperturbed gold cohort, 0-14 h)
    tr = gold.subset(gold.frames >= 170)
    prof, _ = ac.cohort_profiles(tr, pool, 0, frames=169, mapping="era")
    expr = ac.stack(prof["expression"])
    axis = expr["axis"]
    rate = np.gradient(axis, 1 / sc.FRAMES_PER_HOUR)
    for f in range(169):
        inst.append(dict(age_h=f / 12, median_cycle_fraction=float(np.median(f / 12 / tr.cycle)),
                         expression_axis_deg=float(axis[f]), expression_rate_deg_h=float(rate[f]),
                         expression_gap=float(expr["gap"][f])))
    out = HERE / "results"
    pd.DataFrame(rows).to_csv(out / "time-rescaling.csv", index=False)
    pd.DataFrame(inst).to_csv(out / "time-rescaling-instantaneous.csv", index=False)


if __name__ == "__main__":
    main()
