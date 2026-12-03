"""Step 5. Destructive collections of transcriptomic avatars.

Each replay draws 3n distinct live-imaged tracks from the destructive part (50% of the
untreated tracks, disjoint from the pilot and gold-standard parts) and gives n to each
collection. Every drawn track receives the nearest sequenced cell (main mapping: steady
state; pool: all 5,422 cells) not yet used in the replay, so no sequenced cell is
counted twice. The analysis is that of Supplementary Note 5: per collection, the Wald
arc of the sample second moment at level 0.05/3, projected onto the rate; a rate is
kept if the three arcs share a phase; rivals are the gold-standard rate +-60 deg/h. The
gold-standard rate of each plane is the dense rate of the gold-standard avatar cohort.

Schedules: equal (0, 3, 6 h), shifted (0, 2 h 35, 6 h), window optima (0, 1.5, 6 h) and
(0, 4.5, 6 h), and the schedule planned from the pilot for that n (avatars.py). Planes:
expression and index-sort FUCCI of the avatars, and the live FUCCI of the same tracks.
Tolerance: none, and the pilot-declared tolerance (half the shortest arc covering the
pilot axis minus the pilot rate at the visits).

The public dataset holds about 100 sequenced cells per half hour of early G1, so for
n of about 100 and above the cells matched to the first collection drift away from
the requested age; matching errors are reported with every setting.

    python -I replays.py            # main settings and sensitivity settings
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time

import numpy as np
import pandas as pd

import avatar_core as ac
import seqcommon as sc

TRIALS = 2000
N_MAIN = (50, 100, 200, 400, 800)
N_SENS = (50, 200)
PLANES = ("expression", "seq-FUCCI", "live FUCCI")
SENSITIVITY = (("era", "pulse"), ("published", "all"), ("landmark", "all"))
EVENTS = ("kept", "kept_excl_up", "kept_excl_lo", "kept_excl_both")


def gold_rates(parts, pool, mapping):
    out = {}
    for window, origin in sc.WINDOWS.items():
        tracks = parts["gold"].subset(parts["gold"].frames >= origin + sc.WINDOW)
        prof, _ = ac.cohort_profiles(tracks, pool, origin, mapping=mapping)
        for plane in PLANES:
            out[(window, plane)] = ac.dense_rate(ac.stack(prof[plane]))
    return out


def replay_setting(tracks, pool, mapping, origin, frames, idx, planes, truths, tolerances):
    """Events for one schedule; idx (trials, 3, n) indices into `tracks`."""
    dest = sc.dest()
    trials, _, n = idx.shape
    k = ac.kappa()
    targets, live = [], []
    for slot, frame in enumerate(frames):
        coord = tracks.coordinate(origin + frame, mapping, k)
        targets.append(coord[idx[:, slot, :]])
        if "live FUCCI" in planes:
            live.append(tracks.fucci(origin + frame)[idx[:, slot, :]])
    targets = np.concatenate(targets, axis=1)
    match = ac.greedy_match(pool.coordinate, np.ascontiguousarray(targets))
    error = np.abs(pool.coordinate[match] - targets).reshape(trials, 3, n)
    if np.any([len(np.unique(row)) != 3 * n for row in match[:50]]):
        raise RuntimeError("a sequenced cell was reused within a replay")
    out = {}
    for plane in planes:
        if plane == "live FUCCI":
            values = np.stack(live, axis=1)
        else:
            values = pool.values[plane][match].reshape(trials, 3, n)
        centres, radii, zk = [], [], []
        for slot in range(3):
            c, r = dest.wald_arcs(values[:, slot, :])
            centres.append(c)
            radii.append(r)
            zk.append(dest.moments(values[:, slot, :]))
        centres, radii = np.column_stack(centres), np.column_stack(radii)
        estimate = dest.periodogram_rate(np.column_stack(zk), frames)
        for label, tol in (("none", 0.0), ("declared", tolerances[plane])):
            events = dest.evaluate(centres, radii, frames, truths[plane], tol)
            out[(plane, label)] = (events, estimate, tol)
    return out, error


def summarize(rows, events, estimate, truth, error, base, tol):
    counts = events.sum(axis=0)
    row = dict(base, tolerance_deg=tol, trials=len(events), gold_rate_deg_h=truth)
    for e, c in zip(EVENTS, counts):
        lo, hi = sc.dest().wilson(c, len(events))
        row.update({f"obs_{e}": int(c), f"obs_{e}_rate": c / len(events), f"obs_{e}_low": float(lo),
                    f"obs_{e}_high": float(hi)})
    row["alias_error_rate"] = float(np.mean(np.abs(estimate - truth) >= 30))
    for slot in range(3):
        row[f"match_error_median_v{slot + 1}"] = float(np.median(error[:, slot, :]))
        row[f"match_error_p95_v{slot + 1}"] = float(np.quantile(error[:, slot, :], .95))
    rows.append(row)


def main():
    start = time.time()
    parts = ac.load_tracks()
    pred = pd.read_csv(sc.RESULTS / "predictions.csv")
    rows, per_trial = [], []
    settings = [("era", "all", N_MAIN, PLANES)] + [(m, s, N_SENS, ("expression",)) for m, s in SENSITIVITY]
    for v_index, (mapping, subset, n_values, planes) in enumerate(settings):
        pool = ac.Pool(mapping, subset)
        truths_all = gold_rates(parts, pool, mapping)
        for w_index, (window, origin) in enumerate(sc.WINDOWS.items()):
            tracks = parts["destructive"].subset(parts["destructive"].frames >= origin + sc.WINDOW)
            truths = {p: truths_all[(window, p)] for p in planes}
            for n in n_values:
                rng = np.random.default_rng(sc.seed(5, v_index, w_index, n))
                idx = sc.dest().destructive_draws(rng, len(tracks.ids), TRIALS, n)
                schedules = dict(sc.SCHEDULES)
                for plane in planes:
                    sel = pred[(pred.mapping == mapping) & (pred["pool"] == subset) & (pred.window == window) &
                               (pred.plane == plane) & (pred.schedule == "planned") & (pred.n == n) &
                               (pred.tolerance == "none")]
                    schedules[f"planned ({plane})"] = (0, int(sel.middle_frame.iloc[0]), 72)
                for schedule, frames in schedules.items():
                    tolerances = {}
                    for plane in planes:
                        name = "planned" if schedule.startswith("planned") else schedule
                        sel = pred[(pred.mapping == mapping) & (pred["pool"] == subset) & (pred.window == window) &
                                   (pred.plane == plane) & (pred.schedule == name) & (pred.n == n) &
                                   (pred.tolerance == "declared")]
                        if name == "planned":
                            sel = sel[sel.middle_frame == frames[1]]
                        tolerances[plane] = float(sel.tolerance_deg.iloc[0]) if len(sel) else 0.0
                    use_planes = planes if not schedule.startswith("planned") else \
                        tuple(p for p in planes if schedule == f"planned ({p})")
                    out, error = replay_setting(tracks, pool, mapping, origin, frames, idx, use_planes, truths, tolerances)
                    for (plane, label), (events, estimate, tol) in out.items():
                        base = dict(mapping=mapping, pool=subset, window=window, plane=plane,
                                    schedule="planned" if schedule.startswith("planned") else schedule,
                                    middle_frame=frames[1], n=n, tolerance=label)
                        summarize(rows, events, estimate, truths[plane], error, base, tol)
                        if (mapping, subset) == ("era", "all") and n in (50, 100) and plane == "expression":
                            bits = events.astype(int) @ np.array([1, 2, 4, 8])
                            per_trial.append(pd.DataFrame(dict(window=window, schedule=base["schedule"], n=n,
                                                               tolerance=label, trial=np.arange(len(bits)), bits=bits)))
                print(f"{mapping}/{subset} {window} n={n} done ({time.time() - start:.0f} s)", flush=True)
    sc.write_csv(sc.RESULTS / "replays.csv", rows)
    pd.concat(per_trial).to_csv(sc.RESULTS / "replay-trials-expression.csv.gz", index=False)
    main_rows = [r for r in rows if r["mapping"] == "era" and r["pool"] == "all" and r["tolerance"] == "none"]
    for r in main_rows:
        print(f"{r['window']} {r['plane']:10s} {r['schedule']:12s} n={r['n']:4d} kept {r['obs_kept_rate']:.3f} "
              f"both {r['obs_kept_excl_both_rate']:.3f} alias {r['alias_error_rate']:.3f} "
              f"match p95 v1 {r['match_error_p95_v1']:.4f}")


if __name__ == "__main__":
    main()
